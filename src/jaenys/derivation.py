"""Populate-the-template derivation: from raw rows to the two layers.

The engine guards two layers it never creates: the live per-record flag
layer and the derived span layer with its flag mirror.  This module is the
scaffolding for producing them without starting from zero:

* :class:`KeywordDetector` -- populate it with the terms that make a single
  record sensitive on its own; it computes the flag layer.
* :class:`CueSessionDeriver` -- populate it with the cues that open and
  close a sensitive stretch (plus an optional inactivity timeout); it
  computes contiguous sessions where every in-between row rides along,
  however harmless each row looks alone.
* :func:`derive_layers` -- runs both over your rows and returns a
  :class:`DerivedLayers`, ready for the writers
  (:func:`jaenys.sql.sqlite.write_flags`,
  :func:`jaenys.sql.sqlite.write_span_layer`) or for
  ``InMemoryAdapter.rebuild_derived_layer``.

The templates match exactly what you put into them: plain substring
matching, case-insensitive by default, no NLP, no heuristics.  Anything a
vocabulary cannot express plugs in as a callable (``extra`` on the
detector, ``is_start`` / ``is_end`` on the deriver) -- that is where a real
classifier such as Presidio composes in.

Rows are plain mappings (dicts, ``sqlite3.Row``, ...), the same shape
:func:`jaenys.annotate_rows` takes, with configurable key names.
Pass rows in serving order (sort by timestamp first): session membership is
contiguity in the order given, and when a timeout is configured the
timestamps are checked to be non-decreasing -- unsorted rows would silently
produce wrong sessions, so they refuse instead.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Mapping, Sequence

from .core import RedactionDriftError, _safe_repr, coerce_flag, coerce_record_id

__all__ = [
    "KeywordDetector",
    "CueSessionDeriver",
    "Session",
    "DerivationSourceSnapshot",
    "DerivedLayers",
    "derive_layers",
    "END_CUE",
    "TIMEOUT",
    "END_OF_DATA",
]


def _optional_value(row: Mapping[str, Any], key: str) -> tuple[bool, Any]:
    try:
        return True, row[key]
    except (KeyError, IndexError, TypeError):
        return False, None


def _snapshot_payload(
    rows: Sequence[Mapping[str, Any]],
    *,
    id_key: str,
    text_key: str,
    at_key: str | None,
    flag_key: str | None,
    order_keys: Sequence[str],
) -> tuple[tuple[int, ...], tuple[str, ...], str]:
    """Return ordered ids, included fields, and a deterministic row digest."""

    for key, kind in ((id_key, "record id key"), (text_key, "text key")):
        _validate_source_key(key, kind=kind)
    if at_key is not None:
        _validate_source_key(at_key, kind="timestamp key")
    if flag_key is not None:
        _validate_source_key(flag_key, kind="flag key")
    if isinstance(order_keys, (str, bytes, bytearray)) or not order_keys:
        raise RedactionDriftError("order_keys must be a populated sequence of field names")
    for order_key in order_keys:
        _validate_source_key(order_key, kind="order key")

    include_flag = False
    flag_values: list[Any] = []
    if flag_key is not None:
        availability: list[bool] = []
        for row in rows:
            present, value = _optional_value(row, flag_key)
            availability.append(present)
            flag_values.append(value)
        if any(availability) and not all(availability):
            raise RedactionDriftError(
                f"derivation rows must either all include {flag_key!r} or all omit it"
            )
        include_flag = not availability or all(availability)

    fields = [id_key, text_key]
    if at_key is not None:
        fields.append(at_key)
    if include_flag and flag_key is not None:
        fields.append(flag_key)
    for order_key in order_keys:
        if order_key not in fields:
            fields.append(order_key)

    def encoded_json(value: Any) -> bytes:
        try:
            rendered = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            try:
                return rendered.encode("utf-8")
            except UnicodeEncodeError:
                return json.dumps(
                    value,
                    ensure_ascii=True,
                    separators=(",", ":"),
                ).encode("ascii")
        except Exception:
            raise RedactionDriftError(
                "derivation source rows could not be encoded for a stable snapshot"
            ) from None

    ordered_ids: list[int] = []
    digest = hashlib.sha256()
    digest.update(b'{"fields":')
    digest.update(encoded_json(fields))
    digest.update(b',"rows":[')
    for index, row in enumerate(rows, start=1):
        record_id = coerce_record_id(
            _value_of(row, id_key, index=index, kind="record id"), origin=f"row {index}"
        )
        ordered_ids.append(record_id)
        text = _text_of(row, text_key, index=index)
        payload: list[Any] = [["id", record_id], ["text", text]]
        if at_key is not None:
            moment = _moment_of(row, at_key, index=index)
            try:
                rendered_moment = moment.isoformat()
            except Exception:
                raise RedactionDriftError(
                    f"row {index} timestamp under {at_key!r} could not be encoded"
                ) from None
            payload.append(["at", rendered_moment])
        if include_flag:
            payload.append(["flag", coerce_flag(flag_values[index - 1], origin=f"row {index}")])
        for order_key in order_keys:
            if order_key in {id_key, text_key, at_key, flag_key}:
                continue
            raw_order = _value_of(row, order_key, index=index, kind="order value")
            if isinstance(raw_order, datetime):
                try:
                    raw_order = raw_order.isoformat()
                except Exception:
                    raise RedactionDriftError(
                        f"row {index} has an invalid datetime order value under key {order_key!r}"
                    ) from None
            if not isinstance(raw_order, (str, int, float, bool, type(None))):
                raise RedactionDriftError(
                    f"row {index} has an unsupported order value under key {order_key!r}"
                )
            if isinstance(raw_order, float) and not math.isfinite(raw_order):
                raise RedactionDriftError(
                    f"row {index} has a non-finite order value under key {order_key!r}"
                )
            payload.append([f"order:{order_key}", raw_order])
        if index > 1:
            digest.update(b",")
        digest.update(encoded_json(payload))
    digest.update(b"]}")
    return tuple(ordered_ids), tuple(fields), digest.hexdigest()


# The three ways a session can close, recorded on Session.end_reason.
END_CUE = "end_cue"
TIMEOUT = "timeout"
END_OF_DATA = "end_of_data"


def _collection_tuple(value: Any, *, what: str) -> tuple[Any, ...]:
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise RedactionDriftError(f"{what} must be a collection")
    try:
        return tuple(value)
    except Exception:
        raise RedactionDriftError(f"{what} must be an iterable collection") from None


def _row_list(rows: Any, *, what: str = "derivation rows") -> list[Mapping[str, Any]]:
    if isinstance(rows, (str, bytes, bytearray, Mapping)):
        raise RedactionDriftError(f"{what} must be a collection of row mappings")
    try:
        return list(rows)
    except Exception:
        raise RedactionDriftError(f"{what} must be an iterable of row mappings") from None


def _snapshot_rows(rows: Any, *, what: str = "derivation rows") -> list[dict[str, Any]]:
    snapshots: list[dict[str, Any]] = []
    for index, row in enumerate(_row_list(rows, what=what), start=1):
        try:
            if not isinstance(row, Mapping) and not callable(getattr(row, "keys", None)):
                raise TypeError
            snapshots.append(dict(row))
        except Exception:
            raise RedactionDriftError(
                f"{what} row {index} could not be read as a stable mapping"
            ) from None
    return snapshots


def _validate_source_key(key: Any, *, kind: str) -> str:
    if type(key) is not str or not key:
        raise RedactionDriftError(f"{kind} must be a non-empty string")
    return key


def _normalized_terms(terms: Sequence[str], *, kind: str, case_sensitive: bool) -> tuple[str, ...]:
    """Validate a populated vocabulary and fold its case once, up front."""

    if isinstance(terms, str):
        raise RedactionDriftError(
            f"{kind} must be a sequence of strings, not a bare string: {_safe_repr(terms)} "
            f"(a bare string would match its individual characters)"
        )
    if not isinstance(terms, Sequence):
        raise RedactionDriftError(f"{kind} must be a sequence of strings")
    try:
        term_values = tuple(terms)
    except Exception:
        raise RedactionDriftError(f"{kind} could not be read as a stable sequence") from None
    normalized: list[str] = []
    for term in term_values:
        if type(term) is not str or not term.strip():
            raise RedactionDriftError(
                f"{kind} entries must be non-empty strings: {_safe_repr(term)}"
            )
        normalized.append(term if case_sensitive else term.casefold())
    return tuple(normalized)


def _validate_hook(hook: Any, *, kind: str) -> Callable[[str], bool] | None:
    if hook is not None and not callable(hook):
        raise RedactionDriftError(
            f"{kind} must be a callable taking the row text: {_safe_repr(hook)}"
        )
    return hook


def _call_hook(hook: Callable[[str], bool], text: str, *, kind: str) -> bool:
    try:
        return bool(hook(text))
    except Exception:
        raise RedactionDriftError(
            f"{kind} callable failed during derivation",
            code="derivation_hook_failed",
        ) from None


def _value_of(row: Mapping[str, Any], key: str, *, index: int, kind: str) -> Any:
    try:
        return row[key]
    except (KeyError, IndexError, TypeError):
        raise RedactionDriftError(f"row {index} has no {kind} under key {key!r}") from None


def _text_of(row: Mapping[str, Any], text_key: str, *, index: int) -> str | None:
    """A row's matchable text; ``None`` (a non-text record) never matches."""

    text = _value_of(row, text_key, index=index, kind="text")
    if text is None or type(text) is str:
        return text
    raise RedactionDriftError(
        f"row {index} text under {text_key!r} is not a string: {_safe_repr(text)}"
    )


def _moment_of(row: Mapping[str, Any], at_key: str, *, index: int) -> datetime:
    """A row's timestamp as ``datetime``.

    Accepts a ``datetime`` object, an ISO-format string, or a unix epoch
    timestamp in seconds (``int`` or ``float``), the last converted with
    ``datetime.fromtimestamp(value, tz=timezone.utc)``.
    """

    raw = _value_of(row, at_key, index=index, kind="timestamp")
    if type(raw) is datetime:
        return raw
    if type(raw) is str:
        # datetime.fromisoformat only accepts the Zulu suffix from 3.11 on;
        # normalize it up front so the same rows derive identically on every
        # supported interpreter instead of refusing only on 3.10.
        candidate = raw[:-1] + "+00:00" if raw.endswith(("Z", "z")) else raw
        try:
            return datetime.fromisoformat(candidate)
        except ValueError:
            raise RedactionDriftError(
                f"row {index} timestamp under {at_key!r} is not ISO format: {_safe_repr(raw)}"
            ) from None
    unsupported = RedactionDriftError(
        f"row {index} timestamp under {at_key!r} must be a datetime, ISO string, or unix "
        f"epoch seconds: {_safe_repr(raw)}"
    )
    if isinstance(raw, bool):
        # bool is an int subclass; a True/False timestamp is corruption, not
        # epoch second 1/0, so it must not fall through to the epoch branch.
        raise unsupported
    if isinstance(raw, (int, float)):
        if isinstance(raw, float) and not math.isfinite(raw):
            raise unsupported
        try:
            return datetime.fromtimestamp(raw, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            raise unsupported from None
    raise unsupported


def _normalized_moment(row: Mapping[str, Any], at_key: str, *, index: int) -> datetime:
    """Return one accepted timestamp with aware values normalized to UTC."""

    raw_moment = _moment_of(row, at_key, index=index)
    try:
        moment = (
            raw_moment.astimezone(timezone.utc)
            if raw_moment.utcoffset() is not None
            else raw_moment
        )
        if not isinstance(moment, datetime):
            raise TypeError
        if type(moment) is not datetime:
            moment = datetime.fromisoformat(datetime.isoformat(moment))
    except Exception:
        raise RedactionDriftError(
            f"row {index} timestamp under {at_key!r} has an invalid timezone"
        ) from None
    return moment


class KeywordDetector:
    """Template flag detector: flags records whose own text matches.

    Populate ``keywords`` with the terms that make one record sensitive in
    isolation.  Matching is plain substring, case-insensitive unless
    ``case_sensitive=True``.  ``extra`` is the escape hatch for what a word
    list cannot express: any callable ``(text: str) -> bool`` (a regex, a
    classifier, Presidio); a record is flagged when either source matches.

    The detector only computes flag decisions; writing them to a store is
    :func:`jaenys.sql.sqlite.write_flags` (or your own UPDATE).
    """

    def __init__(
        self,
        keywords: Sequence[str] = (),
        *,
        extra: Callable[[str], bool] | None = None,
        case_sensitive: bool = False,
    ) -> None:
        if not isinstance(case_sensitive, bool):
            raise RedactionDriftError("case_sensitive must be a boolean")
        self.case_sensitive = case_sensitive
        self.keywords = _normalized_terms(
            keywords, kind="keywords", case_sensitive=self.case_sensitive
        )
        self.extra = _validate_hook(extra, kind="extra")
        if not self.keywords and self.extra is None:
            raise RedactionDriftError(
                "populate KeywordDetector with at least one keyword or an extra callable"
            )

    def matches(self, text: str | None) -> bool:
        """Is this one piece of text sensitive on its own?"""

        if text is None:
            return False
        if type(text) is not str:
            raise RedactionDriftError(f"detector text must be a string or None: {_safe_repr(text)}")
        haystack = text if self.case_sensitive else text.casefold()
        if any(keyword in haystack for keyword in self.keywords):
            return True
        return (
            _call_hook(self.extra, text, kind="detector extra") if self.extra is not None else False
        )

    def flagged_ids(
        self,
        rows: Iterable[Mapping[str, Any]],
        *,
        id_key: str = "record_id",
        text_key: str = "text",
    ) -> frozenset[int]:
        """Run the detector over rows and return the ids to flag."""

        _validate_source_key(id_key, kind="record id key")
        _validate_source_key(text_key, kind="text key")
        return self._flagged_ids_from_snapshots(
            _snapshot_rows(rows),
            id_key=id_key,
            text_key=text_key,
        )

    def _flagged_ids_from_snapshots(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        id_key: str,
        text_key: str,
    ) -> frozenset[int]:
        flagged: set[int] = set()
        seen: set[int] = set()
        for index, row in enumerate(rows, start=1):
            raw_id = _value_of(row, id_key, index=index, kind="record id")
            record_id = coerce_record_id(raw_id, origin=f"row {index}")
            if record_id in seen:
                raise RedactionDriftError("detector rows must not repeat a record id")
            seen.add(record_id)
            if self.matches(_text_of(row, text_key, index=index)):
                flagged.add(record_id)
        return frozenset(flagged)


@dataclass(frozen=True)
class Session:
    """One contiguous sensitive stretch: member ids in order + why it closed."""

    member_ids: tuple[int, ...]
    end_reason: str

    def __post_init__(self) -> None:
        raw_members = _collection_tuple(
            self.member_ids,
            what="Session.member_ids",
        )
        members = tuple(
            coerce_record_id(member, origin="Session.member_ids") for member in raw_members
        )
        if not members:
            raise RedactionDriftError("a Session must have at least one member id")
        if len(set(members)) != len(members):
            # A repeated id trips the span-store primary key downstream, which
            # then misreports the store as unwritable. Refuse it at the source
            # without putting record identifiers into a user-facing message.
            raise RedactionDriftError("a Session must not repeat a member id")
        if type(self.end_reason) is not str or not self.end_reason:
            raise RedactionDriftError(
                f"Session.end_reason must be a non-empty string: {_safe_repr(self.end_reason)}"
            )
        object.__setattr__(self, "member_ids", members)


@dataclass(frozen=True)
class DerivationSourceSnapshot:
    """Deterministic receipt for the exact ordered rows used by derivation."""

    record_ids: tuple[int, ...]
    fields: tuple[str, ...]
    digest: str
    at_key: str | None = None
    flag_key: str | None = None
    order_keys: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        raw_record_ids = _collection_tuple(
            self.record_ids,
            what="DerivationSourceSnapshot.record_ids",
        )
        record_ids = tuple(
            coerce_record_id(record_id, origin="DerivationSourceSnapshot.record_ids")
            for record_id in raw_record_ids
        )
        if len(set(record_ids)) != len(record_ids):
            raise RedactionDriftError("a derivation source snapshot must not repeat record ids")
        fields = _collection_tuple(
            self.fields,
            what="DerivationSourceSnapshot.fields",
        )
        if len(fields) < 2:
            raise RedactionDriftError(
                "a derivation source snapshot must include id and text fields"
            )
        for field_name in fields:
            _validate_source_key(field_name, kind="derivation source field")
        if len(set(fields)) != len(fields):
            raise RedactionDriftError("derivation source fields must be distinct")
        if self.at_key is not None:
            _validate_source_key(self.at_key, kind="snapshot at_key")
            if self.at_key not in fields:
                raise RedactionDriftError("snapshot at_key must be one of its source fields")
        if self.flag_key is not None:
            _validate_source_key(self.flag_key, kind="snapshot flag_key")
            if self.flag_key not in fields:
                raise RedactionDriftError("snapshot flag_key must be one of its source fields")
        order_keys = _collection_tuple(
            self.order_keys,
            what="DerivationSourceSnapshot.order_keys",
        ) or (fields[0],)
        for order_key in order_keys:
            _validate_source_key(order_key, kind="snapshot order key")
            if order_key not in fields:
                raise RedactionDriftError("snapshot order keys must be source fields")
        if len(set(order_keys)) != len(order_keys):
            raise RedactionDriftError("snapshot order keys must be distinct")
        if (
            type(self.digest) is not str
            or not len(self.digest) == 64
            or any(character not in "0123456789abcdef" for character in self.digest)
        ):
            raise RedactionDriftError("a derivation source snapshot digest is invalid")
        object.__setattr__(self, "record_ids", record_ids)
        object.__setattr__(self, "fields", fields)
        object.__setattr__(self, "order_keys", order_keys)

    @classmethod
    def from_rows(
        cls,
        rows: Iterable[Mapping[str, Any]],
        *,
        id_key: str = "record_id",
        text_key: str = "text",
        at_key: str | None = None,
        flag_key: str | None = "sensitive",
        order_keys: Sequence[str] | None = None,
    ) -> "DerivationSourceSnapshot":
        return cls._from_snapshot_rows(
            _snapshot_rows(rows),
            id_key=id_key,
            text_key=text_key,
            at_key=at_key,
            flag_key=flag_key,
            order_keys=order_keys,
        )

    @classmethod
    def _from_snapshot_rows(
        cls,
        row_list: Sequence[Mapping[str, Any]],
        *,
        id_key: str,
        text_key: str,
        at_key: str | None,
        flag_key: str | None,
        order_keys: Sequence[str] | None,
    ) -> "DerivationSourceSnapshot":
        if isinstance(order_keys, (str, bytes, bytearray)):
            raise RedactionDriftError("order_keys must be a sequence of field names")
        resolved_order_keys = (
            _collection_tuple(order_keys, what="order_keys")
            if order_keys is not None
            else ((at_key, id_key) if at_key else (id_key,))
        )
        if not resolved_order_keys:
            resolved_order_keys = (at_key, id_key) if at_key else (id_key,)
        record_ids, fields, digest = _snapshot_payload(
            row_list,
            id_key=id_key,
            text_key=text_key,
            at_key=at_key,
            flag_key=flag_key,
            order_keys=resolved_order_keys,
        )
        return cls(
            record_ids=record_ids,
            fields=fields,
            digest=digest,
            at_key=at_key,
            flag_key=flag_key if flag_key in fields else None,
            order_keys=resolved_order_keys,
        )

    def verify_rows(self, rows: Iterable[Mapping[str, Any]]) -> None:
        """Refuse unless rows still match the captured order and values."""

        id_key, text_key, *_optional = self.fields
        record_ids, fields, digest = _snapshot_payload(
            _snapshot_rows(rows),
            id_key=id_key,
            text_key=text_key,
            at_key=self.at_key,
            flag_key=self.flag_key,
            order_keys=self.order_keys,
        )
        if record_ids != self.record_ids or fields != self.fields or digest != self.digest:
            raise RedactionDriftError(
                "the primary source rows changed after derivation; rerun the derivation "
                "before publishing layers.",
                code="source_snapshot_changed",
            )


@dataclass(frozen=True)
class DerivedLayers:
    """Everything one span-store rebuild writes.

    Produced by :func:`derive_layers`; hand-rolled pipelines may construct
    it directly and feed the same writers. ``source_record_ids`` is the exact
    record-id snapshot used for derivation. Writers compare it with the live
    primary store before replacing either layer, so records added or removed
    during a derivation run make the publish refuse instead of being silently
    missed.
    """

    flagged_ids: frozenset[int]
    sessions: tuple[Session, ...]
    source_record_ids: frozenset[int]
    source_snapshot: DerivationSourceSnapshot | None = None

    def __post_init__(self) -> None:
        raw_flagged_ids = _collection_tuple(
            self.flagged_ids,
            what="DerivedLayers.flagged_ids",
        )
        flagged_ids = tuple(
            coerce_record_id(record_id, origin="DerivedLayers.flagged_ids")
            for record_id in raw_flagged_ids
        )
        if len(set(flagged_ids)) != len(flagged_ids):
            raise RedactionDriftError(
                "DerivedLayers.flagged_ids must not contain duplicate record ids"
            )
        object.__setattr__(self, "flagged_ids", frozenset(flagged_ids))
        sessions = _collection_tuple(
            self.sessions,
            what="DerivedLayers.sessions",
        )
        for session in sessions:
            if type(session) is not Session:
                raise RedactionDriftError(
                    f"DerivedLayers.sessions must contain Session objects: {_safe_repr(session)}"
                )
        all_members = [member_id for session in sessions for member_id in session.member_ids]
        if len(set(all_members)) != len(all_members):
            raise RedactionDriftError("DerivedLayers sessions must not share a member id")
        object.__setattr__(self, "sessions", sessions)
        raw_source_ids = _collection_tuple(
            self.source_record_ids,
            what="DerivedLayers.source_record_ids",
        )
        source_ids = tuple(
            coerce_record_id(record_id, origin="DerivedLayers.source_record_ids")
            for record_id in raw_source_ids
        )
        if len(set(source_ids)) != len(source_ids):
            raise RedactionDriftError(
                "DerivedLayers.source_record_ids must not contain duplicate record ids"
            )
        source_set = frozenset(source_ids)
        object.__setattr__(self, "source_record_ids", source_set)
        if self.source_snapshot is not None:
            if type(self.source_snapshot) is not DerivationSourceSnapshot:
                raise RedactionDriftError(
                    "DerivedLayers.source_snapshot must be a DerivationSourceSnapshot"
                )
            if frozenset(self.source_snapshot.record_ids) != source_set:
                raise RedactionDriftError(
                    "DerivedLayers source snapshot ids must match source_record_ids"
                )
        outside_source = (self.flagged_ids | self.span_member_ids) - source_set
        if outside_source:
            raise RedactionDriftError(
                "DerivedLayers flags and span members must belong to the source record snapshot"
            )

    @property
    def span_member_ids(self) -> frozenset[int]:
        """The union of every session's members -- the HIDDEN set."""

        return frozenset(member for session in self.sessions for member in session.member_ids)


class CueSessionDeriver:
    """Template span deriver: cue-opened, cue-or-timeout-closed sessions.

    Populate ``start_cues`` with the phrases that open a sensitive stretch
    and ``end_cues`` with the phrases that close it.  ``timeout_minutes``
    closes an open session at the last row seen before an inactivity gap
    longer than the window; the late row is not a member, though it may
    open a new session.  Sessions are contiguous: every row between open
    and close becomes a member.  The row that opens a session never also
    closes it, and sessions still open when the rows run out close with
    ``end_reason=END_OF_DATA``.

    Custom judgments plug in as ``is_start`` / ``is_end`` callables
    ``(text: str) -> bool``; a cue OR the callable opens/closes.

    At least one close mechanism (end cues, ``is_end``, or
    ``timeout_minutes``) is required: with none, the first start cue would
    silently hide every row to the end of the data.

    ``timeout_minutes`` requires ``at_key`` at :meth:`derive` time;
    timestamps may be ``datetime`` objects, ISO-format strings (a trailing
    ``Z`` is accepted on every supported Python version), or unix epoch
    seconds as ``int``/``float``. Epoch values are converted to
    timezone-aware UTC datetimes, so a dataset mixing epoch rows with naive
    ISO-string rows will hit the aware/naive mixing refusal below; keep one
    timestamp shape per dataset.
    """

    def __init__(
        self,
        start_cues: Sequence[str] = (),
        end_cues: Sequence[str] = (),
        *,
        timeout_minutes: float | None = None,
        case_sensitive: bool = False,
        is_start: Callable[[str], bool] | None = None,
        is_end: Callable[[str], bool] | None = None,
    ) -> None:
        if not isinstance(case_sensitive, bool):
            raise RedactionDriftError("case_sensitive must be a boolean")
        self.case_sensitive = case_sensitive
        self.start_cues = _normalized_terms(
            start_cues, kind="start_cues", case_sensitive=self.case_sensitive
        )
        self.end_cues = _normalized_terms(
            end_cues, kind="end_cues", case_sensitive=self.case_sensitive
        )
        self.is_start = _validate_hook(is_start, kind="is_start")
        self.is_end = _validate_hook(is_end, kind="is_end")
        if not self.start_cues and self.is_start is None:
            raise RedactionDriftError(
                "populate CueSessionDeriver with at least one start cue or an is_start callable"
            )
        if not self.end_cues and self.is_end is None and timeout_minutes is None:
            raise RedactionDriftError(
                "populate CueSessionDeriver with at least one way to close a session "
                "(end cues, an is_end callable, or timeout_minutes); with no end "
                "mechanism the first start cue would silently hide every row to the "
                "end of the data"
            )
        if timeout_minutes is not None:
            if type(timeout_minutes) not in (int, float):
                raise RedactionDriftError(
                    f"timeout_minutes must be a number: {_safe_repr(timeout_minutes)}"
                )
            finite_timeout = (
                True if type(timeout_minutes) is int else math.isfinite(timeout_minutes)
            )
            if not finite_timeout:
                # nan is not <= 0, so it would count as the sole close mechanism
                # yet every gap comparison against it is False, so the timeout
                # never fires and the first start cue hides to the end of data.
                raise RedactionDriftError(
                    f"timeout_minutes must be finite: {_safe_repr(timeout_minutes)}"
                )
            if timeout_minutes <= 0:
                raise RedactionDriftError(
                    f"timeout_minutes must be positive: {_safe_repr(timeout_minutes)}"
                )
        self.timeout_minutes = timeout_minutes

    def _cue_match(
        self, text: str | None, cues: tuple[str, ...], hook: Callable[[str], bool] | None
    ) -> bool:
        if text is None:
            return False
        haystack = text if self.case_sensitive else text.casefold()
        if any(cue in haystack for cue in cues):
            return True
        return _call_hook(hook, text, kind="session cue") if hook is not None else False

    def derive(
        self,
        rows: Iterable[Mapping[str, Any]],
        *,
        id_key: str = "record_id",
        text_key: str = "text",
        at_key: str | None = None,
    ) -> tuple[Session, ...]:
        """Group rows (already in serving order) into contiguous sessions."""

        _validate_source_key(id_key, kind="record id key")
        _validate_source_key(text_key, kind="text key")
        if at_key is not None:
            _validate_source_key(at_key, kind="timestamp key")
        return self._derive_from_snapshots(
            _snapshot_rows(rows),
            id_key=id_key,
            text_key=text_key,
            at_key=at_key,
        )

    def _derive_from_snapshots(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        id_key: str,
        text_key: str,
        at_key: str | None,
    ) -> tuple[Session, ...]:
        use_timeout = self.timeout_minutes is not None
        if use_timeout and at_key is None:
            raise RedactionDriftError(
                "timeout_minutes requires at_key so inactivity gaps can be measured"
            )

        sessions: list[Session] = []
        member_ids: list[int] = []
        last_moment: datetime | None = None
        previous_moment: datetime | None = None
        seen_record_ids: set[int] = set()

        def close_session(reason: str) -> None:
            sessions.append(Session(tuple(member_ids), reason))
            member_ids.clear()

        for index, row in enumerate(rows, start=1):
            text = _text_of(row, text_key, index=index)
            record_id = coerce_record_id(
                _value_of(row, id_key, index=index, kind="record id"), origin=f"row {index}"
            )
            if record_id in seen_record_ids:
                raise RedactionDriftError("a session derivation must not repeat a member id")
            seen_record_ids.add(record_id)
            moment: datetime | None = None
            if use_timeout:
                moment = _normalized_moment(row, at_key, index=index)
                if previous_moment is not None:
                    try:
                        out_of_order = bool(moment < previous_moment)
                    except Exception:
                        # Aware vs naive datetimes do not compare; a raw
                        # TypeError here would break the everything-refuses-
                        # via-RedactionDriftError contract mid-derivation.
                        raise RedactionDriftError(
                            f"row {index} timestamp under {at_key!r} mixes timezone-aware "
                            "and timezone-naive values with earlier rows; make the "
                            "timestamps consistent before deriving"
                        ) from None
                    if out_of_order:
                        raise RedactionDriftError(
                            f"rows are not in time order at row {index}; "
                            f"sort by {at_key!r} before deriving"
                        )
                previous_moment = moment
                if member_ids and last_moment is not None:
                    try:
                        gap_minutes = (moment - last_moment).total_seconds() / 60.0
                        timed_out = bool(gap_minutes > self.timeout_minutes)
                    except Exception:
                        raise RedactionDriftError(
                            f"row {index} timestamp under {at_key!r} cannot be compared "
                            "with earlier rows"
                        ) from None
                    if timed_out:
                        close_session(TIMEOUT)
            if not member_ids:
                if self._cue_match(text, self.start_cues, self.is_start):
                    member_ids.append(record_id)
                    last_moment = moment
                continue
            member_ids.append(record_id)
            last_moment = moment
            if self._cue_match(text, self.end_cues, self.is_end):
                close_session(END_CUE)
        if member_ids:
            close_session(END_OF_DATA)
        return tuple(sessions)


def derive_layers(
    rows: Iterable[Mapping[str, Any]],
    *,
    detector: KeywordDetector | None = None,
    deriver: CueSessionDeriver | None = None,
    id_key: str = "record_id",
    text_key: str = "text",
    at_key: str | None = None,
    flag_key: str | None = "sensitive",
    order_keys: Sequence[str] | None = None,
) -> DerivedLayers:
    """Run both populated templates over one stable snapshot of the rows.

    ``rows`` may be any iterable (it is materialized once).  The result
    feeds :func:`jaenys.sql.sqlite.write_flags` and
    :func:`jaenys.sql.sqlite.write_span_layer` directly. When ``detector`` is
    omitted, the existing live flags under ``flag_key`` are preserved. This
    lets a caller derive spans around a flag layer produced elsewhere without
    clearing standalone flags. Pass a detector to replace the flag layer with
    that detector's decisions.
    """

    if detector is None and deriver is None:
        raise RedactionDriftError("derive_layers needs a detector, a session deriver, or both")
    if detector is not None and not isinstance(detector, KeywordDetector):
        raise RedactionDriftError("detector must be a KeywordDetector or None")
    if deriver is not None and not isinstance(deriver, CueSessionDeriver):
        raise RedactionDriftError("deriver must be a CueSessionDeriver or None")
    _validate_source_key(id_key, kind="record id key")
    _validate_source_key(text_key, kind="text key")
    if at_key is not None:
        _validate_source_key(at_key, kind="timestamp key")
    if flag_key is not None:
        _validate_source_key(flag_key, kind="flag key")
    row_list = _snapshot_rows(rows)
    source_record_ids_list: list[int] = []
    for index, row in enumerate(row_list, start=1):
        record_id = coerce_record_id(
            _value_of(row, id_key, index=index, kind="record id"),
            origin=f"row {index}",
        )
        row[id_key] = record_id
        source_record_ids_list.append(record_id)
    source_record_ids = tuple(source_record_ids_list)
    if len(set(source_record_ids)) != len(source_record_ids):
        raise RedactionDriftError("derivation rows must not repeat a record id")
    if detector is None:
        if flag_key is None:
            raise RedactionDriftError(
                "derive_layers needs flag_key when detector is omitted so the live "
                "flag layer can be preserved"
            )
        preserved_flagged_ids = frozenset(
            record_id
            for index, (record_id, row) in enumerate(
                zip(source_record_ids, row_list),
                start=1,
            )
            if coerce_flag(
                _value_of(row, flag_key, index=index, kind="flag"),
                origin=f"row {index}",
            )
            == 1
        )
    else:
        preserved_flagged_ids = frozenset()
    snapshot = DerivationSourceSnapshot._from_snapshot_rows(
        row_list,
        id_key=id_key,
        text_key=text_key,
        at_key=at_key,
        flag_key=flag_key,
        order_keys=order_keys,
    )
    return DerivedLayers(
        flagged_ids=(
            detector._flagged_ids_from_snapshots(
                row_list,
                id_key=id_key,
                text_key=text_key,
            )
            if detector is not None
            else preserved_flagged_ids
        ),
        sessions=(
            deriver._derive_from_snapshots(
                row_list,
                id_key=id_key,
                text_key=text_key,
                at_key=at_key,
            )
            if deriver is not None
            else ()
        ),
        source_record_ids=frozenset(source_record_ids),
        source_snapshot=snapshot,
    )
