"""Store-agnostic core of the Jaenys visibility engine.

Sensitivity is tracked at two independent layers:

* a live per-record flag on the primary store (``sensitive = 1``), and
* a separately derived layer of contiguous **spans** (groups of record ids
  whose surrounding context makes the whole stretch sensitive), plus a
  **mirror** of the flag layer captured when the spans were derived.

Every record resolves to one of three visibility states:

* ``VISIBLE``  -- not flagged, not in any span: serve normally.
* ``BLUR``     -- flagged but standalone (outside every span): deliverable,
  marked so the caller can blur/redact presentation.
* ``HIDDEN``   -- inside a derived span: never served on normal surfaces,
  regardless of the record's own flag.

The engine **fails closed**: if the live flag layer and the mirrored flag
layer cannot be proven equal (drift after an un-rebuilt flag edit, missing or
unreadable span store), helpers raise :class:`RedactionDriftError` instead of
serving records under stale isolation.

This module is pure Python with no storage dependencies.  SQL databases are
served by :mod:`jaenys.sql`; other stores implement the small adapter
protocol in :mod:`jaenys.adapters`.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

__all__ = [
    "VISIBLE",
    "BLUR",
    "HIDDEN",
    "RedactionDriftError",
    "LayerReceipt",
    "SchemaMapping",
    "DEFAULT_MAPPING",
    "Guard",
    "classify",
    "annotate_rows",
    "filter_visible_rows",
    "verify_layer_sync",
    "verify_drift_witness",
    "verify_guard_current",
    "span_member_digest",
    "span_version_member_digest",
    "load_guard_from_adapter",
    "assert_adapter_current",
    "adapter_status",
    "refusal_details",
    "coerce_record_id",
    "coerce_flag",
    "validate_name",
    "validate_namespace",
]

# Three visibility states for a single record.
VISIBLE = "visible"  # normal: flag = 0 AND not in-span -> clear everywhere
BLUR = "blur"  # standalone flagged: flag = 1 AND not in-span -> delivered, blurred
HIDDEN = "hidden"  # in-span: excluded from normal surfaces entirely

_REMEDIATIONS = {
    "flag_mirror_mismatch": "Rebuild the span derivation layer.",
    "span_layer_unavailable": "Restore or rebuild the span derivation layer.",
    "span_sources_missing": "Create or rebuild the span derivation layer.",
    "witness_span_unavailable": "Restore or rebuild the span derivation layer.",
    "witness_mismatch": "Rebuild the span derivation layer.",
    "span_membership_changed": "Reload the guard after rebuilding the span derivation layer.",
    "guard_refresh_missing": "Reload the guard through a library loader.",
    "unchecked_row_filter": "Load a guard from the backend and filter through that guard.",
    "sqlite_cleanup_failed": "Discard the SQLite connection and open a fresh one.",
    "invalid_receipt": "Repair the persisted layer receipt, then rebuild the span layer.",
    "span_publish_failed": "Retry the layer rebuild after resolving span-store access.",
    "span_journal_present": (
        "Close every SQLite connection, recover or checkpoint the span database, "
        "then retry the rebuild."
    ),
    "span_hardlink_unsupported": (
        "Remove the extra hard links or publish to one unaliased span path."
    ),
    "witness_unverifiable": "Pass the complete span membership ids when verifying the witness.",
    "witness_unavailable": "Rebuild the span layer with an independently stored receipt.",
    "adapter_snapshot_missing": "Use an adapter that provides one coherent verification snapshot.",
    "primary_ids_malformed": "Give every primary record one valid, distinct integer id.",
    "primary_flags_malformed": "Correct the primary flag values to 0 or 1.",
    "input_snapshot_changed": "Retry the read from a new verified snapshot.",
    "stale_input_record": "Fetch the record again from the verified primary store.",
    "stale_input_flags": "Fetch the records again from the verified primary store.",
    "derivation_hook_failed": "Correct the derivation hook, then rebuild the span layer.",
    "source_snapshot_changed": "Repeat derivation from one unchanged source snapshot.",
    "materialized_guard_operation_required": (
        "Use the two-connection materialized filtering helper for one fresh serve operation."
    ),
    "materialized_guard_reused": "Open fresh primary and span snapshots for the next read.",
    "materialized_connection_overlap": (
        "Use a single-connection guard when one connection can reach both layers."
    ),
    "sql_snapshot_order": "Open the primary snapshot before the span snapshot.",
    "sql_snapshot_reused": "Open a fresh snapshot pair for each materialized read.",
    "alias_required": "Use a non-empty outer table alias.",
    "console_columns_missing": (
        "Correct the column names with /start in the console or /mapping in the shell."
    ),
    "console_command_unknown": "Run /help to list the commands.",
    "console_config_invalid": "Correct or remove the local console configuration file.",
    "console_config_unwritable": "Choose a writable console configuration path.",
    "console_end_cues_missing": "Add an end cue or configure an inactivity timeout.",
    "console_policy_missing": "Configure keywords or session cues before deriving.",
    "console_primary_unreadable": "Correct the primary database path and make it readable.",
    "console_setting_unknown": (
        "Use a setting that /mapping lists: record_table, record_id_column, flag_column, "
        "text_column, or timestamp_column."
    ),
    "console_project_missing": (
        "Configure a project with /start in the console or /open in the shell."
    ),
    "console_source_columns_overlap": (
        "Use distinct record id, flag, text, and timestamp columns."
    ),
    "console_start_cues_missing": "Add a start cue before configuring session closure.",
    "console_timeout_invalid": "Set a finite timeout greater than zero.",
    "console_timestamp_required": "Configure a timestamp column before using a timeout.",
    "console_usage": "Run /help to see what the command accepts.",
    "mapping_file_invalid": (
        "Correct the mapping file, or write a fresh one with the template command."
    ),
    "database_paths_missing": "Provide both primary and span database paths.",
    "database_paths_overlap": "Use different files for the primary and span databases.",
    "database_paths_unverifiable": "Correct the database paths and retry.",
    "guard_mapping_mismatch": "Build and use the guard with the same schema mapping.",
    "guard_primary_mismatch": "Use the guard with the primary store from which it was loaded.",
    "guard_primary_transaction_active": (
        "Finish the active primary transaction, then load a new guard."
    ),
    "guard_primary_transaction_unknown": (
        "Use a connection whose primary transaction state can be verified."
    ),
    "guarded_read_transaction_active": (
        "Finish the active transaction before starting a guarded read."
    ),
    "guarded_sql_multiple_statements": "Send one SQL statement per guarded query.",
    "guarded_sql_syntax_unsupported": (
        "Rewrite the guarded query without escaped identifiers or executable comments."
    ),
    "orphan_span_members": (
        "Rebuild the span layer so every member refers to a live primary record."
    ),
    "primary_namespace_invalid": ("Configure the namespace that owns the mapped primary tables."),
    "primary_namespace_required": ("Configure the namespace that owns the mapped primary tables."),
    "primary_schema_missing": "Create the required primary fields or correct the mapping.",
    "primary_store_missing": "Restore or create the primary store before retrying.",
    "rebuild_generation_changed": "Retry after the active rebuild generation is stable.",
    "rebuild_in_progress": "Wait for the active rebuild to finish, then retry.",
    "rebuild_lock_unavailable": "Finish the competing rebuild, then retry.",
    "rebuild_verification_failed": (
        "Run status to see which check refused, correct the stores, then rebuild again."
    ),
    "reserved_alias": "Choose an outer table alias that is not reserved by the guard.",
    "source_snapshot_missing": (
        "Derive the layers from a captured source snapshot before publishing."
    ),
    "shell_busy": "Wait for the running command to finish, then retry.",
    "shell_unavailable": (
        "Install the shell extra with pip install 'jaenys[shell]', or use jaenys console."
    ),
    "shell_export_exists": "Choose a new export path or remove the existing file.",
    "shell_export_unwritable": "Choose a writable export path.",
    "span_namespace_required": "Configure the namespace that owns the span layer tables.",
    "span_store_missing": "Restore or create the span store, then rebuild the span layer.",
    "sql_integer_noncanonical": "Store record ids and flags as canonical SQL integers.",
    "sql_snapshot_changed": "Retry the read from a new stable SQL snapshot.",
    "sql_snapshot_conflict": "Finish the active transaction before opening a SQL snapshot.",
    "sql_snapshot_execution_required": (
        "Execute the guarded query through the predicate fetchall() method."
    ),
    "sql_snapshot_missing": "Open a verified SQL snapshot before serving.",
    "sql_snapshot_unsupported": "Use a supported transaction mode or a materialized guard.",
    "staged_span_mismatch": (
        "Discard the staged span data and rebuild it from the current source snapshot."
    ),
    "template_output_exists": "Choose a new template path or remove the existing file.",
    "template_output_missing": "Provide a path for the mapping template.",
    "template_output_unwritable": "Choose a writable mapping template path.",
    "unchecked_sql_predicate": "Use an attached guard or a materialized filtering helper.",
    "writer_transaction_active": "Finish the active writer transaction before rebuilding.",
}

# ``\Z`` (not ``$``) anchors the end: ``$`` also matches just before a trailing
# newline, so ``"records\n"`` would slip through and reach a SQL string.
_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\Z")

# Freshness callback: returns (span_layer_ready, span_sources, mirror_flagged_ids
# or None when the mirror is unavailable, current_span_member_ids or None when
# the span layer is not ready).  The member set lets verification catch span
# re-derivations that changed membership without touching any flag; producers
# accept the cost of one member read per verify (same order of work as the
# mirror read).  Must raise RedactionDriftError when the span store cannot be read --
# never return a guess.
RefreshCallback = Callable[
    [], "tuple[bool, tuple[str, ...], frozenset[int] | None, frozenset[int] | None]"
]
CurrentCallback = Callable[[], tuple[frozenset[int], frozenset[int]]]


class RedactionDriftError(RuntimeError):
    """Raised whenever the engine cannot prove it is safe to serve.

    Layer sync that cannot be verified is redaction drift; corrupt stored
    values, unreachable stores, and unsafe configuration are treated the
    same way, because serving through any of them could leak. Every
    refusal fails closed: the engine raises instead of guessing.
    """

    def __init__(self, message: str, *, code: str = "redaction_drift") -> None:
        super().__init__(message)
        self.code = code


def refusal_details(error: RedactionDriftError) -> dict[str, str]:
    """Return a stable, content-free code and operator action for a refusal."""

    return {
        "code": error.code,
        "remediation": _REMEDIATIONS.get(
            error.code, "Inspect the guarded stores and rebuild the span derivation layer."
        ),
    }


@dataclass(frozen=True)
class LayerReceipt:
    """Counts-only receipt of the span membership a derivation produced.

    Persist it somewhere independent of the span members themselves.  Adapter
    implementations return it as ``span_receipt`` in their coherent
    ``verification_state`` mapping
    so the engine can detect a wiped derived layer even when no record is
    currently flagged.
    """

    member_count: int
    member_digest: str

    def __post_init__(self) -> None:
        if type(self.member_count) is not int:
            raise RedactionDriftError(
                "layer receipt member_count must be an integer", code="invalid_receipt"
            )
        if self.member_count < 0:
            raise RedactionDriftError(
                "layer receipt member_count must not be negative", code="invalid_receipt"
            )
        if type(self.member_digest) is not str or not re.fullmatch(
            r"[0-9a-f]{64}", self.member_digest
        ):
            raise RedactionDriftError(
                "layer receipt member_digest is invalid", code="invalid_receipt"
            )

    @classmethod
    def from_members(cls, member_ids: Iterable[int]) -> "LayerReceipt":
        members = _canonical_record_id_set(
            member_ids,
            kind="layer receipt members",
            origin="layer receipt",
        )
        return cls(member_count=len(members), member_digest=span_member_digest(members))


def _safe_label(value: Any, *, fallback: str) -> str:
    """Keep caller-supplied labels short and inert inside refusal messages."""

    if (
        type(value) is str
        and 1 <= len(value) <= 64
        and all(
            character.isascii() and (character.isalnum() or character in " _-")
            for character in value
        )
    ):
        return value
    return fallback


def validate_name(name: str, *, kind: str = "identifier") -> str:
    """Validate a table/column/field name against a conservative allowlist."""

    kind = _safe_label(kind, fallback="identifier")
    if type(name) is not str or not _NAME_RE.match(name):
        raise RedactionDriftError(f"unsafe {kind}: {_safe_repr(name)}")
    return name


def validate_namespace(namespace: str, *, kind: str = "namespace") -> str:
    """Validate one identifier or a database.schema identifier pair."""

    kind = _safe_label(kind, fallback="namespace")
    if type(namespace) is not str:
        raise RedactionDriftError(f"unsafe {kind}: {_safe_repr(namespace)}")
    parts = namespace.split(".")
    if not 1 <= len(parts) <= 2 or any(not part for part in parts):
        raise RedactionDriftError(f"unsafe {kind}: <str>")
    for part in parts:
        validate_name(part, kind=kind)
    return namespace


def _origin_suffix(origin: str) -> str:
    return f" at {origin}" if origin else ""


def _safe_type_name(value: Any) -> str:
    """Return a fixed label without reading attributes from a custom class."""

    return {
        bool: "bool",
        int: "int",
        float: "float",
        str: "str",
        bytes: "bytes",
        bytearray: "bytearray",
        list: "list",
        tuple: "tuple",
        dict: "dict",
        set: "set",
        frozenset: "frozenset",
    }.get(type(value), "object")


def _safe_repr(value: Any) -> str:
    """Describe a value without embedding stored data in refusal text."""

    if value is None:
        return "None"
    return f"<{_safe_type_name(value)}>"


def _coerce_int(value: Any, *, what: str, origin: str) -> int:
    """Shared fail-closed body for :func:`coerce_record_id` / :func:`coerce_flag`.

    Accepts ints, digit strings,
    and integral floats/decimals (``3.0`` / ``Decimal("3")`` -- checked with
    ``int(value) == value`` so a non-integral value is refused rather than
    truncated; ``3.7`` truncating to ``3`` could silently mis-classify a
    record). A string must be a bare optional-sign digit run: underscored
    (``"1_0"``), padded (``" 7 "``), signed-plus (``"+7"``), and non-ASCII
    digit strings are refused because ``int()`` alone would accept them and
    silently remap the value. Strings skip the integral equality re-check
    (``int("7") == "7"`` is never true) since the run is already clean.
    ``None`` and junk strings raise :class:`RedactionDriftError` instead
    of a raw ValueError/TypeError.

    The offending value is rendered through :func:`_safe_repr`, which reports
    only the value type so a corrupt column cannot leak record data into a
    refusal message that later surfaces in status reports or on stderr.
    """

    if value is None:
        raise RedactionDriftError(f"{what} is missing{_origin_suffix(origin)}: {_safe_repr(value)}")
    if what != "flag" and isinstance(value, bool):
        raise RedactionDriftError(
            f"{what} is not an integer{_origin_suffix(origin)}: {_safe_repr(value)}"
        )
    if isinstance(value, str) and not re.fullmatch(r"-?[0-9]+", value):
        # int() accepts underscores, surrounding whitespace, a leading '+',
        # and non-ASCII digits; each would silently remap a corrupt id to a
        # different record, so only a bare optional-sign ASCII run passes.
        raise RedactionDriftError(
            f"{what} is not an integer{_origin_suffix(origin)}: {_safe_repr(value)}"
        )
    try:
        as_int = int(value)
    except Exception:
        raise RedactionDriftError(
            f"{what} is not an integer{_origin_suffix(origin)}: {_safe_repr(value)}"
        ) from None
    try:
        integral = isinstance(value, str) or bool(as_int == value)
    except Exception:
        raise RedactionDriftError(
            f"{what} is not an integer{_origin_suffix(origin)}: {_safe_repr(value)}"
        ) from None
    if not integral:
        raise RedactionDriftError(
            f"{what} is not an integral value{_origin_suffix(origin)}: {_safe_repr(value)}"
        )
    return as_int


def coerce_record_id(value: Any, *, origin: str = "") -> int:
    """Fail-closed conversion of a raw record id to ``int``.

    See :func:`_coerce_int` for the accepted shapes and refusal rules.
    """

    return _coerce_int(value, what="record id", origin=origin)


def coerce_flag(value: Any, *, origin: str = "") -> int:
    """Fail-closed conversion of a raw sensitivity flag to ``0`` or ``1``.

    See :func:`_coerce_int` for the accepted numeric shapes and refusal rules.
    On top of that, the flag domain is exactly ``{0, 1}``: any other integral
    value (``2``, ``-1``, ``"7"`` ...) is refused with a :class:`RedactionDriftError`.
    ``bool`` still coerces to ``1``/``0`` and is accepted. This closes a
    fail-open leak where a corrupt/nonstandard flag would be treated as
    "not flagged" on the Python/adapter path and served, while the SQL
    predicate (``flag = 0``) excludes it -- the store must refuse, not leak.
    """

    coerced = _coerce_int(value, what="flag", origin=origin)
    if coerced not in (0, 1):
        raise RedactionDriftError(
            f"flag must be 0 or 1{_origin_suffix(origin)}: {_safe_repr(value)}"
        )
    return coerced


@dataclass(frozen=True)
class SchemaMapping:
    """Names of the tables/columns (or collections/fields) the engine reads.

    The same mapping serves SQL and non-SQL stores: for document/KV stores the
    ``*_table`` fields name collections/keyspaces and the ``*_column`` fields
    name document fields.

    Layers:

    * ``record_table`` lives in the **primary** store and carries the live
      per-record flag (``flag_column``).
    * ``primary_namespace`` (optional for SQLite, required by SQL readers on
      other engines) identifies the schema/database that owns ``record_table``
      and ``meta_table``. This keeps verification independent of a mutable
      connection search path.
    * ``span_member_table`` lives in the **span** store and lists record ids
      belonging to derived spans.
    * ``mirror_table`` also lives in the span store; rows with
      ``mirror_reason_column = reason_flagged`` mirror the flag layer as it
      was when spans were last derived (the freshness witness), and rows with
      ``reason_span`` record span membership in stores using the single-table
      shape.
    * ``span_group_table`` (optional) groups span members and may scope them
      to a source version via ``span_group_version_column``.
    * ``span_namespace`` identifies the schema/database qualifier under which
      the span-layer tables are reachable. SQL readers require it on
      non-SQLite engines; adapters and SQLite may leave it unset.
    * ``meta_table`` names the drift-witness table in the **primary** store;
      the layer writers record the span-member count and digest there so a
      lost span store refuses even with zero flags. Setting it to ``None``
      disables witness storage and therefore makes serving refuse.
    """

    record_table: str = "records"
    record_id_column: str = "record_id"
    flag_column: str = "sensitive"
    span_member_table: str = "span_members"
    span_member_id_column: str = "record_id"
    mirror_table: str = "sensitive_records"
    mirror_id_column: str = "record_id"
    mirror_reason_column: str = "copy_reason"
    mirror_flag_column: str = "source_flag"
    reason_flagged: str = "flagged"
    reason_span: str = "span"
    span_group_table: str | None = "spans"
    span_group_id_column: str = "span_id"
    span_group_version_column: str | None = "source_version_id"
    span_namespace: str | None = None
    # The drift-witness table lives in the PRIMARY store and records that
    # a span derivation was written (member count + digest), so a lost or
    # emptied span store refuses even when zero records are flagged.  Its
    # column names are fixed (the table is wholly engine-owned); set to None
    # to disable the witness entirely.
    meta_table: str | None = "span_store_meta"
    # Kept after the existing 0.1 fields so positional construction remains
    # compatible. New code should use keyword arguments for every mapping.
    primary_namespace: str | None = None

    def __post_init__(self) -> None:
        for field_name in (
            "record_table",
            "record_id_column",
            "flag_column",
            "span_member_table",
            "span_member_id_column",
            "mirror_table",
            "mirror_id_column",
            "mirror_reason_column",
            "mirror_flag_column",
            "span_group_id_column",
        ):
            validate_name(getattr(self, field_name), kind=field_name)
        for optional_name in (
            "span_group_table",
            "span_group_version_column",
            "primary_namespace",
            "span_namespace",
            "meta_table",
        ):
            value = getattr(self, optional_name)
            if value is not None:
                if optional_name in {"primary_namespace", "span_namespace"}:
                    validate_namespace(value, kind=optional_name)
                else:
                    validate_name(value, kind=optional_name)
        for reason_name in ("reason_flagged", "reason_span"):
            value = getattr(self, reason_name)
            if not isinstance(value, str) or not value:
                raise RedactionDriftError(f"{reason_name} must be a non-empty string")
        if self.reason_flagged == self.reason_span:
            raise RedactionDriftError("reason_flagged and reason_span must differ")
        if self.record_id_column == self.flag_column:
            raise RedactionDriftError("record_id_column and flag_column must differ")
        if self.span_member_id_column == self.span_group_id_column:
            raise RedactionDriftError("span_member_id_column and span_group_id_column must differ")
        if (
            self.span_group_version_column is not None
            and self.span_group_version_column == self.span_group_id_column
        ):
            raise RedactionDriftError(
                "span_group_version_column and span_group_id_column must differ"
            )
        if "position" in {
            self.span_member_id_column,
            self.span_group_id_column,
        }:
            raise RedactionDriftError(
                "span member columns must not use the reserved position column"
            )
        mirror_columns = {
            self.mirror_id_column,
            self.mirror_reason_column,
            self.mirror_flag_column,
        }
        if len(mirror_columns) != 3:
            raise RedactionDriftError(
                "mirror_id_column, mirror_reason_column, and mirror_flag_column must differ"
            )
        span_tables = [self.span_member_table, self.mirror_table]
        if self.span_group_table is not None:
            span_tables.append(self.span_group_table)
        if len(set(span_tables)) != len(span_tables):
            raise RedactionDriftError("span member, mirror, and group tables must differ")
        if self.meta_table is not None and self.meta_table == self.record_table:
            raise RedactionDriftError("meta_table and record_table must differ")


DEFAULT_MAPPING = SchemaMapping()


def _canonical_record_id_set(
    record_ids: Iterable[int], *, kind: str, origin: str
) -> frozenset[int]:
    if isinstance(record_ids, (str, bytes, bytearray, Mapping)):
        raise RedactionDriftError(f"{kind} must be a collection of record ids")
    try:
        raw_ids = tuple(record_ids)
    except Exception:
        raise RedactionDriftError(f"{kind} must be an iterable of record ids") from None
    canonical = tuple(coerce_record_id(record_id, origin=origin) for record_id in raw_ids)
    if len(set(canonical)) != len(canonical):
        raise RedactionDriftError(f"{kind} contain canonical duplicate record ids")
    return frozenset(canonical)


def _canonical_span_member_ids(member_ids: Iterable[int]) -> frozenset[int]:
    return _canonical_record_id_set(
        member_ids,
        kind="span_member_ids",
        origin="span_member_ids",
    )


def _classify_canonical(record_id: Any, flag: Any, span_member_ids: frozenset[int]) -> str:
    canonical_id = coerce_record_id(record_id)
    canonical_flag = coerce_flag(flag)
    return _resolved_state(canonical_id, canonical_flag, span_member_ids)


def _resolved_state(
    record_id: int,
    flag: int,
    span_member_ids: frozenset[int],
) -> str:
    if record_id in span_member_ids:
        return HIDDEN
    if flag != 0:
        return BLUR
    return VISIBLE


def _classify_unchecked(record_id: int, flag: int, span_member_ids: frozenset[int]) -> str:
    """Return the visibility state for one record from a caller-supplied member set.

    HIDDEN if the id is in a derived span; otherwise BLUR when the per-record
    flag is set (standalone flagged); otherwise VISIBLE.

    Both inputs go through the fail-closed coercers rather than a raw
    ``int()``: ``coerce_record_id`` refuses non-integral ids instead of
    truncating them (``3.7`` would otherwise become record ``3``), and
    ``coerce_flag`` refuses any flag outside ``{0, 1}`` -- so a corrupt flag
    (``2``, ``-1``) makes this **refuse** with :class:`RedactionDriftError` rather
    than silently classifying VISIBLE and leaking the record.  Post-coercion
    the flag is exactly ``0`` or ``1``; ``!= 0`` is used as belt-and-braces.
    """

    return _classify_canonical(record_id, flag, _canonical_span_member_ids(span_member_ids))


def classify(record_id: int, flag: int, span_member_ids: frozenset[int]) -> str:
    """Refuse classification from an unverified span-member set.

    A raw member set cannot prove that the primary flags, span mirror, and
    drift witness agree. Load a guard from a backend and call
    :meth:`Guard.classify` instead.
    """

    raise RedactionDriftError(
        "classify cannot prove layer freshness; load a guard and call guard.classify.",
        code="unchecked_row_filter",
    )


def _row_value(row: Mapping[str, Any], key: str) -> Any:
    try:
        return row[key]
    except (IndexError, KeyError, TypeError):
        raise RedactionDriftError(
            "row must include the record id and flag keys for visibility filtering"
        ) from None


def _snapshot_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Copy one input row before reading fields or returning content."""

    try:
        if not isinstance(row, Mapping) and not callable(getattr(row, "keys", None)):
            raise TypeError
        return dict(row)
    except Exception:
        raise RedactionDriftError("row could not be copied for visibility filtering") from None


def _snapshot_visibility_rows(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(rows, (str, bytes, bytearray, Mapping)):
        raise RedactionDriftError("visibility filtering rows must be an iterable of mappings")
    try:
        return [_snapshot_row(row) for row in rows]
    except RedactionDriftError:
        raise
    except Exception:
        raise RedactionDriftError(
            "visibility filtering could not read a stable row collection"
        ) from None


def _annotate_rows_unchecked(
    rows: Iterable[Mapping[str, Any]],
    *,
    span_member_ids: frozenset[int],
    id_key: str = "record_id",
    flag_key: str = "sensitive",
) -> list[dict[str, Any]]:
    """Keep normal + standalone-flagged rows, drop in-span rows, mark blur.

    Each kept row is shallow-copied to a plain ``dict`` with an added
    ``"blurred"`` boolean (True for standalone flagged, False for normal).
    Only in-span rows are dropped.  Rows missing either key are rejected
    because silently accepting them would make a serve path easy to misuse.
    The added ``"blurred"`` key overwrites any pre-existing key of that name
    in the row.
    """

    canonical_members = _canonical_span_member_ids(span_member_ids)
    annotated: list[dict[str, Any]] = []
    for row_snapshot in _snapshot_visibility_rows(rows):
        record_id = coerce_record_id(_row_value(row_snapshot, id_key), origin="row")
        flag = coerce_flag(_row_value(row_snapshot, flag_key), origin="row")
        state = _resolved_state(record_id, flag, canonical_members)
        if state == HIDDEN:
            continue
        row_snapshot["blurred"] = state == BLUR
        annotated.append(row_snapshot)
    return annotated


def _filter_visible_rows_unchecked(
    rows: Iterable[Mapping[str, Any]],
    *,
    span_member_ids: frozenset[int],
    id_key: str = "record_id",
    flag_key: str = "sensitive",
) -> list[Mapping[str, Any]]:
    """Strict filter: return shallow copies of fully VISIBLE rows."""

    canonical_members = _canonical_span_member_ids(span_member_ids)
    filtered: list[Mapping[str, Any]] = []
    for row_snapshot in _snapshot_visibility_rows(rows):
        record_id = coerce_record_id(_row_value(row_snapshot, id_key), origin="row")
        flag = coerce_flag(_row_value(row_snapshot, flag_key), origin="row")
        if _resolved_state(record_id, flag, canonical_members) == VISIBLE:
            filtered.append(row_snapshot)
    return filtered


def annotate_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    span_member_ids: frozenset[int],
    id_key: str = "record_id",
    flag_key: str = "sensitive",
) -> list[dict[str, Any]]:
    """Refuse row filtering from an unverified span-member set.

    Load a guard from a backend and call :meth:`Guard.annotate_rows` so the
    live flags, mirror, drift witness, and input rows are verified together.
    """

    raise RedactionDriftError(
        "annotate_rows cannot prove layer freshness; load a guard and call guard.annotate_rows.",
        code="unchecked_row_filter",
    )


def filter_visible_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    span_member_ids: frozenset[int],
    id_key: str = "record_id",
    flag_key: str = "sensitive",
) -> list[Mapping[str, Any]]:
    """Refuse strict filtering from an unverified span-member set.

    Load a guard from a backend and call :meth:`Guard.filter_rows` so the
    complete layer state is checked before any row is returned.
    """

    raise RedactionDriftError(
        "filter_visible_rows cannot prove layer freshness; load a guard and call "
        "guard.filter_rows.",
        code="unchecked_row_filter",
    )


@dataclass(frozen=True)
class Guard:
    """Materialized span exclusions loaded from a span store or adapter.

    ``span_member_ids`` is the ID set of every record inside a derived span.
    ``span_layer_ready`` records whether a usable span layer existed at load
    time; ``span_sources`` names the span shapes that were detected.

    ``_refresh`` re-reads the span layer for freshness verification.  Guards
    built by the library loaders always carry it; a hand-built guard without
    one always fails closed in :func:`verify_guard_current`.
    """

    # repr=False (compare unchanged): this set can hold millions of ids, and
    # dumping the whole frozenset into the dataclass repr makes any log line
    # that renders a guard unusable.
    span_member_ids: frozenset[int] = field(repr=False)
    span_layer_ready: bool
    span_sources: tuple[str, ...] = ()
    origin: str = ""
    mapping: SchemaMapping = DEFAULT_MAPPING
    layer_receipt: LayerReceipt | None = None
    _refresh: RefreshCallback | None = field(default=None, compare=False, repr=False)
    _assert_current: CurrentCallback | None = field(default=None, compare=False, repr=False)
    _adapter_identity: Any = field(default=None, compare=False, repr=False)
    _primary_identity: Any = field(default=None, compare=False, repr=False)
    _sql_connection_scoped: bool = field(default=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        if type(self.origin) is not str:
            raise RedactionDriftError("Guard.origin must be a string")
        if type(self.span_layer_ready) is not bool:
            raise RedactionDriftError("Guard.span_layer_ready must be a boolean")
        if type(self._sql_connection_scoped) is not bool:
            raise RedactionDriftError("Guard SQL scope marker must be a boolean")
        if not isinstance(self.span_sources, tuple) or any(
            type(source) is not str or not source for source in self.span_sources
        ):
            raise RedactionDriftError("Guard.span_sources must be a tuple of non-empty strings")
        if isinstance(self.span_member_ids, (str, bytes, bytearray, Mapping)):
            raise RedactionDriftError("Guard.span_member_ids must be a collection of ids")
        try:
            raw_members = tuple(self.span_member_ids)
        except Exception:
            raise RedactionDriftError("Guard.span_member_ids must be an iterable of ids") from None
        members = tuple(
            coerce_record_id(record_id, origin="Guard.span_member_ids") for record_id in raw_members
        )
        if len(set(members)) != len(members):
            raise RedactionDriftError(
                "Guard.span_member_ids must not contain canonical duplicate ids"
            )
        if not isinstance(self.mapping, SchemaMapping):
            raise RedactionDriftError("Guard.mapping must be a SchemaMapping")
        if self.layer_receipt is not None and not isinstance(self.layer_receipt, LayerReceipt):
            raise RedactionDriftError(
                "Guard.layer_receipt must be a LayerReceipt or None",
                code="invalid_receipt",
            )
        object.__setattr__(self, "span_member_ids", frozenset(members))

    def _verify_before_serve(self) -> tuple[frozenset[int], frozenset[int]]:
        if self._sql_connection_scoped:
            raise RedactionDriftError(
                "connection-based SQL guards are operation-scoped; use the "
                "materialized SQL filtering helper.",
                code="materialized_guard_operation_required",
            )
        if self._assert_current is not None:
            try:
                snapshot = self._assert_current()
                if not isinstance(snapshot, tuple) or len(snapshot) != 2:
                    raise TypeError
                record_ids = _canonical_record_id_set(
                    snapshot[0],
                    kind="guard record snapshot",
                    origin=self.origin,
                )
                flagged_ids = _canonical_record_id_set(
                    snapshot[1],
                    kind="guard flag snapshot",
                    origin=self.origin,
                )
            except RedactionDriftError:
                raise
            except Exception:
                raise RedactionDriftError(
                    "guard freshness source failed while reading live state",
                    code="guard_refresh_missing",
                ) from None
            if not flagged_ids <= record_ids:
                raise RedactionDriftError(
                    "guard freshness source returned flags for unknown records",
                    code="stale_input_flags",
                )
            return record_ids, flagged_ids
        raise RedactionDriftError(
            "guard is not bound to a live flag source; call the backend freshness "
            "check before serving through it.",
            code="guard_refresh_missing",
        )

    def _verify_after_serve(self, before: tuple[frozenset[int], frozenset[int]]) -> None:
        after = self._verify_before_serve()
        if after != before:
            raise RedactionDriftError(
                "the live record or flag snapshot changed during filtering; retry the read.",
                code="input_snapshot_changed",
            )

    def assert_current(self) -> None:
        """Refuse unless this guard still matches its bound live stores."""

        self._verify_before_serve()

    @staticmethod
    def _verify_input_flag(
        record_id: Any,
        flag: Any,
        snapshot: tuple[frozenset[int], frozenset[int]],
    ) -> tuple[int, int]:
        canonical_id = coerce_record_id(record_id, origin="row")
        canonical_flag = coerce_flag(flag, origin="row")
        record_ids, flagged_ids = snapshot
        if canonical_id not in record_ids:
            raise RedactionDriftError(
                "an input row is absent from the verified primary record snapshot; "
                "fetch it again before serving.",
                code="stale_input_record",
            )
        if (canonical_id in flagged_ids) != (canonical_flag == 1):
            raise RedactionDriftError(
                "input rows do not match the verified live flag snapshot; fetch them "
                "again before serving.",
                code="stale_input_flags",
            )
        return canonical_id, canonical_flag

    def classify(self, record_id: int, flag: int) -> str:
        snapshot = self._verify_before_serve()
        canonical_id, canonical_flag = self._verify_input_flag(record_id, flag, snapshot)
        state = _resolved_state(canonical_id, canonical_flag, self.span_member_ids)
        self._verify_after_serve(snapshot)
        return state

    def annotate_rows(
        self,
        rows: Iterable[Mapping[str, Any]],
        *,
        id_key: str = "record_id",
        flag_key: str = "sensitive",
    ) -> list[dict[str, Any]]:
        snapshot = self._verify_before_serve()
        result = self._resolve_rows(
            rows,
            snapshot,
            id_key=id_key,
            flag_key=flag_key,
            include_blur=True,
        )
        self._verify_after_serve(snapshot)
        return result

    def _resolve_rows(
        self,
        rows: Iterable[Mapping[str, Any]],
        snapshot: tuple[frozenset[int], frozenset[int]],
        *,
        id_key: str,
        flag_key: str,
        include_blur: bool,
    ) -> list[dict[str, Any]]:
        """Resolve rows already covered by a verified primary snapshot."""

        row_list = _snapshot_visibility_rows(rows)
        result: list[dict[str, Any]] = []
        for row in row_list:
            record_id, flag = self._verify_input_flag(
                _row_value(row, id_key),
                _row_value(row, flag_key),
                snapshot,
            )
            state = _resolved_state(record_id, flag, self.span_member_ids)
            if state == HIDDEN:
                continue
            if include_blur:
                row["blurred"] = state == BLUR
                result.append(row)
            elif state == VISIBLE:
                result.append(row)
        return result

    def filter_rows(
        self,
        rows: Iterable[Mapping[str, Any]],
        *,
        id_key: str = "record_id",
        flag_key: str = "sensitive",
    ) -> list[Mapping[str, Any]]:
        snapshot = self._verify_before_serve()
        result = self._resolve_rows(
            rows,
            snapshot,
            id_key=id_key,
            flag_key=flag_key,
            include_blur=False,
        )
        self._verify_after_serve(snapshot)
        return result


def _origin_label(origin: str) -> str:
    return origin or "span store"


def verify_layer_sync(
    live_flagged_ids: Iterable[int],
    *,
    span_layer_ready: bool,
    span_sources: tuple[str, ...],
    mirror_flagged_ids: frozenset[int] | None,
    origin: str = "",
) -> None:
    """Fail closed unless the two sensitivity layers provably agree.

    This is the single decision point every backend routes through:

    * span layer or mirror missing/unusable, even with no live flags -> refuse;
    * live flags exist but no span source was detected -> refuse (a fresh
      flag edit can imply a new span no stale table knows to hide);
    * mirror unavailable or structurally incomplete -> refuse;
    * mirror differs from the live flag layer in either direction -> refuse.
    """

    if type(span_layer_ready) is not bool:
        raise RedactionDriftError(
            "span layer readiness must be a boolean",
            code="span_layer_unavailable",
        )
    if not isinstance(span_sources, tuple) or any(
        type(source) is not str or not source for source in span_sources
    ):
        raise RedactionDriftError(
            "span sources must be a tuple of non-empty strings",
            code="span_sources_missing",
        )
    live = _canonical_record_id_set(
        live_flagged_ids,
        kind="live_flagged_ids",
        origin=origin,
    )
    label = _origin_label(origin)
    if not span_layer_ready:
        raise RedactionDriftError(
            f"redaction drift risk at {label}: span isolation and its flag mirror "
            "are unavailable; restore or rebuild the span derivation layer before "
            "serving.",
            code="span_layer_unavailable",
        )
    if not span_sources:
        raise RedactionDriftError(
            f"redaction drift risk at {label}: no span-layer tables were found; "
            "rebuild the span derivation layer before serving.",
            code="span_sources_missing",
        )
    if mirror_flagged_ids is None:
        raise RedactionDriftError(
            f"redaction drift risk at {label}: the flagged-record mirror is unavailable; "
            "rebuild the span derivation layer before serving.",
            code="flag_mirror_mismatch",
        )
    mirror = _canonical_record_id_set(
        mirror_flagged_ids,
        kind="mirror_flagged_ids",
        origin=origin,
    )
    if mirror != live:
        raise RedactionDriftError(
            f"redaction drift at {label}: span isolation is stale relative to the "
            "live flag layer; rebuild the span derivation layer before serving.",
            code="flag_mirror_mismatch",
        )


def span_member_digest(member_ids: Iterable[int]) -> str:
    """Deterministic, order-independent digest of a span-member id set.

    Recorded in the primary store's drift witness by the layer writers
    and compared by :func:`verify_drift_witness`.  Only record ids are
    hashed -- never record content.
    """

    ids = sorted(
        _canonical_record_id_set(
            member_ids,
            kind="span member digest input",
            origin="span member digest",
        )
    )
    digest = hashlib.sha256()
    for index, record_id in enumerate(ids):
        if index:
            digest.update(b",")
        digest.update(str(record_id).encode("ascii"))
    return digest.hexdigest()


def span_version_member_digest(version_members: Iterable[tuple[int, int]]) -> str:
    """Digest distinct ``(version id, record id)`` exclusion pairs."""

    if isinstance(version_members, (str, bytes, bytearray, Mapping)):
        raise RedactionDriftError("version receipt members must be a collection of pairs")
    try:
        raw_pairs = tuple(version_members)
    except Exception:
        raise RedactionDriftError("version receipt members must be an iterable of pairs") from None
    pairs_set: set[tuple[int, int]] = set()
    for raw_pair in raw_pairs:
        if isinstance(raw_pair, (str, bytes, bytearray, Mapping)):
            raise RedactionDriftError("each version receipt member must be a two-item pair")
        try:
            version_id, record_id = raw_pair
        except Exception:
            raise RedactionDriftError(
                "each version receipt member must be a two-item pair"
            ) from None
        pairs_set.add(
            (
                _coerce_int(version_id, what="span version id", origin="version receipt"),
                coerce_record_id(record_id, origin="version receipt"),
            )
        )
    digest = hashlib.sha256()
    for index, (version_id, record_id) in enumerate(sorted(pairs_set)):
        if index:
            digest.update(b",")
        digest.update(f"{version_id}:{record_id}".encode("ascii"))
    return digest.hexdigest()


def verify_drift_witness(
    witness: tuple[int, str] | LayerReceipt | None,
    *,
    span_layer_ready: bool,
    span_member_ids: Iterable[int] | None = None,
    span_member_count: int | None = None,
    origin: str = "",
) -> None:
    """Fail closed unless the span layer satisfies the recorded drift witness.

    ``witness`` is what the primary store recorded at write time:
    ``(member_count, member_digest)``. A missing witness refuses because a
    never-derived store cannot be distinguished from deleted verification
    metadata.

    The witness closes the zero-flag hole: with no flagged records the
    flag-mirror comparison is vacuous, so a deleted or emptied span store
    would otherwise silently serve formerly in-span rows.  With a witness:

    * span layer unavailable, including for an empty receipt -> **refuse**;
    * span layer present -> its membership must match the witness by digest,
      which requires the materialized member set (``span_member_ids``);
      mismatch -> **refuse**.

    ``span_member_count`` alone never verifies: the count is validated and
    the call then refuses with ``witness_unverifiable`` even on an exact
    match, because a count cannot prove which members are present.  Pass the
    full member ids so the digest can be checked.
    """

    if type(span_layer_ready) is not bool:
        raise RedactionDriftError(
            "span layer readiness must be a boolean",
            code="span_layer_unavailable",
        )
    if witness is None:
        raise RedactionDriftError(
            "the derived layer has no independently stored receipt; refusing normal output.",
            code="witness_unavailable",
        )
    if isinstance(witness, LayerReceipt):
        receipt = witness
    else:
        try:
            if not isinstance(witness, tuple) or len(witness) != 2:
                raise TypeError
            receipt = LayerReceipt(member_count=witness[0], member_digest=witness[1])
        except RedactionDriftError:
            raise
        except Exception:
            raise RedactionDriftError(
                "layer receipt has an invalid shape", code="invalid_receipt"
            ) from None
    count = receipt.member_count
    label = _origin_label(origin)
    if not span_layer_ready:
        raise RedactionDriftError(
            f"redaction drift at {label}: the primary store records a span "
            f"derivation with {count} member(s), but no span layer is available; "
            "restore or rebuild the span store before serving.",
            code="witness_span_unavailable",
        )
    if span_member_ids is not None:
        actual = LayerReceipt.from_members(span_member_ids)
        if actual != receipt:
            raise RedactionDriftError(
                f"redaction drift at {label}: the span layer does not match the "
                "derivation recorded in the primary store; rebuild the span "
                "derivation layer before serving.",
                code="witness_mismatch",
            )
        return
    if span_member_count is not None:
        if (
            isinstance(span_member_count, bool)
            or not isinstance(span_member_count, int)
            or span_member_count < 0
        ):
            raise RedactionDriftError(
                "span member count must be a non-negative integer", code="invalid_receipt"
            )
        raise RedactionDriftError(
            f"cannot verify the drift witness at {label} from a member count alone; "
            "provide the complete member ids so the digest can be checked.",
            code="witness_unverifiable",
        )
    raise RedactionDriftError(
        f"cannot verify the drift witness at {label}: no span membership "
        "information was provided; refusing normal output.",
        code="witness_unverifiable",
    )


def _verify_guard_layers_current(
    live_flagged_ids: Iterable[int], guard: Guard
) -> tuple[bool, frozenset[int] | None]:
    """Verify live flags, mirror, and membership, returning the current layer."""

    live = _canonical_record_id_set(
        live_flagged_ids,
        kind="live_flagged_ids",
        origin=guard.origin,
    )
    if guard._refresh is None:
        raise RedactionDriftError(
            "guard has no freshness source; reload it through a library loader before serving.",
            code="guard_refresh_missing",
        )
    try:
        refreshed = guard._refresh()
        if not isinstance(refreshed, tuple) or len(refreshed) != 4:
            raise TypeError
        ready, sources, mirror, current_members = refreshed
    except RedactionDriftError:
        raise
    except Exception:
        raise RedactionDriftError(
            "guard freshness source failed while reading the span layer",
            code="guard_refresh_missing",
        ) from None
    if type(ready) is not bool:
        raise RedactionDriftError(
            "span layer readiness must be a boolean",
            code="span_layer_unavailable",
        )
    if guard.span_layer_ready and not ready:
        raise RedactionDriftError(
            f"redaction drift: span layer at {_origin_label(guard.origin)} "
            "became unavailable since this guard was loaded; restore or rebuild "
            "the span store before serving.",
            code="span_layer_unavailable",
        )
    verify_layer_sync(
        live,
        span_layer_ready=ready,
        span_sources=sources,
        mirror_flagged_ids=mirror,
        origin=guard.origin,
    )
    canonical_members = (
        _canonical_record_id_set(
            current_members,
            kind="current span member ids",
            origin=guard.origin,
        )
        if current_members is not None
        else None
    )
    if ready and canonical_members is not None and canonical_members != guard.span_member_ids:
        raise RedactionDriftError(
            f"redaction drift: span membership at {_origin_label(guard.origin)} "
            "changed since this guard was loaded; reload the guard before serving.",
            code="span_membership_changed",
        )
    return ready, canonical_members


def verify_guard_current(
    live_flagged_ids: Iterable[int],
    guard: Guard,
    *,
    witness: tuple[int, str] | LayerReceipt | None = None,
) -> None:
    """Re-verify a loaded guard against the live flag layer, failing closed.

    A flag edit on the primary store takes effect immediately, while the
    span/mirror layers only change on a rebuild.  Until the rebuild happens,
    serving normal rows is unsafe: a newly recognized span can contain
    neutral records that no stale member table knows to hide.

    Beyond the flag/mirror comparison, the refresh's current member set is
    compared against the guard's loaded ``span_member_ids``: a span
    re-derivation can change membership without touching a single flag (a
    derivation-config change pulling new neutral records into spans), and a
    long-lived materialized guard would otherwise keep serving its stale
    frozen set.  Membership drift refuses -- the new set is never silently
    adopted, because callers may already hold predicates built from the old
    ids. Verification also requires a drift witness. Adapter guards carry
    their receipt on the guard. SQL callers pass the primary-store witness
    through ``witness``.
    """

    if guard._sql_connection_scoped:
        raise RedactionDriftError(
            "connection-based SQL guards are operation-scoped; use the "
            "materialized SQL filtering helper.",
            code="materialized_guard_operation_required",
        )
    ready, current_members = _verify_guard_layers_current(live_flagged_ids, guard)
    receipt = witness if witness is not None else guard.layer_receipt
    verify_drift_witness(
        receipt,
        span_layer_ready=ready,
        span_member_ids=current_members,
        origin=guard.origin,
    )


# ---------------------------------------------------------------------------
# Adapter path (non-SQL stores).  Adapters implement the five-method protocol
# in jaenys.adapters.protocol (verification_state plus four direct reads);
# consumption here is structural, so any object with the right methods works.
# ---------------------------------------------------------------------------


def _adapter_origin(adapter: Any) -> str:
    """Return a safe display name without trusting an adapter property."""

    fallback = "adapter"
    try:
        name = getattr(adapter, "name", fallback)
    except Exception:
        return fallback
    if (
        type(name) is not str
        or not name
        or name != name.strip()
        or any(ord(character) < 32 or ord(character) == 127 for character in name)
    ):
        return fallback
    return name


def _coerce_adapter_receipt(raw: Any, *, origin: str) -> LayerReceipt | None:
    """Validate one receipt read as part of an adapter snapshot."""

    if raw is None:
        return None
    if isinstance(raw, LayerReceipt):
        return raw
    if isinstance(raw, tuple) and len(raw) == 2:
        count, digest = raw
        return LayerReceipt(member_count=count, member_digest=digest)
    raise RedactionDriftError(
        f"adapter receipt at {origin} has an invalid shape", code="invalid_receipt"
    )


def _adapter_snapshot(
    adapter: Any,
) -> tuple[
    bool,
    tuple[str, ...],
    frozenset[int] | None,
    frozenset[int] | None,
    frozenset[int],
    frozenset[int],
    LayerReceipt | None,
    dict[str, Any],
]:
    """Read one coherent verification snapshot from an adapter.

    Separate member, mirror, and flag reads cannot prove that they describe
    one store generation. Adapters used for serving therefore provide a
    ``verification_state`` mapping that contains every verification input
    and the counts reported by status.
    """

    origin = _adapter_origin(adapter)
    try:
        reader = getattr(adapter, "verification_state", None)
    except Exception:
        raise RedactionDriftError(
            f"adapter {origin} cannot provide a coherent verification snapshot; "
            "refusing normal output.",
            code="adapter_snapshot_missing",
        ) from None
    if reader is None:
        raise RedactionDriftError(
            f"adapter {origin} cannot provide a coherent verification snapshot; "
            "refusing normal output.",
            code="adapter_snapshot_missing",
        )
    try:
        raw = reader()
    except RedactionDriftError:
        raise
    except Exception:
        raise RedactionDriftError(
            f"adapter {origin} could not read a coherent verification snapshot; "
            "refusing normal output."
        ) from None
    if not isinstance(raw, Mapping):
        raise RedactionDriftError(
            f"adapter verification snapshot at {origin} has an invalid shape",
            code="adapter_snapshot_missing",
        )
    try:
        raw = dict(raw)
    except Exception:
        raise RedactionDriftError(
            f"adapter verification snapshot at {origin} could not be read as a stable mapping",
            code="adapter_snapshot_missing",
        ) from None
    required = {
        "span_member_ids",
        "mirror_flagged_ids",
        "record_ids",
        "flagged_ids",
        "span_receipt",
        "counts",
    }
    if not required <= raw.keys():
        raise RedactionDriftError(
            f"adapter verification snapshot at {origin} is incomplete",
            code="adapter_snapshot_missing",
        )

    def coerce_id_set(value: Any, *, field_name: str) -> frozenset[int]:
        if isinstance(value, (str, bytes, bytearray, Mapping)):
            raise RedactionDriftError(
                f"adapter verification snapshot field {field_name} at {origin} "
                "has an invalid container"
            )
        try:
            raw_values = tuple(value)
        except Exception:
            raise RedactionDriftError(
                f"adapter verification snapshot field {field_name} at {origin} "
                "is not an id collection"
            ) from None
        canonical = tuple(coerce_record_id(record_id, origin=origin) for record_id in raw_values)
        if len(set(canonical)) != len(canonical):
            raise RedactionDriftError(
                f"adapter verification snapshot field {field_name} at {origin} "
                "contains duplicate record ids"
            )
        return frozenset(canonical)

    raw_members = raw["span_member_ids"]
    ready = raw_members is not None
    members = coerce_id_set(raw_members, field_name="span_member_ids") if ready else None
    raw_mirror = raw["mirror_flagged_ids"]
    mirror = (
        coerce_id_set(raw_mirror, field_name="mirror_flagged_ids")
        if raw_mirror is not None
        else None
    )
    record_ids = coerce_id_set(raw["record_ids"], field_name="record_ids")
    flagged = coerce_id_set(raw["flagged_ids"], field_name="flagged_ids")
    if not flagged <= record_ids:
        raise RedactionDriftError(
            f"adapter verification snapshot at {origin} has flags for missing records"
        )
    if members is not None and not members <= record_ids:
        raise RedactionDriftError(
            f"adapter verification snapshot at {origin} has orphan span members",
            code="orphan_span_members",
        )
    if mirror is not None and not mirror <= record_ids:
        raise RedactionDriftError(
            f"adapter verification snapshot at {origin} has mirror entries for missing records"
        )
    receipt = _coerce_adapter_receipt(raw["span_receipt"], origin=origin)
    raw_counts = raw["counts"]
    if not isinstance(raw_counts, Mapping):
        raise RedactionDriftError(
            f"adapter verification snapshot counts at {origin} have an invalid shape"
        )
    try:
        counts = dict(raw_counts)
    except Exception:
        raise RedactionDriftError(
            f"adapter verification snapshot counts at {origin} could not be read"
        ) from None
    if set(counts) != {"records", "flagged"}:
        raise RedactionDriftError(
            f"adapter verification snapshot counts at {origin} have an invalid shape"
        )
    if any(type(value) is not int or value < 0 for value in counts.values()):
        raise RedactionDriftError(
            f"adapter verification snapshot counts at {origin} must be non-negative integers"
        )
    if counts != {"records": len(record_ids), "flagged": len(flagged)}:
        raise RedactionDriftError(
            f"adapter verification snapshot counts at {origin} do not match the record snapshot"
        )
    return (
        ready,
        ((origin,) if ready else ()),
        mirror,
        members,
        record_ids,
        flagged,
        receipt,
        counts,
    )


def _verify_adapter_snapshot(
    snapshot: tuple[
        bool,
        tuple[str, ...],
        frozenset[int] | None,
        frozenset[int] | None,
        frozenset[int],
        frozenset[int],
        LayerReceipt | None,
        dict[str, Any],
    ],
    *,
    origin: str,
) -> None:
    ready, sources, mirror, members, _record_ids, flagged, receipt, _counts = snapshot
    verify_layer_sync(
        flagged,
        span_layer_ready=ready,
        span_sources=sources,
        mirror_flagged_ids=mirror,
        origin=origin,
    )
    if receipt is None:
        raise RedactionDriftError(
            f"adapter {origin} has no independently stored span receipt; refusing normal output.",
            code="witness_unavailable",
        )
    verify_drift_witness(
        receipt,
        span_layer_ready=ready,
        span_member_ids=members,
        origin=origin,
    )


def load_guard_from_adapter(adapter: Any) -> Guard:
    """Materialize a :class:`Guard` from a store adapter.

    The adapter must return one coherent ``verification_state`` mapping.
    ``span_member_ids`` set to ``None`` means the store has no usable span
    layer or flag mirror, so loading refuses even when no records are
    currently flagged.
    """

    origin = _adapter_origin(adapter)
    snapshot = _adapter_snapshot(adapter)
    _verify_adapter_snapshot(snapshot, origin=origin)
    ready, sources, _mirror, members, _record_ids, _flagged, receipt, _counts = snapshot

    def _refresh() -> tuple[bool, tuple[str, ...], frozenset[int] | None, frozenset[int] | None]:
        current = _adapter_snapshot(adapter)
        _verify_adapter_snapshot(current, origin=origin)
        return current[0], current[1], current[2], current[3]

    loaded_members = members if members is not None else frozenset()

    def _assert_current() -> tuple[frozenset[int], frozenset[int]]:
        current = _adapter_snapshot(adapter)
        _verify_adapter_snapshot(current, origin=origin)
        (
            current_ready,
            _sources,
            _mirror,
            current_members,
            record_ids,
            flags,
            _receipt,
            _counts,
        ) = current
        if current_ready != ready or (
            current_ready and current_members is not None and current_members != loaded_members
        ):
            raise RedactionDriftError(
                f"redaction drift: span membership at {_origin_label(origin)} changed since "
                "this guard was loaded; reload the guard before serving.",
                code="span_membership_changed",
            )
        return record_ids, flags

    try:
        mapping = getattr(adapter, "mapping", DEFAULT_MAPPING)
    except Exception:
        raise RedactionDriftError(
            f"adapter {origin} could not provide its schema mapping",
            code="adapter_snapshot_missing",
        ) from None

    return Guard(
        span_member_ids=loaded_members,
        span_layer_ready=ready,
        span_sources=sources,
        origin=origin,
        mapping=mapping,
        layer_receipt=receipt,
        _refresh=_refresh,
        _assert_current=_assert_current,
        _adapter_identity=adapter,
    )


def assert_adapter_current(adapter: Any) -> None:
    """Fail closed unless the adapter's two layers provably agree right now.

    Point-in-time check with no loaded guard involved, so only the flag/mirror
    layers are compared; membership drift is a guard-relative concept handled
    by :func:`verify_guard_current`.
    """

    origin = _adapter_origin(adapter)
    _verify_adapter_snapshot(_adapter_snapshot(adapter), origin=origin)


def adapter_status(adapter: Any) -> dict[str, Any]:
    """Counts-only readiness report for an adapter-backed store pair."""

    origin = _adapter_origin(adapter)
    snapshot: (
        tuple[
            bool,
            tuple[str, ...],
            frozenset[int] | None,
            frozenset[int] | None,
            frozenset[int],
            frozenset[int],
            LayerReceipt | None,
            dict[str, Any],
        ]
        | None
    ) = None
    refusal: RedactionDriftError | None = None
    try:
        snapshot = _adapter_snapshot(adapter)
    except RedactionDriftError as exc:
        refusal = exc
    if snapshot is None:
        ready = False
        members = None
        receipt = None
        counts = None
    else:
        ready, _sources, _mirror, members, _record_ids, _flagged, receipt, counts = snapshot
    report: dict[str, Any] = {
        "adapter": origin,
        "span_layer_ready": ready,
        "unique_span_member_ids": len(members) if members is not None else 0,
        "counts": counts,
        "layer_receipt": {"member_count": receipt.member_count} if receipt is not None else None,
        "hardened_witness": receipt is not None,
    }
    if snapshot is not None:
        try:
            _verify_adapter_snapshot(snapshot, origin=origin)
        except RedactionDriftError as exc:
            refusal = exc
    if refusal is None:
        report["layers_in_sync"] = True
    else:
        report["layers_in_sync"] = False
        report["refusal"] = str(refusal)
        report.update({f"refusal_{key}": value for key, value in refusal_details(refusal).items()})
    return report
