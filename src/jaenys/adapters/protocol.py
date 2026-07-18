"""Store-adapter protocol for non-SQL databases.

Any store can back the span-visibility engine by providing one coherent
verification snapshot and four direct reads. Implement this protocol
(structurally -- no inheritance required) and the engine's loaders,
freshness verification, and status reporting all work:

* ``verification_state()`` -- one mapping containing ``record_ids``,
  ``span_member_ids``, ``mirror_flagged_ids``, ``flagged_ids``,
  ``span_receipt``, and ``counts`` from one proved generation. This snapshot
  is required for serving. ``record_ids`` lets the engine reject orphan span
  members and verify that the reported counts describe the same snapshot.

* ``span_member_ids()`` -- ids of every record inside a derived span, or
  ``None`` when the store has no usable span layer yet.
* ``flagged_ids()`` -- ids whose live per-record flag is set on the primary
  store, read fresh on every call.
* ``mirror_flagged_ids()`` -- the span store's mirrored claim of flagged ids
  (captured when spans were last derived), or ``None`` when the store cannot
  say (legacy span-only shapes).
* ``counts()`` -- exactly ``{"records": int, "flagged": int}`` for
  counts-only status reports.

Adapters MUST raise :class:`jaenys.core.RedactionDriftError` when their
store is unreachable or unreadable, and also when stored id or flag data is
corrupt or uninterpretable (non-integral numbers, junk strings, missing
values where a value is required) -- never return a guess: the engine fails
closed on refusal, but it cannot fail closed on silently wrong or silently
truncated data.

Adapters SHOULD expose a ``name`` attribute used in error messages and
status reports.

The ``span_receipt`` value in ``verification_state()`` is a
``jaenys.LayerReceipt`` or a ``(member_count, member_digest)`` pair. The
receipt must be persisted separately from the derived span data. An
intentionally empty derivation has a zero-member receipt. A missing receipt
refuses serving, including when no record is flagged.

Backends without snapshot reads use a ready generation marker before and
after the data reads. Writers must mark a generation as building before
changing record ids, flags, members, or the mirror, then publish matching
ready markers only after every write is durable. The primary mutation and
generation update must be atomic. A reader refuses if either marker changes
during its read.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from typing import Iterator, Protocol, runtime_checkable

from ..core import (
    LayerReceipt,
    SchemaMapping,
    RedactionDriftError,
    _coerce_int,
    coerce_record_id,
)

__all__ = ["StoreAdapter"]

# The nine SchemaMapping fields that name collections/fields in document
# stores.  Shared by every adapter that validates mapped names against
# store-specific unsafe characters.
MAPPED_NAME_FIELDS = (
    "record_table",
    "record_id_column",
    "flag_column",
    "span_member_table",
    "span_member_id_column",
    "mirror_table",
    "mirror_id_column",
    "mirror_reason_column",
    "mirror_flag_column",
)


def _validate_adapter_name(name: object, *, store: str) -> str:
    """Validate the label used in refusal messages and status output."""

    if (
        type(name) is not str
        or not name
        or name != name.strip()
        or any(ord(character) < 32 or ord(character) == 127 for character in name)
    ):
        raise RedactionDriftError(f"{store} adapter name must be a non-empty string.")
    return name


def _validate_adapter_configuration(
    mapping: object,
    name: object,
    *,
    store: str,
) -> tuple[SchemaMapping, str]:
    """Validate common constructor inputs before an adapter reads fields."""

    if not isinstance(mapping, SchemaMapping):
        raise RedactionDriftError(f"{store} mapping must be a SchemaMapping.")
    return mapping, _validate_adapter_name(name, store=store)


@contextmanager
def _fail_closed(name: str) -> Iterator[None]:
    """Wrap store I/O so any driver error becomes a fail-closed refusal.

    :class:`RedactionDriftError` (a refusal already) passes through unchanged;
    every other exception -- connection failures, driver-specific errors,
    unexpected response shapes -- is converted to the standard refusal so the
    engine never guesses about an unreadable store.
    """

    try:
        yield
    except RedactionDriftError:
        raise
    except Exception:
        raise RedactionDriftError(
            f"{name} store is unreachable or unreadable; refusing normal output."
        ) from None


def _objects_prove_equal(left: object, right: object) -> bool:
    """Return true only when two handles prove semantic identity safely."""

    if left is right:
        return True
    if type(left) is not type(right):
        return False
    try:
        equal = left == right
    except Exception:
        return False
    return equal is True


def _same_named_resource_with_owner(
    left: object,
    right: object,
    *,
    name_attribute: str,
    owner_attribute: str,
) -> bool:
    """Recognize two named handles that share the same owner object."""

    if left is right:
        return True
    try:
        left_name = getattr(left, name_attribute)
        right_name = getattr(right, name_attribute)
        left_owner = getattr(left, owner_attribute)
        right_owner = getattr(right, owner_attribute)
    except Exception:
        return False
    return (
        isinstance(left_name, str)
        and bool(left_name)
        and left_name == right_name
        and left_owner is not None
        and left_owner is right_owner
    )


def _reject_unsafe_document_name(name: str, *, kind: str, store: str) -> None:
    """Reject ``$``/``.`` in document-store names (query operators/field paths)."""

    if "$" in name or "." in name:
        raise RedactionDriftError(f"unsafe {kind} for {store}: {name!r} (contains '$' or '.')")


def _validate_mapped_names(mapping: SchemaMapping, *, store: str) -> None:
    """Run the ``$``/``.`` rejection over every mapped collection/field name.

    Defense in depth: :class:`~jaenys.core.SchemaMapping` already
    allowlists these names at construction; this second check keeps the
    adapters safe even for hand-built mapping-like objects.
    """

    for field_name in MAPPED_NAME_FIELDS:
        _reject_unsafe_document_name(getattr(mapping, field_name), kind=field_name, store=store)


def _validate_document_field_groups(mapping: SchemaMapping, *, store: str) -> None:
    """Reject field aliases that make one stored value serve two roles."""

    groups = (
        ("record", ("record_id_column", "flag_column")),
        (
            "mirror",
            ("mirror_id_column", "mirror_reason_column", "mirror_flag_column"),
        ),
    )
    for document, fields in groups:
        names = [getattr(mapping, field) for field in fields]
        if len(set(names)) != len(names):
            raise RedactionDriftError(
                f"{store} {document} fields must use distinct mapped names; "
                "refusing unsafe configuration."
            )


def _require_document(value: object, *, origin: str, collection: str) -> dict:
    """Return one document body or refuse a malformed driver response."""

    if not isinstance(value, dict):
        raise RedactionDriftError(
            f"{origin} store returned a non-document value from {collection}; "
            "refusing normal output."
        )
    try:
        return dict(value)
    except Exception:
        raise RedactionDriftError(
            f"{origin} store returned an unreadable document from {collection}; "
            "refusing normal output."
        ) from None


def _ready_generation(meta: object, *, origin: str, location: str) -> int:
    """Validate a ready marker and return its non-negative generation."""

    doc = _require_document(meta, origin=origin, collection=location)
    if doc.get("state") != "ready":
        raise RedactionDriftError(f"{origin} {location} is not ready; refusing normal output.")
    raw_generation = doc.get("generation")
    if isinstance(raw_generation, bool):
        raise RedactionDriftError(
            f"{origin} {location} generation is not an integer; refusing normal output."
        )
    generation = _coerce_int(raw_generation, what="generation", origin=origin)
    if generation < 0:
        raise RedactionDriftError(
            f"{origin} {location} generation is negative; refusing normal output."
        )
    return generation


def _receipt_from_meta(meta: object, *, origin: str, location: str) -> LayerReceipt:
    """Validate a primary-side receipt document."""

    doc = _require_document(meta, origin=origin, collection=location)
    _ready_generation(doc, origin=origin, location=location)
    try:
        raw_count = doc["member_count"]
        if isinstance(raw_count, bool):
            raise RedactionDriftError(
                f"{origin} {location} member count is not an integer; refusing normal output."
            )
        member_count = _coerce_int(raw_count, what="member count", origin=origin)
        return LayerReceipt(
            member_count=member_count,
            member_digest=doc["member_digest"],
        )
    except KeyError:
        raise RedactionDriftError(
            f"{origin} {location} is missing receipt fields; refusing normal output."
        ) from None


def _canonical_id_collection(
    values: object,
    *,
    origin: str,
    location: str,
    allow_exact_duplicates: bool = False,
) -> frozenset[int]:
    """Coerce stored ids without letting canonical duplicates disappear."""

    if isinstance(values, (str, bytes, bytearray, Mapping)):
        raise RedactionDriftError(
            f"{origin} {location} is not an id collection; refusing normal output."
        )
    try:
        raw_values = tuple(values)
    except Exception:
        raise RedactionDriftError(
            f"{origin} {location} is not an id collection; refusing normal output."
        ) from None
    seen: dict[int, object] = {}
    for raw_value in raw_values:
        record_id = coerce_record_id(raw_value, origin=origin)
        if record_id in seen:
            previous = seen[record_id]
            try:
                exact_repeat = type(previous) is type(raw_value) and bool(previous == raw_value)
            except Exception:
                raise RedactionDriftError(
                    f"{origin} {location} contains record ids that cannot be compared; "
                    "refusing normal output."
                ) from None
            if not allow_exact_duplicates or not exact_repeat:
                raise RedactionDriftError(
                    f"{origin} {location} contains duplicate record ids after integer "
                    "conversion; refusing normal output."
                )
        else:
            seen[record_id] = raw_value
    return frozenset(seen)


@runtime_checkable
class StoreAdapter(Protocol):
    """The coherent snapshot and direct reads required by the engine."""

    def verification_state(self) -> dict[str, object]: ...

    def span_member_ids(self) -> frozenset[int] | None: ...

    def flagged_ids(self) -> frozenset[int]: ...

    def mirror_flagged_ids(self) -> frozenset[int] | None: ...

    def counts(self) -> dict[str, int]: ...
