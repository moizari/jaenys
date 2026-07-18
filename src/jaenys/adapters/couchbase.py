"""Couchbase adapter for the store-agnostic visibility engine.

No driver import happens at module load time: the caller constructs its own
Couchbase ``Collection`` handles (``cluster.bucket(...).scope(...).
collection(...)``) and passes them in, along with a small caller-supplied
``scan`` callable (design rationale below).

Design choice: caller-supplied ``scan``, not N1QL strings
-----------------------------------------------------------

Couchbase has no single obvious "read every document in this collection"
call from the SDK surface alone: fetching all documents means either a N1QL
``SELECT`` (needs a query-capable cluster handle and index awareness) or the
newer collection-level KV-range/scan API. Baking a N1QL string into this
module would (a) push a specific Couchbase SDK version's query-execution
shape into a driver-import-free module, and (b) hard-code an index
assumption this library cannot verify.

Instead the constructor accepts a single ``scan`` callable, shared across
the record, derived, and receipt collections:

    scan(collection) -> Iterable[dict]

Given one of the collection handles below, ``scan`` must return (or
yield) every document body in that collection as a plain ``dict`` (already
JSON-decoded -- whatever the caller's N1QL/KV-range call produces). The
caller owns the query technology entirely; this module only calls
``scan(collection)`` and reads dict fields out of the results. This keeps
the adapter a thin, storage-shape-only layer, matching the other adapters.
The scan must provide current reads for every collection. The constructor
requires ``current_reads=True`` as the caller's explicit assertion. An
eventually consistent scan can return one stable old generation and cannot
prove freshness.

Storage shape
-------------

Three layer collection handles plus an independent receipt collection are
accepted. Derived collections may be ``None`` when not provisioned:

* ``records_collection`` -- documents ``{<record_id_column>: int,
  <flag_column>: 0/1, ...}``, one per record.
* ``span_members_collection`` -- documents ``{<span_member_id_column>:
  int, ...}``, one per record id belonging to a derived span.
* ``mirror_collection`` -- documents ``{<mirror_id_column>: int,
  <mirror_reason_column>: str, <mirror_flag_column>: 0/1, ...}``, mirroring
  the live flag layer as it was when spans were last derived.

Published generation
--------------------

The span and mirror collections each carry an ``"_span_meta"`` document with
``state="ready"`` and the same integer ``generation``. An independent
``receipt_collection`` contains only its own ``"_span_meta"`` document with
the same state and generation plus ``member_count`` and ``member_digest``.
Writers mark the receipt as building before changing record ids, flags, or
derived documents. The primary document mutation and generation update must
be atomic. All ready markers are published only after the records, members,
and mirror are durable. Verification scans the markers again after reading the
data and refuses if the generation moved.

The scan callable may include a document id as ``id`` or ``_id``. A body-only
scan remains supported because the marker body is identifiable by its state
and generation. Every non-marker span document must carry the mapped member
id field. Missing ids refuse rather than disappearing from the member set.
Mapped body fields cannot themselves be named ``id`` or ``_id`` because
those names are reserved for scan metadata. Derived id fields also cannot be
named ``state`` or ``generation`` because body-only scans use those fields to
identify readiness markers.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable

from ..core import LayerReceipt, SchemaMapping, RedactionDriftError, coerce_flag, coerce_record_id
from .protocol import (
    _canonical_id_collection,
    _fail_closed,
    _ready_generation,
    _receipt_from_meta,
    _require_document,
    _same_named_resource_with_owner,
    _validate_adapter_configuration,
    _validate_document_field_groups,
)

__all__ = ["CouchbaseAdapter"]

_META_DOC_ID = "_span_meta"

ScanCallable = Callable[[Any], Iterable[dict]]


def _same_couchbase_collection(left: object, right: object) -> bool:
    """Recognize repeated collection handles when they expose one scope."""

    if left is right:
        return True
    return any(
        _same_named_resource_with_owner(
            left,
            right,
            name_attribute="name",
            owner_attribute=owner_attribute,
        )
        for owner_attribute in ("_scope", "scope")
    )


class CouchbaseAdapter:
    """Adapter over up to three Couchbase ``Collection`` handles."""

    def __init__(
        self,
        records_collection: Any,
        span_members_collection: Any | None,
        mirror_collection: Any | None,
        *,
        scan: ScanCallable,
        mapping: SchemaMapping = SchemaMapping(),
        name: str = "couchbase",
        receipt_collection: Any | None = None,
        current_reads: bool = False,
    ) -> None:
        mapping, name = _validate_adapter_configuration(
            mapping,
            name,
            store="Couchbase",
        )
        self._records_collection = records_collection
        self._span_members_collection = span_members_collection
        self._mirror_collection = mirror_collection
        self._receipt_collection = receipt_collection
        self._scan = scan
        self.mapping = mapping
        self.name = name
        if current_reads is not True:
            raise RedactionDriftError(
                "couchbase requires current collection scans; pass current_reads=True "
                "only when the scan callable provides current reads."
            )
        _validate_document_field_groups(mapping, store="Couchbase")
        for field_name in (
            "record_id_column",
            "flag_column",
            "span_member_id_column",
            "mirror_id_column",
            "mirror_reason_column",
            "mirror_flag_column",
        ):
            if getattr(mapping, field_name) in {"id", "_id"}:
                raise RedactionDriftError(
                    f"{name} {field_name} conflicts with Couchbase scan metadata; "
                    "choose a different mapped field."
                )
        for field_name in ("span_member_id_column", "mirror_id_column"):
            if getattr(mapping, field_name) in {"state", "generation"}:
                raise RedactionDriftError(
                    f"{name} {field_name} conflicts with Couchbase marker fields; "
                    "choose a different mapped field."
                )
        handles = [
            ("records", records_collection),
            ("span members", span_members_collection),
            ("mirror", mirror_collection),
            ("receipt", receipt_collection),
        ]
        present = [(label, handle) for label, handle in handles if handle is not None]
        for index, (left_label, left_handle) in enumerate(present):
            for right_label, right_handle in present[index + 1 :]:
                if _same_couchbase_collection(left_handle, right_handle):
                    raise RedactionDriftError(
                        f"couchbase {left_label} and {right_label} collections must be distinct."
                    )

    # -- internals ---------------------------------------------------------------

    def _run_scan(self, collection: Any) -> list[dict]:
        with _fail_closed(self.name):
            raw_docs = list(self._scan(collection))
        return [
            _require_document(doc, origin=self.name, collection="Couchbase collection")
            for doc in raw_docs
        ]

    def _span_layer_ready(self) -> bool:
        if self._span_members_collection is None:
            return False
        with _fail_closed(self.name):
            result = self._span_members_collection.exists(_META_DOC_ID)
            return bool(getattr(result, "exists", result))

    def _required(self, doc: dict[str, Any], key: str, *, collection: str) -> Any:
        if key not in doc:
            raise RedactionDriftError(
                f"{self.name} store is missing required field {key!r} "
                f"in {collection}; refusing normal output."
            )
        return doc[key]

    def _split_marker(
        self,
        docs: list[dict],
        *,
        id_field: str,
        collection: str,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        marker: dict[str, Any] | None = None
        bodies: list[dict[str, Any]] = []
        for doc in docs:
            doc_id = doc.get("id", doc.get("_id"))
            is_body_only_marker = (
                doc_id is None and id_field not in doc and "state" in doc and "generation" in doc
            )
            if doc_id == _META_DOC_ID or is_body_only_marker:
                if marker is not None:
                    raise RedactionDriftError(
                        f"{self.name} store has duplicate readiness markers; "
                        "refusing normal output."
                    )
                marker = doc
                continue
            self._required(doc, id_field, collection=collection)
            bodies.append(doc)
        if marker is None:
            raise RedactionDriftError(
                f"{self.name} {collection} marker is unavailable; refusing normal output."
            )
        return marker, bodies

    def _span_snapshot(self) -> tuple[dict[str, Any], frozenset[int]] | None:
        if not self._span_layer_ready():
            return None
        marker, docs = self._split_marker(
            self._run_scan(self._span_members_collection),
            id_field=self.mapping.span_member_id_column,
            collection=self.mapping.span_member_table,
        )
        _ready_generation(marker, origin=self.name, location="span marker")
        return marker, _canonical_id_collection(
            [doc[self.mapping.span_member_id_column] for doc in docs],
            origin=self.name,
            location=self.mapping.span_member_table,
        )

    def _mirror_snapshot(self) -> tuple[dict[str, Any], frozenset[int]] | None:
        if self._mirror_collection is None:
            return None
        marker, docs = self._split_marker(
            self._run_scan(self._mirror_collection),
            id_field=self.mapping.mirror_id_column,
            collection=self.mapping.mirror_table,
        )
        _ready_generation(marker, origin=self.name, location="mirror marker")
        flagged: set[int] = set()
        for doc in docs:
            record_id = coerce_record_id(
                doc[self.mapping.mirror_id_column],
                origin=self.name,
            )
            reason = self._required(
                doc, self.mapping.mirror_reason_column, collection=self.mapping.mirror_table
            )
            flag = coerce_flag(
                self._required(
                    doc, self.mapping.mirror_flag_column, collection=self.mapping.mirror_table
                ),
                origin=self.name,
            )
            if reason == self.mapping.reason_flagged:
                if flag != 1:
                    raise RedactionDriftError(
                        f"{self.name} flagged mirror row has a source flag other than 1; "
                        "refusing normal output."
                    )
                if record_id in flagged:
                    raise RedactionDriftError(
                        f"{self.name} flagged mirror contains duplicate record ids after "
                        "integer conversion; refusing normal output."
                    )
                flagged.add(record_id)
        return marker, frozenset(flagged)

    def _receipt_meta(self) -> dict[str, Any] | None:
        if self._receipt_collection is None:
            return None
        docs = self._run_scan(self._receipt_collection)
        if not docs:
            return None
        markers = [
            doc
            for doc in docs
            if doc.get("id", doc.get("_id")) == _META_DOC_ID
            or ("state" in doc and "generation" in doc and "member_count" in doc)
        ]
        if len(markers) != 1 or len(docs) != 1:
            raise RedactionDriftError(
                f"{self.name} receipt collection is invalid; refusing normal output."
            )
        return markers[0]

    def _record_flags(self) -> list[tuple[int, int]]:
        docs = self._run_scan(self._records_collection)
        rows: list[tuple[int, int]] = []
        seen_ids: set[int] = set()
        for doc in docs:
            record_id = coerce_record_id(
                self._required(
                    doc, self.mapping.record_id_column, collection=self.mapping.record_table
                ),
                origin=self.name,
            )
            if record_id in seen_ids:
                raise RedactionDriftError(
                    f"{self.name} store has duplicate record ids; refusing normal output."
                )
            seen_ids.add(record_id)
            flag = coerce_flag(
                self._required(doc, self.mapping.flag_column, collection=self.mapping.record_table),
                origin=self.name,
            )
            rows.append((record_id, flag))
        return rows

    # -- StoreAdapter protocol -------------------------------------------------

    def span_member_ids(self) -> frozenset[int] | None:
        snapshot = self._span_snapshot()
        return snapshot[1] if snapshot is not None else None

    def flagged_ids(self) -> frozenset[int]:
        return frozenset(record_id for record_id, flag in self._record_flags() if flag == 1)

    def mirror_flagged_ids(self) -> frozenset[int] | None:
        snapshot = self._mirror_snapshot()
        return snapshot[1] if snapshot is not None else None

    def span_receipt(self) -> LayerReceipt | None:
        meta = self._receipt_meta()
        if meta is None:
            return None
        return _receipt_from_meta(meta, origin=self.name, location="receipt marker")

    def counts(self) -> dict[str, int]:
        rows = self._record_flags()
        total = len(rows)
        flagged = sum(1 for _record_id, flag in rows if flag == 1)
        return {"records": total, "flagged": flagged}

    def verification_state(self) -> dict[str, object]:
        """Read and recheck one published generation."""

        span_before = self._span_snapshot()
        receipt_meta_before = self._receipt_meta()
        receipt = (
            _receipt_from_meta(receipt_meta_before, origin=self.name, location="receipt marker")
            if receipt_meta_before is not None
            else None
        )
        if receipt_meta_before is None:
            raise RedactionDriftError(
                f"{self.name} receipt marker is unavailable; refusing normal output."
            )
        receipt_generation = _ready_generation(
            receipt_meta_before, origin=self.name, location="receipt marker"
        )
        rows = self._record_flags()
        flagged = frozenset(record_id for record_id, flag in rows if flag == 1)
        counts = {"records": len(rows), "flagged": len(flagged)}
        if span_before is None:
            receipt_meta_after = self._receipt_meta()
            if (
                receipt_meta_after is None
                or _ready_generation(
                    receipt_meta_after, origin=self.name, location="receipt marker"
                )
                != receipt_generation
                or _receipt_from_meta(
                    receipt_meta_after, origin=self.name, location="receipt marker"
                )
                != receipt
            ):
                raise RedactionDriftError(
                    f"{self.name} receipt generation changed during verification; "
                    "refusing normal output."
                )
            return {
                "record_ids": frozenset(record_id for record_id, _flag in rows),
                "span_member_ids": None,
                "mirror_flagged_ids": None,
                "flagged_ids": flagged,
                "span_receipt": receipt,
                "counts": counts,
            }
        mirror_before = self._mirror_snapshot()
        if mirror_before is None:
            raise RedactionDriftError(
                f"{self.name} mirror layer is unavailable; refusing normal output."
            )
        generation = _ready_generation(span_before[0], origin=self.name, location="span marker")
        if (
            _ready_generation(mirror_before[0], origin=self.name, location="mirror marker")
            != generation
            or _ready_generation(receipt_meta_before, origin=self.name, location="receipt marker")
            != generation
        ):
            raise RedactionDriftError(
                f"{self.name} layer generations do not match; refusing normal output."
            )
        span_after = self._span_snapshot()
        mirror_after = self._mirror_snapshot()
        receipt_meta_after = self._receipt_meta()
        if (
            span_after is None
            or mirror_after is None
            or receipt_meta_after is None
            or _ready_generation(span_after[0], origin=self.name, location="span marker")
            != generation
            or _ready_generation(mirror_after[0], origin=self.name, location="mirror marker")
            != generation
            or _ready_generation(receipt_meta_after, origin=self.name, location="receipt marker")
            != generation
            or _receipt_from_meta(receipt_meta_after, origin=self.name, location="receipt marker")
            != receipt
        ):
            raise RedactionDriftError(
                f"{self.name} layer generation changed during verification; refusing normal output."
            )
        return {
            "record_ids": frozenset(record_id for record_id, _flag in rows),
            "span_member_ids": span_before[1],
            "mirror_flagged_ids": mirror_before[1],
            "flagged_ids": flagged,
            "span_receipt": receipt,
            "counts": counts,
        }
