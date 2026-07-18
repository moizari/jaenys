"""Firestore adapter for the store-agnostic visibility engine.

No driver import happens at module load time: the caller constructs its own
``google.cloud.firestore.Client`` and passes it in.

Storage shape
-------------

One Firestore ``Client``, three top-level collections named directly by the
mapping (``mapping.record_table`` / ``mapping.span_member_table`` /
``mapping.mirror_table``):

* ``mapping.record_table`` -- one document per record, with the record id
  under ``mapping.record_id_column`` and the live per-record flag (0/1)
  under ``mapping.flag_column``.
* ``mapping.span_member_table`` -- one document per record id belonging to a
  derived span, field ``mapping.span_member_id_column``.
* ``mapping.mirror_table`` -- one document per id mirrored from the flag
  layer when spans were last derived: ``{<mirror_id_column>: int,
  <mirror_reason_column>: str, <mirror_flag_column>: 0/1}``.

Field/collection names must not contain ``"$"`` or ``"."`` -- rejected at
construction, matching the MongoDB adapter's validate-before-use rule (a dot
has special meaning in Firestore field paths).

Readiness marker
----------------

``.stream()`` over an empty collection and over a nonexistent collection are
indistinguishable -- both yield zero documents -- so readiness cannot be
inferred from a bare stream. The derivation pipeline is the sole writer of a
readiness marker document with id ``"_span_meta"`` inside the span-members
collection:

* span and mirror marker documents carry ``state="ready"`` and the same
  integer ``generation``;
* the primary ``mapping.meta_table`` collection has an independent marker
  with the same state and generation plus ``member_count`` and
  ``member_digest``.

Writers mark the primary receipt as building before changing record ids,
flags, or derived documents. The primary document mutation and generation
update must be atomic. Verification reads all three markers before and after
streaming the collections and refuses if the generation changes.

Derived-layer marker documents are skipped when collecting ids. A primary
record whose document id happens to be ``"_span_meta"`` is still read.

Read costs
----------

Firestore bills **per document read**, and every protocol call here streams
whole collections (``.stream()``) rather than issuing filtered queries --
building ``FieldFilter`` queries cleanly would require importing the driver,
which this module deliberately never does.  Each ``flagged_ids()`` /
``span_member_ids()`` / ``mirror_flagged_ids()`` / ``counts()`` call
therefore re-reads its full collection, and freshness verification calls
several of them.  Budget verification frequency accordingly on large
collections. Do not cache verification reads. A cache can hide a live flag
change and make stale layers appear current.
"""

from __future__ import annotations

from typing import Any

from ..core import LayerReceipt, SchemaMapping, RedactionDriftError, coerce_flag, coerce_record_id
from .protocol import (
    _canonical_id_collection,
    _fail_closed,
    _ready_generation,
    _receipt_from_meta,
    _require_document,
    _validate_adapter_configuration,
    _validate_document_field_groups,
    _validate_mapped_names,
)

__all__ = ["FirestoreAdapter"]

_META_DOC_ID = "_span_meta"


class FirestoreAdapter:
    """Adapter over a single ``google.cloud.firestore.Client``."""

    def __init__(
        self,
        client: Any,
        *,
        mapping: SchemaMapping = SchemaMapping(),
        name: str = "firestore",
    ) -> None:
        mapping, name = _validate_adapter_configuration(
            mapping,
            name,
            store="Firestore",
        )
        self._client = client
        self.mapping = mapping
        self.name = name
        _validate_mapped_names(mapping, store="Firestore")
        _validate_document_field_groups(mapping, store="Firestore")
        collections = [
            mapping.record_table,
            mapping.span_member_table,
            mapping.mirror_table,
        ]
        if mapping.meta_table is not None:
            collections.append(mapping.meta_table)
        if len(set(collections)) != len(collections):
            raise RedactionDriftError(
                "firestore record, span, mirror, and receipt collections must be distinct."
            )

    # -- internals ---------------------------------------------------------------

    def _collection(self, name: str) -> Any:
        with _fail_closed(self.name):
            return self._client.collection(name)

    def _stream_docs(self, collection: Any, *, skip_meta: bool = False) -> list[dict]:
        with _fail_closed(self.name):
            snapshots = list(collection.stream())
            docs: list[dict] = []
            for snapshot in snapshots:
                if skip_meta and getattr(snapshot, "id", None) == _META_DOC_ID:
                    continue
                data = snapshot.to_dict()
                if data is None:
                    raise RedactionDriftError(
                        f"{self.name} store returned an empty document snapshot; "
                        "refusing normal output."
                    )
                docs.append(
                    _require_document(data, origin=self.name, collection="Firestore collection")
                )
        return docs

    def _marker_data(self, collection: Any) -> dict[str, Any] | None:
        with _fail_closed(self.name):
            snapshot = collection.document(_META_DOC_ID).get()
            if not bool(snapshot.exists):
                return None
            data = snapshot.to_dict()
            if data is None:
                raise RedactionDriftError(
                    f"{self.name} marker has no document body; refusing normal output."
                )
            return _require_document(data, origin=self.name, collection="Firestore marker")

    def _receipt_meta(self) -> dict[str, Any] | None:
        if self.mapping.meta_table is None:
            return None
        return self._marker_data(self._collection(self.mapping.meta_table))

    def _required(self, doc: dict[str, Any], key: str, *, collection: str) -> Any:
        if key not in doc:
            raise RedactionDriftError(
                f"{self.name} store is missing required field {key!r} "
                f"in {collection}; refusing normal output."
            )
        return doc[key]

    def _record_flags(self) -> list[tuple[int, int]]:
        docs = self._stream_docs(self._collection(self.mapping.record_table))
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
        span_collection = self._collection(self.mapping.span_member_table)
        marker = self._marker_data(span_collection)
        if marker is None:
            return None
        _ready_generation(marker, origin=self.name, location="span marker")
        docs = self._stream_docs(span_collection, skip_meta=True)
        id_field = self.mapping.span_member_id_column
        return _canonical_id_collection(
            [
                self._required(doc, id_field, collection=self.mapping.span_member_table)
                for doc in docs
            ],
            origin=self.name,
            location=self.mapping.span_member_table,
        )

    def flagged_ids(self) -> frozenset[int]:
        return frozenset(record_id for record_id, flag in self._record_flags() if flag == 1)

    def mirror_flagged_ids(self) -> frozenset[int] | None:
        mirror_collection = self._collection(self.mapping.mirror_table)
        marker = self._marker_data(mirror_collection)
        if marker is None:
            return None
        _ready_generation(marker, origin=self.name, location="mirror marker")
        docs = self._stream_docs(mirror_collection, skip_meta=True)
        id_field = self.mapping.mirror_id_column
        reason_field = self.mapping.mirror_reason_column
        flag_field = self.mapping.mirror_flag_column
        flagged: set[int] = set()
        for doc in docs:
            record_id = coerce_record_id(
                self._required(doc, id_field, collection=self.mapping.mirror_table),
                origin=self.name,
            )
            reason = self._required(doc, reason_field, collection=self.mapping.mirror_table)
            flag = coerce_flag(
                self._required(doc, flag_field, collection=self.mapping.mirror_table),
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
        return frozenset(flagged)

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
        """Read one ready generation and check it again after streaming."""

        span_collection = self._collection(self.mapping.span_member_table)
        mirror_collection = self._collection(self.mapping.mirror_table)
        span_meta_before = self._marker_data(span_collection)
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
        if span_meta_before is None:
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
        mirror_meta_before = self._marker_data(mirror_collection)
        if mirror_meta_before is None:
            raise RedactionDriftError(
                f"{self.name} mirror layer is unavailable; refusing normal output."
            )
        generation = _ready_generation(span_meta_before, origin=self.name, location="span marker")
        if (
            _ready_generation(mirror_meta_before, origin=self.name, location="mirror marker")
            != generation
            or _ready_generation(receipt_meta_before, origin=self.name, location="receipt marker")
            != generation
        ):
            raise RedactionDriftError(
                f"{self.name} layer generations do not match; refusing normal output."
            )
        members = self.span_member_ids()
        mirror = self.mirror_flagged_ids()
        span_meta_after = self._marker_data(span_collection)
        mirror_meta_after = self._marker_data(mirror_collection)
        receipt_meta_after = self._receipt_meta()
        if (
            span_meta_after is None
            or mirror_meta_after is None
            or receipt_meta_after is None
            or _ready_generation(span_meta_after, origin=self.name, location="span marker")
            != generation
            or _ready_generation(mirror_meta_after, origin=self.name, location="mirror marker")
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
            "span_member_ids": members,
            "mirror_flagged_ids": mirror,
            "flagged_ids": flagged,
            "span_receipt": receipt,
            "counts": counts,
        }
