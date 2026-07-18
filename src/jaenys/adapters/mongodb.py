"""MongoDB adapter for the store-agnostic visibility engine.

No driver import happens at module load time: the caller constructs its own
``pymongo`` client/database objects and passes them in.

Storage shape
-------------

Two ``pymongo.database.Database`` handles are accepted -- ``primary_db`` and
``span_db`` -- which may be the same database object when one deployment hosts
both layers.

* **Records** (primary store): collection named ``mapping.record_table``.
  Each document carries the record id under ``mapping.record_id_column`` and
  the live per-record flag (0/1) under ``mapping.flag_column``.
* **Span members** (span store): collection named
  ``mapping.span_member_table``. Each document is
  ``{<span_member_id_column>: int, ...}`` -- one document per record id that
  belongs to a derived span (duplicates across multiple spans are fine; ids
  are deduplicated when read).
* **Mirror** (span store): collection named ``mapping.mirror_table``. Each
  document is ``{<mirror_id_column>: int, <mirror_reason_column>: str,
  <mirror_flag_column>: 0/1}``, mirroring the live flag layer as it was when
  spans were last derived.

Published generation
--------------------

The span and mirror collections each contain ``{"_id": "_span_meta",
"state": "ready", "generation": int}``. The primary database contains an
independent receipt document with the same id in ``mapping.meta_table``. It
has the same state and generation plus ``member_count`` and ``member_digest``.
Writers mark the receipt as building before changing record ids, flags, or
derived data, then publish all three ready markers with one new generation.
The primary record mutation and generation update must be atomic. Verification
reads the markers before and after the data and refuses if they differ.

MongoDB reads must be routed to a current primary. The constructor requires
``current_reads=True`` as an explicit assertion from the caller. Secondary
reads cannot prove freshness because a stable, lagging generation can pass
both marker checks.

``find_visible`` verifies a guard, runs the caller's query immediately, then
verifies and filters the returned documents before releasing them. Span ids
are not copied into the MongoDB query, so the command size does not grow with
the derived layer. It does not expose a reusable query because membership
could change between query construction and execution.
"""

from __future__ import annotations

from typing import Any

from ..core import (
    Guard,
    LayerReceipt,
    SchemaMapping,
    RedactionDriftError,
    coerce_flag,
    coerce_record_id,
)
from .protocol import (
    _canonical_id_collection,
    _fail_closed,
    _objects_prove_equal,
    _ready_generation,
    _receipt_from_meta,
    _require_document,
    _validate_adapter_configuration,
    _validate_document_field_groups,
    _validate_mapped_names,
)

__all__ = ["MongoDBAdapter"]

_META_DOC_ID = "_span_meta"


class MongoDBAdapter:
    """Adapter over two ``pymongo`` ``Database`` handles (may be identical)."""

    def __init__(
        self,
        primary_db: Any,
        span_db: Any | None = None,
        *,
        mapping: SchemaMapping = SchemaMapping(),
        name: str = "mongodb",
        current_reads: bool = False,
    ) -> None:
        mapping, name = _validate_adapter_configuration(
            mapping,
            name,
            store="MongoDB",
        )
        self._primary_db = primary_db
        self._span_db = span_db if span_db is not None else primary_db
        self.mapping = mapping
        self.name = name
        if current_reads is not True:
            raise RedactionDriftError(
                "mongodb requires current primary reads; pass current_reads=True only "
                "after configuring both database handles for current reads."
            )
        _validate_mapped_names(mapping, store="MongoDB")
        _validate_document_field_groups(mapping, store="MongoDB")
        if mapping.meta_table == mapping.record_table:
            raise RedactionDriftError("mongodb record and receipt collections must be distinct.")
        if mapping.span_member_table == mapping.mirror_table:
            raise RedactionDriftError("mongodb span and mirror collections must be distinct.")
        if _objects_prove_equal(self._primary_db, self._span_db):
            names = [
                mapping.record_table,
                mapping.span_member_table,
                mapping.mirror_table,
            ]
            if mapping.meta_table is not None:
                names.append(mapping.meta_table)
            if len(set(names)) != len(names):
                raise RedactionDriftError(
                    "mongodb collections sharing one database must use distinct names."
                )

    # -- internals -----------------------------------------------------------

    def _records(self) -> Any:
        with _fail_closed(self.name):
            return self._primary_db[self.mapping.record_table]

    def _span_members(self) -> Any:
        with _fail_closed(self.name):
            return self._span_db[self.mapping.span_member_table]

    def _mirror(self) -> Any:
        with _fail_closed(self.name):
            return self._span_db[self.mapping.mirror_table]

    def _receipt_collection(self) -> Any | None:
        if self.mapping.meta_table is None:
            return None
        with _fail_closed(self.name):
            return self._primary_db[self.mapping.meta_table]

    def _collection_names(self, db: Any) -> set[str]:
        with _fail_closed(self.name):
            return set(db.list_collection_names())

    def _docs(self, collection: Any, query: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        with _fail_closed(self.name):
            raw_docs = list(collection.find(query or {}))
        return [
            _require_document(doc, origin=self.name, collection="MongoDB collection")
            for doc in raw_docs
        ]

    def _meta_doc(self, collection: Any) -> dict[str, Any] | None:
        docs = self._docs(collection, {"_id": _META_DOC_ID})
        if len(docs) > 1:
            raise RedactionDriftError(
                f"{self.name} store has duplicate readiness markers; refusing normal output."
            )
        return docs[0] if docs else None

    def _receipt_meta(self) -> dict[str, Any] | None:
        if self.mapping.meta_table is None:
            return None
        if self.mapping.meta_table not in self._collection_names(self._primary_db):
            return None
        collection = self._receipt_collection()
        return self._meta_doc(collection) if collection is not None else None

    def _required(self, doc: dict[str, Any], key: str, *, collection: str) -> Any:
        if key not in doc:
            raise RedactionDriftError(
                f"{self.name} store is missing required field {key!r} "
                f"in {collection}; refusing normal output."
            )
        return doc[key]

    def _distinct_required_ids(
        self, collection: Any, collection_name: str, key: str, query: dict[str, Any] | None = None
    ) -> frozenset[int]:
        values = [
            self._required(doc, key, collection=collection_name)
            for doc in self._docs(collection, query)
            if doc.get("_id") != _META_DOC_ID
        ]
        return _canonical_id_collection(
            values,
            origin=self.name,
            location=collection_name,
            allow_exact_duplicates=True,
        )

    def _record_flags(self) -> list[tuple[int, int]]:
        rows: list[tuple[int, int]] = []
        seen_ids: set[int] = set()
        for doc in self._docs(self._records()):
            raw_record_id = self._required(
                doc, self.mapping.record_id_column, collection=self.mapping.record_table
            )
            record_id = coerce_record_id(raw_record_id, origin=self.name)
            if record_id in seen_ids:
                raise RedactionDriftError(
                    f"{self.name} store has duplicate record ids; refusing normal output."
                )
            seen_ids.add(record_id)
            raw_flag = self._required(
                doc, self.mapping.flag_column, collection=self.mapping.record_table
            )
            flag = coerce_flag(raw_flag, origin=self.name)
            rows.append((record_id, flag))
        return rows

    # -- StoreAdapter protocol -------------------------------------------------

    def span_member_ids(self) -> frozenset[int] | None:
        names = self._collection_names(self._span_db)
        if self.mapping.span_member_table not in names:
            return None
        return self._distinct_required_ids(
            self._span_members(),
            self.mapping.span_member_table,
            self.mapping.span_member_id_column,
        )

    def flagged_ids(self) -> frozenset[int]:
        return frozenset(record_id for record_id, flag in self._record_flags() if flag == 1)

    def mirror_flagged_ids(self) -> frozenset[int] | None:
        names = self._collection_names(self._span_db)
        if self.mapping.mirror_table not in names:
            return None
        flagged: set[int] = set()
        for doc in self._docs(self._mirror()):
            if doc.get("_id") == _META_DOC_ID:
                continue
            record_id = coerce_record_id(
                self._required(
                    doc, self.mapping.mirror_id_column, collection=self.mapping.mirror_table
                ),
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
        return frozenset(flagged)

    def span_receipt(self) -> LayerReceipt | None:
        meta = self._receipt_meta()
        if meta is None:
            return None
        return _receipt_from_meta(meta, origin=self.name, location="receipt marker")

    def counts(self) -> dict[str, int]:
        rows = self._record_flags()
        return {
            "records": len(rows),
            "flagged": sum(1 for _record_id, flag in rows if flag == 1),
        }

    def verification_state(self) -> dict[str, object]:
        """Read one generation, refusing any mixed or unpublished state."""

        span_names = self._collection_names(self._span_db)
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
        if self.mapping.span_member_table not in span_names:
            rows = self._record_flags()
            flagged = frozenset(record_id for record_id, flag in rows if flag == 1)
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
                "counts": {"records": len(rows), "flagged": len(flagged)},
            }
        if self.mapping.mirror_table not in span_names:
            raise RedactionDriftError(
                f"{self.name} mirror layer is unavailable; refusing normal output."
            )
        span_meta_before = self._meta_doc(self._span_members())
        mirror_meta_before = self._meta_doc(self._mirror())
        if span_meta_before is None or mirror_meta_before is None:
            raise RedactionDriftError(
                f"{self.name} generation marker is unavailable; refusing normal output."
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
        rows = self._record_flags()
        flagged = frozenset(record_id for record_id, flag in rows if flag == 1)
        counts = {"records": len(rows), "flagged": len(flagged)}
        members = self._distinct_required_ids(
            self._span_members(),
            self.mapping.span_member_table,
            self.mapping.span_member_id_column,
        )
        mirror = self.mirror_flagged_ids()
        span_meta_after = self._meta_doc(self._span_members())
        mirror_meta_after = self._meta_doc(self._mirror())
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

    # -- Immediate Mongo read helper -------------------------------------------

    def find_visible(
        self,
        guard: Guard,
        *,
        query: dict[str, Any] | None = None,
        include_blur: bool = False,
    ) -> list[dict[str, Any]]:
        """Run one guarded records query and verify again before returning."""

        if not isinstance(guard, Guard):
            raise RedactionDriftError(
                f"{self.name} guarded reads require a Guard; refusing normal output."
            )
        if query is not None and not isinstance(query, dict):
            raise RedactionDriftError(
                f"{self.name} guarded read query must be a mapping; refusing normal output."
            )
        if not isinstance(include_blur, bool):
            raise RedactionDriftError(
                f"{self.name} include_blur must be boolean; refusing normal output."
            )
        if guard._adapter_identity is not self:
            raise RedactionDriftError(
                f"{self.name} guarded reads require a guard loaded from this adapter; "
                "refusing normal output."
            )
        snapshot = guard._verify_before_serve()
        docs = self._docs(self._records(), dict(query) if query is not None else {})
        result = guard._resolve_rows(
            docs,
            snapshot,
            id_key=self.mapping.record_id_column,
            flag_key=self.mapping.flag_column,
            include_blur=include_blur,
        )
        guard._verify_after_serve(snapshot)
        return result
