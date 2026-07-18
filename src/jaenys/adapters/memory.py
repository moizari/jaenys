"""In-memory reference adapter over plain Python data."""

from __future__ import annotations

from collections.abc import Mapping
from threading import RLock

from ..core import LayerReceipt, RedactionDriftError, coerce_flag, coerce_record_id
from .protocol import _canonical_id_collection

__all__ = ["InMemoryAdapter"]


class InMemoryAdapter:
    """Reference adapter over plain Python data.

    Used by the test suite and as the template for new adapters. It models
    the same two-layer world as every real store:

    * ``records``: ``{record_id: flag}`` -- the live primary layer.
    * a derived layer (span members + flag mirror) that only changes when
      :meth:`rebuild_derived_layer` runs, exactly like a real derivation
      pipeline. Editing a flag without rebuilding produces detectable
      drift, which the engine refuses to serve.
    """

    name = "in-memory"

    def __init__(
        self,
        records: Mapping[int, int] | None = None,
        *,
        span_members: frozenset[int] | set[int] | None = None,
        available: bool = True,
        hardened_receipt: bool = True,
    ) -> None:
        if not isinstance(available, bool):
            raise RedactionDriftError("available must be a boolean")
        if not isinstance(hardened_receipt, bool):
            raise RedactionDriftError("hardened_receipt must be a boolean")
        self._lock = RLock()
        self.records: dict[int, int] = {}
        if records is None:
            raw_records: dict[object, object] = {}
        elif isinstance(records, Mapping):
            try:
                raw_records = dict(records)
            except Exception:
                raise RedactionDriftError(
                    "in-memory records could not be read as a stable mapping"
                ) from None
        else:
            raise RedactionDriftError("in-memory records must be a mapping")
        for record_id, flag in raw_records.items():
            canonical_id = coerce_record_id(record_id, origin=self.name)
            if canonical_id in self.records:
                raise RedactionDriftError(
                    f"{self.name} records contain canonical duplicate record ids",
                    code="primary_ids_malformed",
                )
            self.records[canonical_id] = coerce_flag(flag, origin=self.name)
        self.available = available
        self.hardened_receipt = hardened_receipt
        self._span_members: frozenset[int] | None = (
            _canonical_id_collection(
                span_members,
                origin=self.name,
                location="span members",
            )
            if span_members is not None
            else None
        )
        self._mirror_flagged: frozenset[int] | None = None
        self._span_receipt: LayerReceipt | None = None
        self._derived_record_ids: frozenset[int] | None = None

    # -- fixture/builder helpers (not part of the protocol) -----------------

    def set_flag(self, record_id: int, flag: int) -> None:
        """Edit the live flag layer (does NOT touch the derived layer)."""

        canonical_id = coerce_record_id(record_id, origin=self.name)
        canonical_flag = coerce_flag(flag, origin=self.name)
        with self._lock:
            self.records[canonical_id] = canonical_flag

    def set_span_members(self, record_ids: set[int] | frozenset[int]) -> None:
        members = _canonical_id_collection(
            record_ids,
            origin=self.name,
            location="span members",
        )
        with self._lock:
            self._span_members = members

    def rebuild_derived_layer(
        self, *, span_members: set[int] | frozenset[int] | None = None
    ) -> None:
        """Re-derive spans and mirror the current flag layer (the "pipeline")."""

        requested_members = (
            _canonical_id_collection(
                span_members,
                origin=self.name,
                location="span members",
            )
            if span_members is not None
            else None
        )
        with self._lock:
            records = self._records_snapshot()
            record_ids = _canonical_id_collection(
                tuple(records),
                origin=self.name,
                location="records",
            )
            if requested_members is not None:
                self._span_members = requested_members
            elif self._derived_record_ids is not None and record_ids != self._derived_record_ids:
                raise RedactionDriftError(
                    "in-memory record ids changed since the last rebuild; pass the newly "
                    "derived span_members explicitly."
                )
            elif self._span_members is None:
                self._span_members = frozenset()
            self._mirror_flagged = frozenset(
                record_id
                for record_id, flag in records.items()
                if coerce_flag(flag, origin=self.name) == 1
            )
            self._span_receipt = (
                LayerReceipt.from_members(self._span_members or ())
                if self.hardened_receipt
                else None
            )
            self._derived_record_ids = record_ids

    def drop_span_layer(self) -> None:
        with self._lock:
            self._span_members = None
            self._mirror_flagged = None

    # -- StoreAdapter protocol ----------------------------------------------

    def _check_available(self) -> None:
        if not self.available:
            raise RedactionDriftError(f"{self.name} store is unreachable; refusing normal output.")

    def _records_snapshot(self) -> dict[int, int]:
        try:
            return dict(self.records)
        except Exception:
            raise RedactionDriftError(
                "in-memory records could not be read as a stable mapping; refusing normal output."
            ) from None

    def span_member_ids(self) -> frozenset[int] | None:
        with self._lock:
            self._check_available()
            return self._span_members

    def flagged_ids(self) -> frozenset[int]:
        with self._lock:
            self._check_available()
            records = self._records_snapshot()
            return frozenset(
                coerce_record_id(record_id, origin=self.name)
                for record_id, flag in records.items()
                if coerce_flag(flag, origin=self.name) == 1
            )

    def mirror_flagged_ids(self) -> frozenset[int] | None:
        with self._lock:
            self._check_available()
            return self._mirror_flagged

    def span_receipt(self) -> LayerReceipt | None:
        """Return the independently retained receipt of the last rebuild."""

        with self._lock:
            self._check_available()
            return self._span_receipt

    def counts(self) -> dict[str, int]:
        with self._lock:
            self._check_available()
            records = self._records_snapshot()
            return {
                "records": len(records),
                "flagged": sum(
                    1 for flag in records.values() if coerce_flag(flag, origin=self.name) == 1
                ),
            }

    def verification_state(self) -> dict[str, object]:
        """Return one in-memory verification snapshot."""

        with self._lock:
            self._check_available()
            records = self._records_snapshot()
            record_ids = _canonical_id_collection(
                tuple(records),
                origin=self.name,
                location="records",
            )
            if self._derived_record_ids is not None and record_ids != self._derived_record_ids:
                raise RedactionDriftError(
                    "in-memory record ids changed since the derived layer was rebuilt; "
                    "refusing normal output."
                )
            rows = [
                (
                    coerce_record_id(record_id, origin=self.name),
                    coerce_flag(flag, origin=self.name),
                )
                for record_id, flag in records.items()
            ]
            flagged = frozenset(record_id for record_id, flag in rows if flag == 1)
            return {
                "record_ids": record_ids,
                "span_member_ids": self._span_members,
                "mirror_flagged_ids": self._mirror_flagged,
                "flagged_ids": flagged,
                "span_receipt": self._span_receipt,
                "counts": {
                    "records": len(rows),
                    "flagged": len(flagged),
                },
            }
