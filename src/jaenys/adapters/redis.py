"""Redis adapter for the store-agnostic visibility engine.

No driver import happens at module load time: the caller constructs its own
``redis`` client (e.g. ``redis.Redis(...)``) and passes it in.

Storage shape
-------------

One client, one key prefix (default ``"span_store"``). All keys are plain
Redis sets or strings, documented here:

* ``{prefix}:flagged`` -- a **set** of record ids whose live per-record flag
  is set. This is the live layer; the ingest path maintains it directly
  (``SADD``/``SREM``) as flags change.
* ``{prefix}:record_ids`` -- a **set** containing every live record id. The
  ingest path updates it with the record count so verification can reject
  missing registries, orphan span members, and flagged ids with no record.
* ``{prefix}:span_members`` -- a **set** of record ids belonging to derived
  spans.
* ``{prefix}:mirror_flagged`` -- a **set** of record ids the span store
  believes were flagged when spans were last derived (the freshness
  witness).
* ``{prefix}:span_layer_ready`` -- ``"ready:<generation>"`` after publish.
* ``{prefix}:mirror_ready`` -- the same value for the mirror generation.
* ``{prefix}:record_count`` -- a string-encoded integer, the total record
  count, maintained by the ingest path for cheap ``counts()`` reporting.
  ``counts()`` fails closed when this key is missing, non-integral, negative,
  or lower than the number of flagged ids.

Four receipt keys use the receipt prefix: ``receipt_state``,
``receipt_generation``, ``receipt_member_count``, and
``receipt_member_digest``. The caller designates their independently retained
store with ``receipt_client``. The adapter reads each key separately, with the
state and generation read on both sides. This works when the keys occupy
different Redis Cluster slots and refuses a receipt that changes during the
read.
Writers set the receipt state to building before changing record ids, flags,
or derived sets, then publish matching ready generations after every write is
durable. The primary set mutation and generation update must be atomic.
Verification uses ``SMEMBERS`` rather than ``SSCAN`` because one set command
is atomic and a cursor scan is not a complete view during mutation.

Redis clients may be configured with or without ``decode_responses``, so
every value read back is decoded defensively (``bytes`` or ``str`` both
handled).

Both clients must read from current primaries. The constructor requires
``current_reads=True`` as the caller's explicit assertion. A stable replica
lag can otherwise make old data and old generation markers agree.
"""

from __future__ import annotations

from typing import Any

from ..core import LayerReceipt, RedactionDriftError, _coerce_int, coerce_record_id
from .protocol import _fail_closed, _receipt_from_meta, _validate_adapter_name

__all__ = ["RedisAdapter"]


def _decode(value: Any) -> str:
    try:
        if isinstance(value, bytes):
            return value.decode("utf-8")
        if type(value) is str:
            return value
    except Exception:
        raise RedactionDriftError(
            "redis store returned a value that cannot be decoded; refusing normal output."
        ) from None
    raise RedactionDriftError(
        "redis store returned a value that cannot be decoded; refusing normal output."
    )


class RedisAdapter:
    """Adapter over a single ``redis``-py-compatible client."""

    def __init__(
        self,
        client: Any,
        *,
        prefix: str = "span_store",
        name: str = "redis",
        receipt_client: Any | None = None,
        receipt_prefix: str | None = None,
        current_reads: bool = False,
    ) -> None:
        name = _validate_adapter_name(name, store="Redis")
        if current_reads is not True:
            raise RedactionDriftError(
                "redis requires current primary reads; pass current_reads=True only "
                "after configuring both clients for current reads."
            )
        if not isinstance(prefix, str) or not prefix:
            raise RedactionDriftError("redis prefix must be a non-empty string.")
        if receipt_prefix is not None and (
            not isinstance(receipt_prefix, str) or not receipt_prefix
        ):
            raise RedactionDriftError("redis receipt_prefix must be a non-empty string.")
        self._client = client
        self._receipt_client = receipt_client
        self.prefix = prefix
        self.receipt_prefix = receipt_prefix if receipt_prefix is not None else prefix
        self.name = name

    # -- key helpers -----------------------------------------------------------

    def _key(self, suffix: str) -> str:
        return f"{self.prefix}:{suffix}"

    def _flagged_key(self) -> str:
        return self._key("flagged")

    def _record_ids_key(self) -> str:
        return self._key("record_ids")

    def _span_members_key(self) -> str:
        return self._key("span_members")

    def _mirror_flagged_key(self) -> str:
        return self._key("mirror_flagged")

    def _span_layer_ready_key(self) -> str:
        return self._key("span_layer_ready")

    def _mirror_ready_key(self) -> str:
        return self._key("mirror_ready")

    def _record_count_key(self) -> str:
        return self._key("record_count")

    def _receipt_key(self, suffix: str) -> str:
        return f"{self.receipt_prefix}:receipt_{suffix}"

    # -- internals -------------------------------------------------------------

    def _set_ids(self, key: str) -> frozenset[int]:
        """Read one id set with one atomic Redis command."""

        with _fail_closed(self.name):
            raw = self._client.smembers(key)
        if not isinstance(raw, (set, frozenset)):
            raise RedactionDriftError(
                f"{self.name} SMEMBERS returned an invalid response; refusing normal output."
            )
        canonical = tuple(coerce_record_id(_decode(item), origin=self.name) for item in raw)
        if len(set(canonical)) != len(canonical):
            raise RedactionDriftError(
                f"{self.name} set {key!r} contains duplicate record ids after integer "
                "conversion; refusing normal output."
            )
        return frozenset(canonical)

    def _get(self, client: Any, key: str) -> Any:
        with _fail_closed(self.name):
            return client.get(key)

    def _get_string(self, client: Any, key: str) -> str | None:
        raw = self._get(client, key)
        return None if raw is None else _decode(raw)

    def _marker_generation(self, key: str) -> int | None:
        raw = self._get_string(self._client, key)
        if raw is None:
            return None
        if not raw.startswith("ready:"):
            raise RedactionDriftError(
                f"{self.name} marker {key!r} is not ready; refusing normal output."
            )
        generation_text = raw.removeprefix("ready:")
        generation = _coerce_int(generation_text, what="generation", origin=self.name)
        if generation < 0:
            raise RedactionDriftError(
                f"{self.name} marker generation is negative; refusing normal output."
            )
        return generation

    def _receipt_meta(self) -> dict[str, Any] | None:
        if self._receipt_client is None:
            return None
        state_key = self._receipt_key("state")
        generation_key = self._receipt_key("generation")
        state_before = self._get_string(self._receipt_client, state_key)
        generation_before = self._get_string(self._receipt_client, generation_key)
        member_count_key = self._receipt_key("member_count")
        member_digest_key = self._receipt_key("member_digest")
        member_count_before = self._get_string(self._receipt_client, member_count_key)
        member_digest_before = self._get_string(self._receipt_client, member_digest_key)
        member_digest_after = self._get_string(self._receipt_client, member_digest_key)
        member_count_after = self._get_string(self._receipt_client, member_count_key)
        generation_after = self._get_string(self._receipt_client, generation_key)
        state_after = self._get_string(self._receipt_client, state_key)
        if (
            state_before != state_after
            or generation_before != generation_after
            or member_count_before != member_count_after
            or member_digest_before != member_digest_after
        ):
            raise RedactionDriftError(
                f"{self.name} receipt marker changed while it was read; refusing normal output."
            )
        values = {
            "state": state_before,
            "generation": generation_before,
            "member_count": member_count_before,
            "member_digest": member_digest_before,
        }
        if all(value is None for value in values.values()):
            return None
        if values["member_count"] is not None:
            values["member_count"] = _coerce_int(
                values["member_count"], what="member count", origin=self.name
            )
        return values

    def _counts_from(
        self,
        raw_count: Any,
        flagged: frozenset[int],
        record_ids: frozenset[int],
    ) -> dict[str, int]:
        if raw_count is None:
            raise RedactionDriftError(
                f"{self._record_count_key()} is missing; the ingest path must maintain "
                "the record-count key."
            )
        records = _coerce_int(_decode(raw_count), what="record count", origin=self.name)
        if records < 0:
            raise RedactionDriftError(f"record count is negative at {self.name}: {records}")
        if records < len(flagged):
            raise RedactionDriftError(
                f"{self._record_count_key()} reports {records} records while "
                f"{len(flagged)} ids are flagged; the ingest path must maintain the "
                "record-count key."
            )
        if records != len(record_ids):
            raise RedactionDriftError(
                f"{self._record_count_key()} does not match the live record-id registry; "
                "the ingest path must maintain both values."
            )
        if not flagged <= record_ids:
            raise RedactionDriftError(
                f"{self.name} flagged ids include a missing record; refusing normal output."
            )
        return {"records": records, "flagged": len(flagged)}

    # -- StoreAdapter protocol ---------------------------------------------------

    def span_member_ids(self) -> frozenset[int] | None:
        if self._marker_generation(self._span_layer_ready_key()) is None:
            return None
        return self._set_ids(self._span_members_key())

    def flagged_ids(self) -> frozenset[int]:
        return self._set_ids(self._flagged_key())

    def mirror_flagged_ids(self) -> frozenset[int] | None:
        if self._marker_generation(self._mirror_ready_key()) is None:
            return None
        return self._set_ids(self._mirror_flagged_key())

    def span_receipt(self) -> LayerReceipt | None:
        meta = self._receipt_meta()
        if meta is None:
            return None
        return _receipt_from_meta(meta, origin=self.name, location="receipt marker")

    def counts(self) -> dict[str, int]:
        flagged = self._set_ids(self._flagged_key())
        record_ids = self._set_ids(self._record_ids_key())
        raw_count = self._get(self._client, self._record_count_key())
        return self._counts_from(raw_count, flagged, record_ids)

    def verification_state(self) -> dict[str, object]:
        """Read one stable generation with atomic set reads."""

        span_generation = self._marker_generation(self._span_layer_ready_key())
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
        receipt_generation = _coerce_int(
            receipt_meta_before.get("generation"), what="generation", origin=self.name
        )
        flagged = self._set_ids(self._flagged_key())
        record_ids = self._set_ids(self._record_ids_key())
        raw_count = self._get(self._client, self._record_count_key())
        counts = self._counts_from(raw_count, flagged, record_ids)
        if span_generation is None:
            receipt_meta_after = self._receipt_meta()
            if (
                receipt_meta_after is None
                or _coerce_int(
                    receipt_meta_after.get("generation"),
                    what="generation",
                    origin=self.name,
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
                "record_ids": record_ids,
                "span_member_ids": None,
                "mirror_flagged_ids": None,
                "flagged_ids": flagged,
                "span_receipt": receipt,
                "counts": counts,
            }
        mirror_generation = self._marker_generation(self._mirror_ready_key())
        if (
            mirror_generation is None
            or mirror_generation != span_generation
            or receipt_generation != span_generation
        ):
            raise RedactionDriftError(
                f"{self.name} layer generations do not match; refusing normal output."
            )
        members = self._set_ids(self._span_members_key())
        mirror = self._set_ids(self._mirror_flagged_key())
        span_after = self._marker_generation(self._span_layer_ready_key())
        mirror_after = self._marker_generation(self._mirror_ready_key())
        receipt_meta_after = self._receipt_meta()
        if (
            span_after != span_generation
            or mirror_after != span_generation
            or receipt_meta_after is None
            or _receipt_from_meta(receipt_meta_after, origin=self.name, location="receipt marker")
            != receipt
            or _coerce_int(
                receipt_meta_after.get("generation"),
                what="generation",
                origin=self.name,
            )
            != span_generation
        ):
            raise RedactionDriftError(
                f"{self.name} layer generation changed during verification; refusing normal output."
            )
        return {
            "record_ids": record_ids,
            "span_member_ids": members,
            "mirror_flagged_ids": mirror,
            "flagged_ids": flagged,
            "span_receipt": receipt,
            "counts": counts,
        }
