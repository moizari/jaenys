"""DynamoDB adapter for the store-agnostic visibility engine.

No driver import happens at module load time: the caller constructs its own
``boto3`` ``Table`` resources (``boto3.resource("dynamodb").Table(...)``) and
passes them in. This module never imports ``boto3`` itself -- not even for
``boto3.dynamodb.conditions`` helpers -- so filter expressions below are built
as raw ``FilterExpression`` strings with ``ExpressionAttributeNames`` /
``ExpressionAttributeValues``, exactly as the low-level API accepts.

Storage shape
-------------

Two required ``boto3`` ``Table`` resources and one receipt table:

* ``records_table`` -- one item per record, with the record id under
  ``mapping.record_id_column`` and the live per-record flag (0/1) under
  ``mapping.flag_column``.
* ``span_table`` -- a single-table span layer. Every item carries a
  discriminator attribute ``"layer"`` with one of three values:

  * ``"span_member"`` -- items ``{"layer": "span_member", <record id attr>:
    int}`` (one per record id in a derived span);
  * ``"mirror_flagged"`` -- items ``{"layer": "mirror_flagged", <record id
    attr>: int}`` (the flag-mirror layer, one per id flagged when spans were
    last derived);
  * ``"meta"`` -- one marker item with ``state="ready"``, an integer
    ``generation``, and ``mirror_ready=true``.

* ``receipt_table`` -- an independently retained item addressed by
  ``receipt_key``. It carries the same state and generation plus
  ``member_count`` and ``member_digest``.

Writers mark the receipt as building before changing record ids, flags, or
derived items. The primary item mutation and generation update must be atomic,
and matching ready generations are published only after all writes are durable.

  The record id attribute name is ``mapping.span_member_id_column`` for
  ``span_member`` items and ``mapping.mirror_id_column`` for
  ``mirror_flagged`` items (the two mapping fields may name the same
  attribute). Derived mapped fields cannot be named ``layer`` because that
  attribute is reserved for the discriminator.

Required item keys
------------------

The constructor requires ``meta_key`` and, when ``receipt_table`` is used,
``receipt_key``. Each mapping must contain the complete partition and sort
key expected by its table. The adapter checks the mapping against the table's
``key_schema`` before reading. There is no safe universal default because a
table with a sort key requires both values in every ``get_item`` call.

The scans remain key-schema-agnostic because they filter on the separate
``"layer"`` discriminator attribute.

Readiness marker
----------------

A DynamoDB ``scan`` with a filter returns an empty list whether the matching
items were never written or simply don't exist right now, so a bare scan
cannot distinguish "never derived" from "derived, currently empty". The
derivation pipeline is the sole writer of the ``"meta"`` item:

* the span layer is considered **derived** exactly when the ``"meta"`` item
  exists in ``span_table``;
* the mirror is considered **available** exactly when the ``"meta"`` item
  exists *and* carries a truthy ``"mirror_ready"`` attribute.

Filtering and pagination
-------------------------

All scans request strong consistency, use raw ``FilterExpression`` strings,
and page through ``LastEvaluatedKey`` until exhausted. A multi-page scan is
not a snapshot, so verification checks the span and receipt generations again
after all pages have been read.
Numeric attributes come back from boto3 as ``decimal.Decimal``; every id is
coerced through the core's fail-closed helpers before use -- an integral
Decimal (e.g. ``Decimal("3")``) converts cleanly, but a non-integral one
(``Decimal("3.5")``) raises :class:`~jaenys.core.RedactionDriftError`
rather than being silently truncated.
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
)

__all__ = ["DynamoDBAdapter"]

_LAYER_SPAN_MEMBER = "span_member"
_LAYER_MIRROR_FLAGGED = "mirror_flagged"


def _same_dynamodb_table(left: object, right: object) -> bool:
    """Recognize repeated handles from one boto3 client and table name."""

    if left is right:
        return True
    try:
        left_name = getattr(left, "table_name")
        right_name = getattr(right, "table_name")
        left_client = getattr(getattr(left, "meta"), "client")
        right_client = getattr(getattr(right, "meta"), "client")
    except Exception:
        return False
    return (
        isinstance(left_name, str)
        and bool(left_name)
        and left_name == right_name
        and left_client is not None
        and left_client is right_client
    )


class DynamoDBAdapter:
    """Adapter over two ``boto3`` DynamoDB ``Table`` resources.

    ``meta_key`` and ``receipt_key`` must contain each table's complete key.
    """

    def __init__(
        self,
        records_table: Any,
        span_table: Any,
        *,
        mapping: SchemaMapping = SchemaMapping(),
        name: str = "dynamodb",
        meta_key: dict[str, Any] | None = None,
        receipt_table: Any | None = None,
        receipt_key: dict[str, Any] | None = None,
    ) -> None:
        mapping, name = _validate_adapter_configuration(
            mapping,
            name,
            store="DynamoDB",
        )
        self._records_table = records_table
        self._span_table = span_table
        self.mapping = mapping
        self.name = name
        _validate_document_field_groups(mapping, store="DynamoDB")
        for field_name in (
            "span_member_id_column",
            "mirror_id_column",
            "mirror_reason_column",
            "mirror_flag_column",
        ):
            if getattr(mapping, field_name) == "layer":
                raise RedactionDriftError(
                    f"dynamodb {field_name} conflicts with the reserved layer discriminator."
                )
        if _same_dynamodb_table(records_table, span_table):
            raise RedactionDriftError("dynamodb records and span tables must be distinct.")
        if receipt_table is not None and (
            _same_dynamodb_table(receipt_table, records_table)
            or _same_dynamodb_table(receipt_table, span_table)
        ):
            raise RedactionDriftError(
                "dynamodb receipt table must be distinct from records and span tables."
            )
        if meta_key is None:
            raise RedactionDriftError(
                "dynamodb meta_key is required and must contain the complete table key."
            )
        self._meta_key = self._validate_complete_key(span_table, meta_key, location="span metadata")
        self._receipt_table = receipt_table
        if receipt_table is not None:
            if receipt_key is None:
                raise RedactionDriftError(
                    "dynamodb receipt_key is required when receipt_table is provided."
                )
            self._receipt_key = self._validate_complete_key(
                receipt_table, receipt_key, location="receipt metadata"
            )
        elif receipt_key is not None:
            raise RedactionDriftError("dynamodb receipt_key cannot be used without receipt_table.")
        else:
            self._receipt_key = None

    # -- internals ---------------------------------------------------------------

    def _validate_complete_key(
        self, table: Any, key: dict[str, Any], *, location: str
    ) -> dict[str, Any]:
        if not isinstance(key, dict) or not key:
            raise RedactionDriftError(f"{self.name} {location} key must be a non-empty mapping.")
        with _fail_closed(self.name):
            schema = table.key_schema
        if not isinstance(schema, list) or not schema:
            raise RedactionDriftError(
                f"{self.name} {location} key schema is unavailable; refusing normal output."
            )
        expected: set[str] = set()
        for entry in schema:
            doc = _require_document(entry, origin=self.name, collection=f"{location} key schema")
            attribute = doc.get("AttributeName")
            if not isinstance(attribute, str) or not attribute:
                raise RedactionDriftError(
                    f"{self.name} {location} key schema is invalid; refusing normal output."
                )
            expected.add(attribute)
        if set(key) != expected:
            raise RedactionDriftError(
                f"{self.name} {location} key does not match the table key schema; "
                "refusing normal output."
            )
        return dict(key)

    def _scan_all(self, table: Any, **kwargs: Any) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        kwargs = {**kwargs, "ConsistentRead": True}
        seen_keys: list[Any] = []
        with _fail_closed(self.name):
            response = table.scan(**kwargs)
            if (
                not isinstance(response, dict)
                or "Items" not in response
                or not isinstance(response["Items"], list)
            ):
                raise RedactionDriftError(
                    f"{self.name} scan returned an invalid response; refusing normal output."
                )
            items.extend(response["Items"])
            while "LastEvaluatedKey" in response:
                next_key = _require_document(
                    response["LastEvaluatedKey"],
                    origin=self.name,
                    collection="DynamoDB pagination key",
                )
                if not next_key:
                    break
                if any(next_key == prior_key for prior_key in seen_keys):
                    raise RedactionDriftError(
                        f"{self.name} scan pagination did not advance; refusing normal output."
                    )
                seen_keys.append(next_key)
                response = table.scan(ExclusiveStartKey=next_key, **kwargs)
                if (
                    not isinstance(response, dict)
                    or "Items" not in response
                    or not isinstance(response["Items"], list)
                ):
                    raise RedactionDriftError(
                        f"{self.name} scan returned an invalid response; refusing normal output."
                    )
                items.extend(response["Items"])
        return [
            _require_document(item, origin=self.name, collection="DynamoDB table") for item in items
        ]

    def _get_meta_item(self) -> dict[str, Any] | None:
        with _fail_closed(self.name):
            response = self._span_table.get_item(Key=self._meta_key, ConsistentRead=True)
        if not isinstance(response, dict):
            raise RedactionDriftError(
                f"{self.name} metadata read returned an invalid response; refusing normal output."
            )
        item = response.get("Item")
        return (
            _require_document(item, origin=self.name, collection="span metadata")
            if item is not None
            else None
        )

    def _get_receipt_item(self) -> dict[str, Any] | None:
        if self._receipt_table is None:
            return None
        with _fail_closed(self.name):
            response = self._receipt_table.get_item(Key=self._receipt_key, ConsistentRead=True)
        if not isinstance(response, dict):
            raise RedactionDriftError(
                f"{self.name} receipt read returned an invalid response; refusing normal output."
            )
        item = response.get("Item")
        return (
            _require_document(item, origin=self.name, collection="receipt metadata")
            if item is not None
            else None
        )

    def _required(self, item: dict[str, Any], key: str, *, layer: str) -> Any:
        if key not in item:
            raise RedactionDriftError(
                f"{self.name} store is missing required attribute {key!r} "
                f"in {layer}; refusing normal output."
            )
        return item[key]

    def _record_flags(self) -> list[tuple[int, int]]:
        items = self._scan_all(self._records_table)
        rows: list[tuple[int, int]] = []
        seen_ids: set[int] = set()
        for item in items:
            record_id = coerce_record_id(
                self._required(item, self.mapping.record_id_column, layer="records"),
                origin=self.name,
            )
            if record_id in seen_ids:
                raise RedactionDriftError(
                    f"{self.name} store has duplicate record ids; refusing normal output."
                )
            seen_ids.add(record_id)
            flag = coerce_flag(
                self._required(item, self.mapping.flag_column, layer="records"),
                origin=self.name,
            )
            rows.append((record_id, flag))
        return rows

    # -- StoreAdapter protocol -------------------------------------------------

    def span_member_ids(self) -> frozenset[int] | None:
        meta = self._get_meta_item()
        if meta is None:
            return None
        _ready_generation(meta, origin=self.name, location="span marker")
        items = self._scan_all(
            self._span_table,
            FilterExpression="#l = :v",
            ExpressionAttributeNames={"#l": "layer"},
            ExpressionAttributeValues={":v": _LAYER_SPAN_MEMBER},
        )
        id_attr = self.mapping.span_member_id_column
        return _canonical_id_collection(
            [self._required(item, id_attr, layer=_LAYER_SPAN_MEMBER) for item in items],
            origin=self.name,
            location=_LAYER_SPAN_MEMBER,
        )

    def flagged_ids(self) -> frozenset[int]:
        return frozenset(record_id for record_id, flag in self._record_flags() if flag == 1)

    def mirror_flagged_ids(self) -> frozenset[int] | None:
        meta = self._get_meta_item()
        if meta is None or meta.get("mirror_ready") is not True:
            return None
        _ready_generation(meta, origin=self.name, location="span marker")
        items = self._scan_all(
            self._span_table,
            FilterExpression="#l = :v",
            ExpressionAttributeNames={"#l": "layer"},
            ExpressionAttributeValues={":v": _LAYER_MIRROR_FLAGGED},
        )
        id_attr = self.mapping.mirror_id_column
        return _canonical_id_collection(
            [self._required(item, id_attr, layer=_LAYER_MIRROR_FLAGGED) for item in items],
            origin=self.name,
            location=_LAYER_MIRROR_FLAGGED,
        )

    def span_receipt(self) -> LayerReceipt | None:
        meta = self._get_receipt_item()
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
        """Read a strongly consistent generation and check it again."""

        span_meta_before = self._get_meta_item()
        receipt_meta_before = self._get_receipt_item()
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
            receipt_meta_after = self._get_receipt_item()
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
        generation = _ready_generation(span_meta_before, origin=self.name, location="span marker")
        if span_meta_before.get("mirror_ready") is not True:
            raise RedactionDriftError(
                f"{self.name} mirror layer is unavailable; refusing normal output."
            )
        if (
            _ready_generation(receipt_meta_before, origin=self.name, location="receipt marker")
            != generation
        ):
            raise RedactionDriftError(
                f"{self.name} layer generations do not match; refusing normal output."
            )
        members = self.span_member_ids()
        mirror = self.mirror_flagged_ids()
        span_meta_after = self._get_meta_item()
        receipt_meta_after = self._get_receipt_item()
        if (
            span_meta_after is None
            or receipt_meta_after is None
            or _ready_generation(span_meta_after, origin=self.name, location="span marker")
            != generation
            or span_meta_after.get("mirror_ready") is not True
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
