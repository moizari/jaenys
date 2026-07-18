"""Focused regression tests for adapter read and configuration fences."""

from __future__ import annotations

import traceback
from types import SimpleNamespace
from typing import Any

import pytest

from jaenys import LayerReceipt, RedactionDriftError, SchemaMapping, load_guard_from_adapter
from jaenys.adapters import (
    CouchbaseAdapter,
    DynamoDBAdapter,
    FirestoreAdapter,
    MongoDBAdapter,
    RedisAdapter,
)


class MongoCollection:
    def __init__(self, database: "MongoDatabase", name: str) -> None:
        self.database = database
        self.name = name

    @staticmethod
    def _matches(doc: dict[str, Any], query: dict[str, Any]) -> bool:
        if "$and" in query:
            return all(MongoCollection._matches(doc, clause) for clause in query["$and"])
        for key, expected in query.items():
            actual = doc.get(key)
            if isinstance(expected, dict) and "$in" in expected:
                if not any(actual == value for value in expected["$in"]):
                    return False
            elif isinstance(expected, dict) and "$nin" in expected:
                if any(actual == value for value in expected["$nin"]):
                    return False
            elif actual != expected:
                return False
        return True

    def find(self, query: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        query = query or {}
        rows = [
            doc for doc in self.database.collections.get(self.name, []) if self._matches(doc, query)
        ]
        if self.name == "records" and query and self.database.after_guarded_find:
            callback = self.database.after_guarded_find
            self.database.after_guarded_find = None
            callback()
        return rows


class MongoDatabase:
    def __init__(self) -> None:
        self.collections: dict[str, list[dict[str, Any]]] = {}
        self.after_guarded_find: Any = None

    def __getitem__(self, name: str) -> MongoCollection:
        return MongoCollection(self, name)

    def list_collection_names(self) -> list[str]:
        return list(self.collections)


def publish_mongo(db: MongoDatabase, *, generation: int, members: set[int]) -> None:
    receipt = LayerReceipt.from_members(members)
    db.collections["span_members"] = [
        {"_id": "_span_meta", "state": "ready", "generation": generation},
        *[{"record_id": record_id} for record_id in sorted(members)],
    ]
    db.collections["sensitive_records"] = [
        {"_id": "_span_meta", "state": "ready", "generation": generation}
    ]
    db.collections["span_store_meta"] = [
        {
            "_id": "_span_meta",
            "state": "ready",
            "generation": generation,
            "member_count": receipt.member_count,
            "member_digest": receipt.member_digest,
        }
    ]


def test_mongo_find_visible_rechecks_after_query() -> None:
    db = MongoDatabase()
    db.collections["records"] = [{"record_id": 1, "sensitive": 0, "body": "visible"}]
    publish_mongo(db, generation=1, members=set())
    adapter = MongoDBAdapter(db, current_reads=True)
    guard = load_guard_from_adapter(adapter)
    db.after_guarded_find = lambda: publish_mongo(db, generation=2, members={1})

    with pytest.raises(RedactionDriftError, match="membership"):
        adapter.find_visible(guard, query={"record_id": 1})


@pytest.mark.parametrize(
    "factory",
    [
        lambda: MongoDBAdapter(object()),
        lambda: RedisAdapter(object()),
        lambda: CouchbaseAdapter(object(), object(), object(), scan=lambda _collection: []),
    ],
)
def test_eventually_consistent_adapters_require_current_read_assertion(factory: Any) -> None:
    with pytest.raises(RedactionDriftError, match="current"):
        factory()


def test_redis_rejects_scalar_smembers_response() -> None:
    class BrokenRedis:
        def smembers(self, _key: str) -> bytes:
            return b"12"

    adapter = RedisAdapter(BrokenRedis(), current_reads=True)
    with pytest.raises(RedactionDriftError, match="invalid response"):
        adapter.flagged_ids()


def test_document_adapters_reject_aliased_record_fields() -> None:
    with pytest.raises(RedactionDriftError, match="must differ"):
        SchemaMapping(record_id_column="value", flag_column="value")


def test_adapters_reject_shared_layer_storage() -> None:
    shared = object()
    mapping = SchemaMapping(span_member_table="records")
    with pytest.raises(RedactionDriftError, match="distinct names"):
        MongoDBAdapter(shared, mapping=mapping, current_reads=True)
    with pytest.raises(RedactionDriftError, match="distinct"):
        FirestoreAdapter(object(), mapping=mapping)
    with pytest.raises(RedactionDriftError, match="distinct"):
        CouchbaseAdapter(
            shared,
            shared,
            object(),
            scan=lambda _collection: [],
            current_reads=True,
        )
    with pytest.raises(RedactionDriftError, match="distinct"):
        DynamoDBAdapter(shared, shared, meta_key={"key": "meta"})


def test_mongodb_rejects_equal_database_handles_with_colliding_collections() -> None:
    class EqualMongoDatabase(MongoDatabase):
        def __init__(self, identity: object) -> None:
            super().__init__()
            self.identity = identity

        def __eq__(self, other: object) -> bool:
            return isinstance(other, EqualMongoDatabase) and self.identity is other.identity

    identity = object()
    primary = EqualMongoDatabase(identity)
    span = EqualMongoDatabase(identity)
    mapping = SchemaMapping(record_table="shared", mirror_table="shared")

    with pytest.raises(RedactionDriftError, match="distinct names"):
        MongoDBAdapter(primary, span, mapping=mapping, current_reads=True)

    MongoDBAdapter(primary, span, current_reads=True)


def test_couchbase_rejects_named_handles_from_the_same_scope() -> None:
    class NamedCollection:
        def __init__(self, scope: object, name: str) -> None:
            self._scope = scope
            self.name = name

    scope = object()
    records = NamedCollection(scope, "shared")
    span = NamedCollection(scope, "shared")
    mirror = NamedCollection(scope, "mirror")

    with pytest.raises(RedactionDriftError, match="collections must be distinct"):
        CouchbaseAdapter(
            records,
            span,
            mirror,
            scan=lambda _collection: [],
            current_reads=True,
        )

    CouchbaseAdapter(
        records,
        NamedCollection(object(), "shared"),
        mirror,
        scan=lambda _collection: [],
        current_reads=True,
    )


def test_dynamodb_rejects_named_tables_from_the_same_client() -> None:
    class NamedTable:
        def __init__(self, client: object, name: str) -> None:
            self.table_name = name
            self.meta = SimpleNamespace(client=client)
            self.key_schema = [{"AttributeName": "key", "KeyType": "HASH"}]

    client = object()
    records = NamedTable(client, "shared")
    span = NamedTable(client, "shared")

    with pytest.raises(RedactionDriftError, match="tables must be distinct"):
        DynamoDBAdapter(records, span, meta_key={"key": "meta"})

    DynamoDBAdapter(
        records,
        NamedTable(object(), "shared"),
        meta_key={"key": "meta"},
    )


@pytest.mark.parametrize(
    "field_name",
    [
        "span_member_id_column",
        "mirror_id_column",
        "mirror_reason_column",
        "mirror_flag_column",
    ],
)
def test_dynamodb_rejects_layer_discriminator_as_a_mapped_field(field_name: str) -> None:
    class Table:
        key_schema = [{"AttributeName": "key", "KeyType": "HASH"}]

        def __init__(self, name: str) -> None:
            self.table_name = name
            self.meta = SimpleNamespace(client=object())

    mapping = SchemaMapping(**{field_name: "layer"})

    with pytest.raises(RedactionDriftError, match="reserved layer discriminator"):
        DynamoDBAdapter(
            Table("records"),
            Table("span"),
            mapping=mapping,
            meta_key={"key": "meta"},
        )


@pytest.mark.parametrize(
    ("field_name", "reserved_name"),
    [
        ("span_member_id_column", "state"),
        ("span_member_id_column", "generation"),
        ("mirror_id_column", "state"),
        ("mirror_id_column", "generation"),
    ],
)
def test_couchbase_rejects_marker_fields_as_derived_ids(
    field_name: str,
    reserved_name: str,
) -> None:
    mapping = SchemaMapping(**{field_name: reserved_name})

    with pytest.raises(RedactionDriftError, match="Couchbase marker fields"):
        CouchbaseAdapter(
            object(),
            object(),
            object(),
            scan=lambda _collection: [],
            mapping=mapping,
            current_reads=True,
        )


def test_dynamodb_empty_last_evaluated_key_ends_scan() -> None:
    class Table:
        key_schema = [{"AttributeName": "key", "KeyType": "HASH"}]

        def __init__(self, name: str) -> None:
            self.table_name = name
            self.meta = SimpleNamespace(client=object())
            self.calls: list[dict[str, Any]] = []

        def scan(self, **kwargs: Any) -> dict[str, Any]:
            self.calls.append(kwargs)
            if len(self.calls) > 1:
                raise AssertionError("scan continued after its terminal page")
            return {
                "Items": [{"record_id": 7, "sensitive": 1}],
                "LastEvaluatedKey": {},
            }

    records = Table("records")
    span = Table("span")
    adapter = DynamoDBAdapter(records, span, meta_key={"key": "meta"})

    assert adapter.flagged_ids() == frozenset({7})
    assert records.calls == [{"ConsistentRead": True}]


def test_adapter_io_wrapper_suppresses_driver_exception_content() -> None:
    class BrokenMongoDatabase(MongoDatabase):
        def list_collection_names(self) -> list[str]:
            raise RuntimeError("stored-record-content")

    adapter = MongoDBAdapter(BrokenMongoDatabase(), current_reads=True)

    with pytest.raises(RedactionDriftError) as raised:
        adapter.span_member_ids()

    rendered = "".join(
        traceback.format_exception(
            type(raised.value),
            raised.value,
            raised.value.__traceback__,
        )
    )
    assert "stored-record-content" not in rendered
    assert raised.value.__cause__ is None
