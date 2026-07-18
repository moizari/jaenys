"""Adapter contract suite.

One parametrized suite asserts that every adapter satisfies the StoreAdapter
semantics (ID sets, counts, drift detection through the core), run against
the InMemoryAdapter reference and hand-rolled client fakes for pymongo,
redis-py, boto3 DynamoDB, Couchbase, and Firestore.  No driver is installed
or imported.

Every fake models the store behavior the adapter docstrings rely on --
e.g. DynamoDB pagination via ``LastEvaluatedKey``, Decimal-typed numbers,
Redis bytes responses, Mongo's inability to distinguish a missing collection
from an empty one.
"""

from __future__ import annotations

from decimal import Decimal
from types import SimpleNamespace
from typing import Any, Callable

import pytest

from jaenys.adapters import (
    CouchbaseAdapter,
    DynamoDBAdapter,
    FirestoreAdapter,
    InMemoryAdapter,
    MongoDBAdapter,
    RedisAdapter,
    StoreAdapter,
)
from jaenys.adapters.protocol import _reject_unsafe_document_name
from jaenys.core import (
    BLUR,
    HIDDEN,
    LayerReceipt,
    VISIBLE,
    SchemaMapping,
    RedactionDriftError,
    adapter_status,
    assert_adapter_current,
    load_guard_from_adapter,
    verify_guard_current,
)

# Shared scenario: 7 records; 2 is standalone flagged, 4-6 form a span with
# 5 flagged inside it.
RECORDS = {1: 0, 2: 1, 3: 0, 4: 0, 5: 1, 6: 0, 7: 0}
SPAN_MEMBERS = frozenset({4, 5, 6})
FLAGGED = frozenset({2, 5})


def receipt_meta(generation: int, members: set[int] | frozenset[int]) -> dict[str, Any]:
    receipt = LayerReceipt.from_members(members)
    return {
        "state": "ready",
        "generation": generation,
        "member_count": receipt.member_count,
        "member_digest": receipt.member_digest,
    }


# ---------------------------------------------------------------------------
# Client fakes
# ---------------------------------------------------------------------------


class FakeMongoCollection:
    def __init__(self, database: "FakeMongoDatabase", name: str) -> None:
        self._database = database
        self._name = name

    def _docs(self) -> list[dict]:
        return self._database._collections.get(self._name, [])

    @staticmethod
    def _matches(actual: Any, condition: Any) -> bool:
        # Enough of the query language for the adapter: plain equality plus the
        # ``{"$in": [...]}`` operator that counts() emits for the flag.
        if isinstance(condition, dict) and "$in" in condition:
            return any(actual == option for option in condition["$in"])
        if isinstance(condition, dict) and "$nin" in condition:
            return all(actual != option for option in condition["$nin"])
        return actual == condition

    @classmethod
    def _matches_query(cls, doc: dict, query: dict) -> bool:
        if "$and" in query:
            return all(cls._matches_query(doc, clause) for clause in query["$and"])
        return all(cls._matches(doc.get(key), value) for key, value in query.items())

    def find(self, query: dict | None = None, projection: Any = None) -> list[dict]:
        self._database._check()
        query = query or {}
        return [doc for doc in self._docs() if self._matches_query(doc, query)]

    def distinct(self, key: str, query: dict | None = None) -> list:
        # Real pymongo semantics: docs missing the field contribute nothing;
        # a doc with an explicit None value contributes None (which the
        # adapter's coercer then refuses).
        self._database._check()
        values: list = []
        for doc in self.find(query or {}):
            if key in doc and doc[key] not in values:
                values.append(doc[key])
        return values

    def count_documents(self, query: dict) -> int:
        return len(self.find(query))


class FakeMongoDatabase:
    """Missing and empty collections both ``find()`` to nothing, as in Mongo."""

    def __init__(self) -> None:
        self._collections: dict[str, list[dict]] = {}
        self.available = True

    def _check(self) -> None:
        if not self.available:
            raise ConnectionError("connection refused")

    def __getitem__(self, name: str) -> FakeMongoCollection:
        return FakeMongoCollection(self, name)

    def list_collection_names(self) -> list[str]:
        self._check()
        return list(self._collections)

    def create_collection_with(self, name: str, docs: list[dict]) -> None:
        self._collections[name] = list(docs)

    def drop_collection(self, name: str) -> None:
        self._collections.pop(name, None)


class FakeRedisClient:
    """Returns bytes, as a redis-py client without decode_responses does."""

    def __init__(self) -> None:
        self._sets: dict[str, set[bytes]] = {}
        self._strings: dict[str, bytes] = {}
        self.available = True

    def _check(self) -> None:
        if not self.available:
            raise ConnectionError("connection refused")

    def smembers(self, key: str) -> set[bytes]:
        self._check()
        return set(self._sets.get(key, set()))

    def exists(self, key: str) -> int:
        self._check()
        return int(key in self._sets or key in self._strings)

    def get(self, key: str) -> bytes | None:
        self._check()
        return self._strings.get(key)

    def sadd(self, key: str, *values: Any) -> None:
        self._sets.setdefault(key, set()).update(str(value).encode() for value in values)

    def srem(self, key: str, *values: Any) -> None:
        self._sets.get(key, set()).difference_update(str(value).encode() for value in values)

    def set(self, key: str, value: Any) -> None:
        self._strings[key] = str(value).encode()

    def delete(self, *keys: str) -> None:
        for key in keys:
            self._sets.pop(key, None)
            self._strings.pop(key, None)


class FakeDynamoTable:
    """Paginates every scan (page size 2) and stores numbers as Decimal."""

    def __init__(
        self,
        page_size: int = 2,
        *,
        key_fields: tuple[str, ...] = ("layer", "entry_key"),
    ) -> None:
        self.items: list[dict] = []
        self.page_size = page_size
        self.key_schema = [
            {
                "AttributeName": field,
                "KeyType": "HASH" if index == 0 else "RANGE",
            }
            for index, field in enumerate(key_fields)
        ]
        self.available = True
        self.scan_calls: list[dict[str, Any]] = []
        self.get_calls: list[dict[str, Any]] = []
        self.after_scan: Callable[[], None] | None = None

    def _check(self) -> None:
        if not self.available:
            raise ConnectionError("connection refused")

    @staticmethod
    def _value_equals(actual: Any, expected: Any) -> bool:
        # DynamoDB equality is typed: BOOL only equals BOOL, numbers compare
        # numerically (Decimal("1") matches 1).  Python's True == 1 would
        # paper over exactly the mismatch the adapter has to handle.
        if isinstance(actual, bool) or isinstance(expected, bool):
            return isinstance(actual, bool) and isinstance(expected, bool) and actual is expected
        return actual == expected

    @classmethod
    def _matches(cls, item: dict, kwargs: dict) -> bool:
        expression = kwargs.get("FilterExpression")
        if expression is None:
            return True
        for clause in expression.split(" OR "):
            name_token, _, value_token = clause.partition(" = ")
            attr = kwargs["ExpressionAttributeNames"][name_token.strip()]
            value = kwargs["ExpressionAttributeValues"][value_token.strip()]
            if cls._value_equals(item.get(attr), value):
                return True
        return False

    def scan(self, **kwargs: Any) -> dict:
        self._check()
        self.scan_calls.append(dict(kwargs))
        matched = [item for item in self.items if self._matches(item, kwargs)]
        start_key = kwargs.get("ExclusiveStartKey")
        start = 0
        if start_key is not None:
            key_fields = tuple(entry["AttributeName"] for entry in self.key_schema)
            if not isinstance(start_key, dict) or set(start_key) != set(key_fields):
                raise ValueError("invalid exclusive start key")
            for index, item in enumerate(matched):
                if all(
                    self._value_equals(item.get(field), start_key[field]) for field in key_fields
                ):
                    start = index + 1
                    break
            else:
                raise ValueError("exclusive start key was not found")
        page = matched[start : start + self.page_size]
        response: dict[str, Any] = {}
        if kwargs.get("Select") == "COUNT":
            response["Count"] = len(page)
        else:
            response["Items"] = page
        if start + self.page_size < len(matched):
            last_item = page[-1]
            response["LastEvaluatedKey"] = {
                entry["AttributeName"]: last_item[entry["AttributeName"]]
                for entry in self.key_schema
            }
        if self.after_scan is not None:
            callback = self.after_scan
            self.after_scan = None
            callback()
        return response

    def get_item(self, Key: dict, **kwargs: Any) -> dict:
        self._check()
        expected = {entry["AttributeName"] for entry in self.key_schema}
        if set(Key) != expected:
            raise ValueError("provided key does not match the table key schema")
        self.get_calls.append({"Key": Key, **kwargs})
        for item in self.items:
            if all(item.get(key) == value for key, value in Key.items()):
                return {"Item": item}
        return {}


class FakeCouchbaseCollection:
    def __init__(self) -> None:
        self.docs: dict[str, dict] = {}
        self.available = True

    def _check(self) -> None:
        if not self.available:
            raise ConnectionError("connection refused")

    def exists(self, doc_id: str) -> Any:
        self._check()
        return SimpleNamespace(exists=doc_id in self.docs)


def fake_couchbase_scan(collection: FakeCouchbaseCollection) -> list[dict]:
    collection._check()
    return [dict(body, id=doc_id) for doc_id, body in collection.docs.items()]


class FakeFirestoreSnapshot:
    def __init__(self, doc_id: str, data: dict | None) -> None:
        self.id = doc_id
        self._data = data

    @property
    def exists(self) -> bool:
        return self._data is not None

    def to_dict(self) -> dict | None:
        return self._data


class FakeFirestoreDocRef:
    def __init__(self, collection: "FakeFirestoreCollection", doc_id: str) -> None:
        self._collection = collection
        self._doc_id = doc_id

    def get(self) -> FakeFirestoreSnapshot:
        self._collection._check()
        return FakeFirestoreSnapshot(self._doc_id, self._collection.docs().get(self._doc_id))


class FakeFirestoreCollection:
    def __init__(self, client: "FakeFirestoreClient", name: str) -> None:
        self._client = client
        self._name = name

    def _check(self) -> None:
        self._client._check()

    def docs(self) -> dict[str, dict]:
        return self._client._collections.setdefault(self._name, {})

    def stream(self) -> list[FakeFirestoreSnapshot]:
        self._check()
        return [FakeFirestoreSnapshot(doc_id, data) for doc_id, data in self.docs().items()]

    def document(self, doc_id: str) -> FakeFirestoreDocRef:
        return FakeFirestoreDocRef(self, doc_id)


class FakeFirestoreClient:
    def __init__(self) -> None:
        self._collections: dict[str, dict[str, dict]] = {}
        self.available = True

    def _check(self) -> None:
        if not self.available:
            raise ConnectionError("connection refused")

    def collection(self, name: str) -> FakeFirestoreCollection:
        return FakeFirestoreCollection(self, name)


# ---------------------------------------------------------------------------
# Harnesses: one per adapter, exposing the same store-lifecycle operations
# ---------------------------------------------------------------------------


class InMemoryHarness:
    def __init__(self, records: dict[int, int], *, derived: bool = True) -> None:
        self.adapter = InMemoryAdapter(records)
        if derived:
            self.adapter.rebuild_derived_layer(span_members=SPAN_MEMBERS & set(records))

    def set_flag(self, record_id: int, flag: int) -> None:
        self.adapter.set_flag(record_id, flag)

    def rebuild(self) -> None:
        self.adapter.rebuild_derived_layer()

    def drop_mirror(self) -> None:
        # The reference adapter has no external client to reach around, so the
        # legacy mirror-less shape is induced directly on its derived state.
        self.adapter._mirror_flagged = None

    def make_unavailable(self) -> None:
        self.adapter.available = False


class MongoHarness:
    def __init__(self, records: dict[int, int], *, derived: bool = True) -> None:
        self.primary = FakeMongoDatabase()
        self.span = FakeMongoDatabase()
        self.mapping = SchemaMapping()
        self.generation = 0
        self.primary.create_collection_with(
            self.mapping.record_table,
            [
                {self.mapping.record_id_column: record_id, self.mapping.flag_column: flag}
                for record_id, flag in records.items()
            ],
        )
        self.adapter = MongoDBAdapter(
            self.primary, self.span, mapping=self.mapping, current_reads=True
        )
        if derived:
            self.rebuild()

    def set_flag(self, record_id: int, flag: int) -> None:
        for doc in self.primary._collections[self.mapping.record_table]:
            if doc[self.mapping.record_id_column] == record_id:
                doc[self.mapping.flag_column] = flag
        self.generation += 1
        if self.mapping.meta_table in self.primary._collections:
            self.primary._collections[self.mapping.meta_table][0]["generation"] = self.generation

    def rebuild(self) -> None:
        self.generation += 1
        flagged = [
            doc[self.mapping.record_id_column]
            for doc in self.primary._collections[self.mapping.record_table]
            if doc[self.mapping.flag_column] == 1
        ]
        members = SPAN_MEMBERS & {
            doc[self.mapping.record_id_column]
            for doc in self.primary._collections[self.mapping.record_table]
        }
        self.span.create_collection_with(
            self.mapping.span_member_table,
            [{"_id": "_span_meta", "state": "ready", "generation": self.generation}]
            + [{self.mapping.span_member_id_column: record_id} for record_id in members],
        )
        self.span.create_collection_with(
            self.mapping.mirror_table,
            [{"_id": "_span_meta", "state": "ready", "generation": self.generation}]
            + [
                {
                    self.mapping.mirror_id_column: record_id,
                    self.mapping.mirror_reason_column: self.mapping.reason_flagged,
                    self.mapping.mirror_flag_column: 1,
                }
                for record_id in flagged
            ],
        )
        self.primary.create_collection_with(
            self.mapping.meta_table,
            [{"_id": "_span_meta", **receipt_meta(self.generation, members)}],
        )

    def drop_mirror(self) -> None:
        self.span.drop_collection(self.mapping.mirror_table)

    def make_unavailable(self) -> None:
        self.primary.available = False
        self.span.available = False


class RedisHarness:
    def __init__(self, records: dict[int, int], *, derived: bool = True) -> None:
        self.client = FakeRedisClient()
        self.records = dict(records)
        self.receipt_client = FakeRedisClient()
        self.generation = 0
        self.adapter = RedisAdapter(
            self.client,
            prefix="guard_test",
            receipt_client=self.receipt_client,
            receipt_prefix="guard_test",
            current_reads=True,
        )
        self.client.set("guard_test:record_count", len(records))
        if records:
            self.client.sadd("guard_test:record_ids", *records)
        for record_id, flag in records.items():
            if flag == 1:
                self.client.sadd("guard_test:flagged", record_id)
        if derived:
            self.rebuild()

    def set_flag(self, record_id: int, flag: int) -> None:
        is_new = record_id not in self.records
        self.records[record_id] = flag
        if is_new:
            self.client.sadd("guard_test:record_ids", record_id)
            self.client.set("guard_test:record_count", len(self.records))
        if flag == 1:
            self.client.sadd("guard_test:flagged", record_id)
        else:
            self.client.srem("guard_test:flagged", record_id)
        self.generation += 1
        self.receipt_client.set("guard_test:receipt_generation", self.generation)

    def rebuild(self) -> None:
        self.generation += 1
        members = SPAN_MEMBERS & set(self.records)
        self.client.delete("guard_test:span_members", "guard_test:mirror_flagged")
        if members:
            self.client.sadd("guard_test:span_members", *members)
        flagged = [record_id for record_id, flag in self.records.items() if flag == 1]
        if flagged:
            self.client.sadd("guard_test:mirror_flagged", *flagged)
        self.client.set("guard_test:span_layer_ready", f"ready:{self.generation}")
        self.client.set("guard_test:mirror_ready", f"ready:{self.generation}")
        receipt = receipt_meta(self.generation, members)
        for field, value in receipt.items():
            self.receipt_client.set(f"guard_test:receipt_{field}", value)

    def drop_mirror(self) -> None:
        self.client.delete("guard_test:mirror_ready", "guard_test:mirror_flagged")

    def make_unavailable(self) -> None:
        self.client.available = False
        self.receipt_client.available = False


class DynamoHarness:
    def __init__(self, records: dict[int, int], *, derived: bool = True) -> None:
        self.records_table = FakeDynamoTable(key_fields=("record_id",))
        self.span_table = FakeDynamoTable()
        self.receipt_table = FakeDynamoTable(key_fields=("layer",))
        self.mapping = SchemaMapping()
        self.generation = 0
        self.records_table.items = [
            {
                self.mapping.record_id_column: Decimal(record_id),
                self.mapping.flag_column: Decimal(flag),
            }
            for record_id, flag in records.items()
        ]
        self.adapter = DynamoDBAdapter(
            self.records_table,
            self.span_table,
            mapping=self.mapping,
            meta_key={"layer": "meta", "entry_key": "meta"},
            receipt_table=self.receipt_table,
            receipt_key={"layer": "receipt"},
        )
        if derived:
            self.rebuild()

    def set_flag(self, record_id: int, flag: int) -> None:
        for item in self.records_table.items:
            if item[self.mapping.record_id_column] == Decimal(record_id):
                item[self.mapping.flag_column] = Decimal(flag)
        self.generation += 1
        if self.receipt_table.items:
            self.receipt_table.items[0]["generation"] = self.generation

    def rebuild(self) -> None:
        self.generation += 1
        flagged = [
            int(item[self.mapping.record_id_column])
            for item in self.records_table.items
            if item[self.mapping.flag_column] == Decimal(1)
        ]
        members = SPAN_MEMBERS & {
            int(item[self.mapping.record_id_column]) for item in self.records_table.items
        }
        self.span_table.items = (
            [
                {
                    "layer": "meta",
                    "entry_key": "meta",
                    "state": "ready",
                    "generation": self.generation,
                    "mirror_ready": True,
                }
            ]
            + [
                {
                    "layer": "span_member",
                    "entry_key": f"span:{record_id}",
                    self.mapping.span_member_id_column: Decimal(record_id),
                }
                for record_id in members
            ]
            + [
                {
                    "layer": "mirror_flagged",
                    "entry_key": f"mirror:{record_id}",
                    self.mapping.mirror_id_column: Decimal(record_id),
                }
                for record_id in flagged
            ]
        )
        self.receipt_table.items = [{"layer": "receipt", **receipt_meta(self.generation, members)}]

    def drop_mirror(self) -> None:
        self.span_table.items = [
            {
                "layer": "meta",
                "entry_key": "meta",
                "state": "ready",
                "generation": self.generation,
            }
            if item.get("layer") == "meta"
            else item
            for item in self.span_table.items
            if item.get("layer") != "mirror_flagged"
        ]

    def make_unavailable(self) -> None:
        self.records_table.available = False
        self.span_table.available = False
        self.receipt_table.available = False


class CouchbaseHarness:
    def __init__(self, records: dict[int, int], *, derived: bool = True) -> None:
        self.records_collection = FakeCouchbaseCollection()
        self.span_collection = FakeCouchbaseCollection()
        self.mirror_collection: FakeCouchbaseCollection | None = FakeCouchbaseCollection()
        self.receipt_collection = FakeCouchbaseCollection()
        self.mapping = SchemaMapping()
        self.generation = 0
        for record_id, flag in records.items():
            self.records_collection.docs[f"r{record_id}"] = {
                self.mapping.record_id_column: record_id,
                self.mapping.flag_column: flag,
            }
        self._make_adapter()
        if derived:
            self.rebuild()

    def _make_adapter(self) -> None:
        self.adapter = CouchbaseAdapter(
            self.records_collection,
            self.span_collection,
            self.mirror_collection,
            scan=fake_couchbase_scan,
            mapping=self.mapping,
            receipt_collection=self.receipt_collection,
            current_reads=True,
        )

    def set_flag(self, record_id: int, flag: int) -> None:
        self.records_collection.docs[f"r{record_id}"][self.mapping.flag_column] = flag
        self.generation += 1
        if "_span_meta" in self.receipt_collection.docs:
            self.receipt_collection.docs["_span_meta"]["generation"] = self.generation

    def rebuild(self) -> None:
        self.generation += 1
        flagged = [
            doc[self.mapping.record_id_column]
            for doc in self.records_collection.docs.values()
            if doc[self.mapping.flag_column] == 1
        ]
        members = SPAN_MEMBERS & {
            doc[self.mapping.record_id_column] for doc in self.records_collection.docs.values()
        }
        self.span_collection.docs = {
            "_span_meta": {"state": "ready", "generation": self.generation}
        }
        for record_id in members:
            self.span_collection.docs[f"m{record_id}"] = {
                self.mapping.span_member_id_column: record_id
            }
        if self.mirror_collection is not None:
            self.mirror_collection.docs = {
                "_span_meta": {"state": "ready", "generation": self.generation}
            }
            for record_id in flagged:
                self.mirror_collection.docs[f"f{record_id}"] = {
                    self.mapping.mirror_id_column: record_id,
                    self.mapping.mirror_reason_column: self.mapping.reason_flagged,
                    self.mapping.mirror_flag_column: 1,
                }
        self.receipt_collection.docs = {"_span_meta": receipt_meta(self.generation, members)}

    def drop_mirror(self) -> None:
        self.mirror_collection = None
        self._make_adapter()

    def make_unavailable(self) -> None:
        self.records_collection.available = False
        self.span_collection.available = False
        if self.mirror_collection is not None:
            self.mirror_collection.available = False
        self.receipt_collection.available = False


class FirestoreHarness:
    def __init__(self, records: dict[int, int], *, derived: bool = True) -> None:
        self.client = FakeFirestoreClient()
        self.mapping = SchemaMapping()
        self.generation = 0
        records_docs = self.client.collection(self.mapping.record_table).docs()
        for record_id, flag in records.items():
            records_docs[f"r{record_id}"] = {
                self.mapping.record_id_column: record_id,
                self.mapping.flag_column: flag,
            }
        self.adapter = FirestoreAdapter(self.client, mapping=self.mapping)
        if derived:
            self.rebuild()

    def set_flag(self, record_id: int, flag: int) -> None:
        docs = self.client.collection(self.mapping.record_table).docs()
        docs[f"r{record_id}"][self.mapping.flag_column] = flag
        self.generation += 1
        if self.mapping.meta_table in self.client._collections:
            receipt_docs = self.client.collection(self.mapping.meta_table).docs()
            receipt_docs["_span_meta"]["generation"] = self.generation

    def rebuild(self) -> None:
        self.generation += 1
        records_docs = self.client.collection(self.mapping.record_table).docs()
        flagged = [
            doc[self.mapping.record_id_column]
            for doc in records_docs.values()
            if doc[self.mapping.flag_column] == 1
        ]
        members = SPAN_MEMBERS & {
            doc[self.mapping.record_id_column] for doc in records_docs.values()
        }
        span_docs = self.client.collection(self.mapping.span_member_table).docs()
        span_docs.clear()
        span_docs["_span_meta"] = {"state": "ready", "generation": self.generation}
        for record_id in members:
            span_docs[f"m{record_id}"] = {self.mapping.span_member_id_column: record_id}
        mirror_docs = self.client.collection(self.mapping.mirror_table).docs()
        mirror_docs.clear()
        mirror_docs["_span_meta"] = {"state": "ready", "generation": self.generation}
        for record_id in flagged:
            mirror_docs[f"f{record_id}"] = {
                self.mapping.mirror_id_column: record_id,
                self.mapping.mirror_reason_column: self.mapping.reason_flagged,
                self.mapping.mirror_flag_column: 1,
            }
        receipt_docs = self.client.collection(self.mapping.meta_table).docs()
        receipt_docs.clear()
        receipt_docs["_span_meta"] = receipt_meta(self.generation, members)

    def drop_mirror(self) -> None:
        self.client._collections.pop(self.mapping.mirror_table, None)

    def make_unavailable(self) -> None:
        self.client.available = False


HARNESSES: dict[str, Callable[..., Any]] = {
    "in-memory": InMemoryHarness,
    "mongodb": MongoHarness,
    "redis": RedisHarness,
    "dynamodb": DynamoHarness,
    "couchbase": CouchbaseHarness,
    "firestore": FirestoreHarness,
}


@pytest.mark.parametrize("harness_type", [MongoHarness, CouchbaseHarness, FirestoreHarness])
def test_document_adapter_rejects_zero_flag_on_flagged_mirror_row(harness_type) -> None:
    harness = harness_type(RECORDS)
    mapping = harness.mapping
    if isinstance(harness, MongoHarness):
        documents = harness.span._collections[mapping.mirror_table]
    elif isinstance(harness, CouchbaseHarness):
        documents = list(harness.mirror_collection.docs.values())
    else:
        documents = list(harness.client.collection(mapping.mirror_table).docs().values())
    flagged_document = next(
        document
        for document in documents
        if document.get(mapping.mirror_reason_column) == mapping.reason_flagged
    )
    flagged_document[mapping.mirror_flag_column] = 0

    with pytest.raises(RedactionDriftError, match="source flag other than 1"):
        harness.adapter.verification_state()


@pytest.mark.parametrize("harness_type", [MongoHarness, CouchbaseHarness, FirestoreHarness])
def test_document_adapter_rejects_canonical_duplicate_flagged_mirror_ids(harness_type) -> None:
    harness = harness_type(RECORDS)
    mapping = harness.mapping
    duplicate = {
        mapping.mirror_id_column: "02",
        mapping.mirror_reason_column: mapping.reason_flagged,
        mapping.mirror_flag_column: 1,
    }
    if isinstance(harness, MongoHarness):
        harness.span._collections[mapping.mirror_table].append(duplicate)
    elif isinstance(harness, CouchbaseHarness):
        harness.mirror_collection.docs["duplicate"] = duplicate
    else:
        harness.client.collection(mapping.mirror_table).docs()["duplicate"] = duplicate

    with pytest.raises(RedactionDriftError, match="duplicate record ids"):
        harness.adapter.verification_state()


def test_dynamodb_rejects_canonical_duplicate_flagged_mirror_ids() -> None:
    harness = DynamoHarness(RECORDS)
    harness.span_table.items.append(
        {
            "layer": "mirror_flagged",
            "entry_key": "mirror:duplicate",
            harness.mapping.mirror_id_column: "02",
        }
    )

    with pytest.raises(RedactionDriftError, match="duplicate record ids"):
        harness.adapter.verification_state()


@pytest.mark.parametrize(
    "harness_type", [MongoHarness, DynamoHarness, CouchbaseHarness, FirestoreHarness]
)
def test_adapters_reject_mixed_representation_span_member_duplicates(harness_type) -> None:
    harness = harness_type(RECORDS)
    mapping = harness.mapping
    if isinstance(harness, MongoHarness):
        harness.span._collections[mapping.span_member_table].append(
            {mapping.span_member_id_column: "04"}
        )
    elif isinstance(harness, DynamoHarness):
        harness.span_table.items.append(
            {
                "layer": "span_member",
                "entry_key": "span:duplicate",
                mapping.span_member_id_column: "04",
            }
        )
    elif isinstance(harness, CouchbaseHarness):
        harness.span_collection.docs["duplicate"] = {mapping.span_member_id_column: "04"}
    else:
        harness.client.collection(mapping.span_member_table).docs()["duplicate"] = {
            mapping.span_member_id_column: "04"
        }

    with pytest.raises(RedactionDriftError, match="duplicate record ids"):
        harness.adapter.verification_state()


@pytest.fixture(params=sorted(HARNESSES))
def make_harness(request: pytest.FixtureRequest) -> Callable[..., Any]:
    return HARNESSES[request.param]


# ---------------------------------------------------------------------------
# Contract suite (every adapter must pass every test)
# ---------------------------------------------------------------------------


def test_satisfies_protocol(make_harness: Callable[..., Any]) -> None:
    assert isinstance(make_harness(RECORDS).adapter, StoreAdapter)


def test_protocol_requires_coherent_verification_snapshot() -> None:
    class FourDirectReads:
        def span_member_ids(self) -> frozenset[int]:
            return frozenset()

        def flagged_ids(self) -> frozenset[int]:
            return frozenset()

        def mirror_flagged_ids(self) -> frozenset[int]:
            return frozenset()

        def counts(self) -> dict[str, int]:
            return {"records": 0, "flagged": 0}

    assert not isinstance(FourDirectReads(), StoreAdapter)


def test_reports_expected_id_sets_and_counts(make_harness: Callable[..., Any]) -> None:
    adapter = make_harness(RECORDS).adapter
    assert adapter.span_member_ids() == SPAN_MEMBERS
    assert adapter.flagged_ids() == FLAGGED
    assert adapter.mirror_flagged_ids() == FLAGGED
    assert adapter.counts() == {"records": 7, "flagged": 2}


def test_clean_pair_passes_verification(make_harness: Callable[..., Any]) -> None:
    adapter = make_harness(RECORDS).adapter
    assert_adapter_current(adapter)  # must not raise
    report = adapter_status(adapter)
    assert report["layers_in_sync"] is True
    assert report["span_layer_ready"] is True
    assert report["unique_span_member_ids"] == 3


def test_guard_classifies_three_states(make_harness: Callable[..., Any]) -> None:
    guard = load_guard_from_adapter(make_harness(RECORDS).adapter)
    assert guard.classify(1, 0) == VISIBLE
    assert guard.classify(2, 1) == BLUR
    assert guard.classify(4, 0) == HIDDEN
    assert guard.classify(5, 1) == HIDDEN  # in-span wins over the flag

    rows = [{"record_id": record_id, "sensitive": flag} for record_id, flag in RECORDS.items()]
    annotated = guard.annotate_rows(rows)
    assert [row["record_id"] for row in annotated] == [1, 2, 3, 7]
    assert [row["blurred"] for row in annotated] == [False, True, False, False]
    assert [row["record_id"] for row in guard.filter_rows(rows)] == [1, 3, 7]


def test_flag_edit_without_rebuild_refuses(make_harness: Callable[..., Any]) -> None:
    harness = make_harness(RECORDS)
    guard = load_guard_from_adapter(harness.adapter)
    harness.set_flag(3, 1)
    with pytest.raises(RedactionDriftError):
        assert_adapter_current(harness.adapter)
    with pytest.raises(RedactionDriftError):
        verify_guard_current(harness.adapter.flagged_ids(), guard)


def test_unflag_without_rebuild_refuses(make_harness: Callable[..., Any]) -> None:
    harness = make_harness(RECORDS)
    harness.set_flag(2, 0)  # mirror still claims record 2 was flagged
    with pytest.raises(RedactionDriftError):
        assert_adapter_current(harness.adapter)


def test_rebuild_restores_service(make_harness: Callable[..., Any]) -> None:
    harness = make_harness(RECORDS)
    harness.set_flag(3, 1)
    harness.rebuild()
    assert_adapter_current(harness.adapter)  # must not raise
    assert harness.adapter.mirror_flagged_ids() == FLAGGED | {3}


def test_never_derived_with_flags_refuses(make_harness: Callable[..., Any]) -> None:
    harness = make_harness(RECORDS, derived=False)
    assert harness.adapter.span_member_ids() is None
    with pytest.raises(RedactionDriftError):
        assert_adapter_current(harness.adapter)
    report = adapter_status(harness.adapter)
    assert report["layers_in_sync"] is False
    assert report["span_layer_ready"] is False
    assert "refusal" in report


def test_never_derived_without_flags_refuses(make_harness: Callable[..., Any]) -> None:
    harness = make_harness({1: 0, 2: 0}, derived=False)
    with pytest.raises(RedactionDriftError):
        assert_adapter_current(harness.adapter)


def test_legacy_mirrorless_store_refuses(make_harness: Callable[..., Any]) -> None:
    harness = make_harness(RECORDS)
    harness.drop_mirror()
    assert harness.adapter.mirror_flagged_ids() is None
    with pytest.raises(RedactionDriftError):
        assert_adapter_current(harness.adapter)


def test_unreachable_store_refuses(make_harness: Callable[..., Any]) -> None:
    harness = make_harness(RECORDS)
    harness.make_unavailable()
    for method in (
        "span_member_ids",
        "flagged_ids",
        "mirror_flagged_ids",
        "counts",
        "verification_state",
    ):
        with pytest.raises(RedactionDriftError):
            getattr(harness.adapter, method)()
    with pytest.raises(RedactionDriftError):
        assert_adapter_current(harness.adapter)


def test_status_report_is_counts_only(make_harness: Callable[..., Any]) -> None:
    report = adapter_status(make_harness(RECORDS).adapter)
    assert set(report["counts"]) >= {"records", "flagged"}
    assert all(isinstance(value, int) for value in report["counts"].values())


# ---------------------------------------------------------------------------
# Store-specific behavior
# ---------------------------------------------------------------------------


def test_adapters_import_and_resolve_without_drivers() -> None:
    import jaenys.adapters as adapters_pkg

    for attr in (
        "MongoDBAdapter",
        "RedisAdapter",
        "DynamoDBAdapter",
        "CouchbaseAdapter",
        "FirestoreAdapter",
    ):
        assert getattr(adapters_pkg, attr) is not None


def test_adapter_string_member_ids_are_coerced_not_trusted() -> None:
    """An adapter returning digit-string ids must not classify an in-span record clear."""

    class StringIdAdapter:
        name = "stringy"

        def span_member_ids(self) -> frozenset:
            return frozenset({"5", "6"})

        def flagged_ids(self) -> frozenset:
            return frozenset()

        def mirror_flagged_ids(self) -> frozenset:
            return frozenset()

        def counts(self) -> dict:
            return {"records": 7, "flagged": 0}

        def span_receipt(self) -> LayerReceipt:
            return LayerReceipt.from_members({5, 6})

        def verification_state(self) -> dict[str, object]:
            return {
                "record_ids": frozenset(range(1, 8)),
                "span_member_ids": frozenset({"5", "6"}),
                "mirror_flagged_ids": frozenset(),
                "flagged_ids": frozenset(),
                "span_receipt": self.span_receipt(),
                "counts": self.counts(),
            }

    guard = load_guard_from_adapter(StringIdAdapter())
    # Without coercion "5" != 5, so the in-span record would classify VISIBLE.
    assert guard.classify(5, 0) == HIDDEN
    assert guard.classify(6, 0) == HIDDEN


def test_adapter_corrupt_string_member_id_refuses() -> None:
    class CorruptIdAdapter:
        name = "stringy"

        def span_member_ids(self) -> frozenset:
            return frozenset({"junk"})

        def flagged_ids(self) -> frozenset:
            return frozenset()

        def mirror_flagged_ids(self) -> frozenset:
            return frozenset()

        def counts(self) -> dict:
            return {"records": 1, "flagged": 0}

        def span_receipt(self) -> LayerReceipt:
            return LayerReceipt.from_members(set())

        def verification_state(self) -> dict[str, object]:
            return {
                "record_ids": frozenset({1}),
                "span_member_ids": frozenset({"junk"}),
                "mirror_flagged_ids": frozenset(),
                "flagged_ids": frozenset(),
                "span_receipt": self.span_receipt(),
                "counts": self.counts(),
            }

    with pytest.raises(RedactionDriftError, match="stringy"):
        load_guard_from_adapter(CorruptIdAdapter())


@pytest.mark.parametrize("bad_name", ["$where", "a.b", "field$", "nested.path"])
def test_mongo_field_name_validation(bad_name: str) -> None:
    with pytest.raises(RedactionDriftError):
        _reject_unsafe_document_name(bad_name, kind="flag_column", store="MongoDB")


@pytest.mark.parametrize("bad_name", ["$where", "a.b"])
def test_firestore_field_name_validation(bad_name: str) -> None:
    with pytest.raises(RedactionDriftError):
        _reject_unsafe_document_name(bad_name, kind="flag_column", store="Firestore")


def test_schema_mapping_blocks_operator_names_first() -> None:
    # The adapters' $/. rejection is defense in depth: the generic identifier
    # allowlist on SchemaMapping already refuses these at construction.
    with pytest.raises(RedactionDriftError):
        SchemaMapping(flag_column="$where")
    with pytest.raises(RedactionDriftError):
        SchemaMapping(record_table="a.b")


def test_mongo_counts_flag_stored_as_boolean() -> None:
    """A flag stored as a BSON boolean is still counted as flagged.

    flagged_ids coerces True -> 1, so counts() must agree; a bare {flag: 1}
    server-side count would miss a boolean-stored flag on a real server and
    under-report against the sync check.
    """

    harness = MongoHarness(RECORDS)
    mapping = harness.mapping
    for doc in harness.primary._collections[mapping.record_table]:
        if doc[mapping.record_id_column] == 2:
            doc[mapping.flag_column] = True  # was integer 1
    assert harness.adapter.counts() == {"records": 7, "flagged": 2}
    assert 2 in harness.adapter.flagged_ids()


def test_mongo_find_visible_returns_only_current_deliverable_rows() -> None:
    harness = MongoHarness(RECORDS)
    adapter = harness.adapter
    guard = load_guard_from_adapter(adapter)
    clear = adapter.find_visible(guard)
    assert [row["record_id"] for row in clear] == [1, 3, 7]
    blurred = adapter.find_visible(guard, include_blur=True)
    assert [(row["record_id"], row["blurred"]) for row in blurred] == [
        (1, False),
        (2, True),
        (3, False),
        (7, False),
    ]


def test_mongo_find_visible_accepts_coercible_string_record_ids() -> None:
    harness = MongoHarness({7: 0})
    harness.primary._collections[harness.mapping.record_table][0][
        harness.mapping.record_id_column
    ] = "7"
    guard = load_guard_from_adapter(harness.adapter)
    assert harness.adapter.find_visible(guard) == [{"record_id": "7", "sensitive": 0}]


@pytest.mark.parametrize("harness_name", ["mongodb", "dynamodb", "couchbase", "firestore"])
def test_document_adapter_duplicate_record_id_refuses(harness_name: str) -> None:
    harness = HARNESSES[harness_name]({1: 0, 2: 1})
    mapping = harness.mapping
    if harness_name == "mongodb":
        harness.primary._collections[mapping.record_table].append(
            {mapping.record_id_column: 1, mapping.flag_column: 0}
        )
    elif harness_name == "dynamodb":
        harness.records_table.items.append(
            {mapping.record_id_column: Decimal(1), mapping.flag_column: Decimal(0)}
        )
    elif harness_name == "couchbase":
        harness.records_collection.docs["duplicate"] = {
            mapping.record_id_column: 1,
            mapping.flag_column: 0,
        }
    else:
        harness.client.collection(mapping.record_table).docs()["duplicate"] = {
            mapping.record_id_column: 1,
            mapping.flag_column: 0,
        }

    with pytest.raises(RedactionDriftError, match="duplicate record ids"):
        assert_adapter_current(harness.adapter)


def test_mongo_find_visible_requires_guard() -> None:
    adapter = MongoHarness(RECORDS).adapter
    with pytest.raises(RedactionDriftError, match="require a Guard"):
        adapter.find_visible([4, 5, 6])  # type: ignore[arg-type]


def test_mongo_find_visible_checks_guard_freshness() -> None:
    harness = MongoHarness(RECORDS)
    guard = load_guard_from_adapter(harness.adapter)
    harness.set_flag(3, 1)
    with pytest.raises(RedactionDriftError):
        harness.adapter.find_visible(guard)


def test_mongo_find_visible_accepts_coercible_string_flags() -> None:
    harness = MongoHarness(RECORDS)
    for doc in harness.primary._collections[harness.mapping.record_table]:
        if doc[harness.mapping.record_id_column] == 1:
            doc[harness.mapping.flag_column] = "0"
    guard = load_guard_from_adapter(harness.adapter)
    visible = harness.adapter.find_visible(guard)
    assert [row[harness.mapping.record_id_column] for row in visible] == [1, 3, 7]


def test_mongo_find_visible_uses_the_caller_query_without_span_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = MongoHarness(RECORDS)
    adapter = harness.adapter
    guard = load_guard_from_adapter(adapter)
    verification_calls = 0
    record_queries: list[dict | None] = []
    original_verification_state = adapter.verification_state
    original_docs = adapter._docs

    def counted_verification_state() -> dict[str, object]:
        nonlocal verification_calls
        verification_calls += 1
        return original_verification_state()

    def tracked_docs(collection: Any, query: dict | None = None) -> list[dict]:
        if getattr(collection, "_name", None) == harness.mapping.record_table:
            record_queries.append(query)
        return original_docs(collection, query)

    monkeypatch.setattr(adapter, "verification_state", counted_verification_state)
    monkeypatch.setattr(adapter, "_docs", tracked_docs)
    query = {harness.mapping.record_id_column: {"$in": [1, 3, 4]}}

    visible = adapter.find_visible(guard, query=query)

    assert [row[harness.mapping.record_id_column] for row in visible] == [1, 3]
    assert record_queries == [None, query, None]
    assert verification_calls == 2


def test_mongo_find_visible_requires_a_guard_from_the_same_adapter() -> None:
    harness = MongoHarness(RECORDS)
    guard = load_guard_from_adapter(harness.adapter)
    other = MongoDBAdapter(
        harness.primary,
        harness.span,
        mapping=harness.mapping,
        current_reads=True,
    )

    with pytest.raises(RedactionDriftError, match="loaded from this adapter"):
        other.find_visible(guard)


@pytest.mark.parametrize("harness_name", sorted(HARNESSES))
def test_orphan_span_member_refuses(harness_name: str) -> None:
    harness = HARNESSES[harness_name](RECORDS)
    if harness_name == "in-memory":
        harness.adapter.records[40] = harness.adapter.records.pop(4)
    elif harness_name == "mongodb":
        for doc in harness.primary._collections[harness.mapping.record_table]:
            if doc[harness.mapping.record_id_column] == 4:
                doc[harness.mapping.record_id_column] = 40
    elif harness_name == "redis":
        harness.client.srem("guard_test:record_ids", 4)
        harness.client.sadd("guard_test:record_ids", 40)
    elif harness_name == "dynamodb":
        for item in harness.records_table.items:
            if item[harness.mapping.record_id_column] == Decimal(4):
                item[harness.mapping.record_id_column] = Decimal(40)
    elif harness_name == "couchbase":
        harness.records_collection.docs["r4"][harness.mapping.record_id_column] = 40
    else:
        docs = harness.client.collection(harness.mapping.record_table).docs()
        docs["r4"][harness.mapping.record_id_column] = 40

    with pytest.raises(RedactionDriftError):
        assert_adapter_current(harness.adapter)


def test_redis_does_not_use_sscan_for_freshness() -> None:
    """SSCAN cannot prove that a mutating set was read completely."""

    class ScanningFakeRedis(FakeRedisClient):
        def __init__(self) -> None:
            super().__init__()
            self.sscan_calls: list[str] = []
            self.smembers_calls: list[str] = []

        def sscan_iter(self, key: str):
            self._check()
            self.sscan_calls.append(key)
            yield from self._sets.get(key, set())

        def smembers(self, key: str) -> set[bytes]:
            self.smembers_calls.append(key)
            return super().smembers(key)

    client = ScanningFakeRedis()
    client.sadd("guard_test:flagged", 2, 5)
    adapter = RedisAdapter(client, prefix="guard_test", current_reads=True)
    assert adapter.flagged_ids() == frozenset({2, 5})
    assert client.sscan_calls == []
    assert client.smembers_calls == ["guard_test:flagged"]


def test_redis_reads_sets_with_smembers() -> None:
    harness = RedisHarness(RECORDS)
    assert harness.adapter.flagged_ids() == FLAGGED


def test_redis_rejects_canonical_duplicate_set_ids() -> None:
    harness = RedisHarness(RECORDS)
    harness.client._sets["guard_test:record_ids"].add(b"01")
    harness.client._sets["guard_test:record_ids"].add(b"1")

    with pytest.raises(RedactionDriftError, match="duplicate record ids"):
        harness.adapter.verification_state()


def test_dynamodb_custom_meta_key_addresses_readiness_item() -> None:
    """Span tables not partition-keyed on "layer" pass their own meta key."""

    records_table = FakeDynamoTable(key_fields=("record_id",))
    span_table = FakeDynamoTable(key_fields=("pk", "sk"))
    receipt_table = FakeDynamoTable(key_fields=("layer",))
    mapping = SchemaMapping()
    records_table.items = [{mapping.record_id_column: Decimal(1), mapping.flag_column: Decimal(0)}]
    # The readiness item lives under a "pk" partition key and carries no
    # "layer" attribute at all -- only the custom meta_key can address it.
    span_table.items = [
        {
            "pk": "readiness",
            "sk": "meta",
            "state": "ready",
            "generation": 1,
            "mirror_ready": True,
        },
        {
            "pk": "span_member",
            "sk": Decimal(1),
            "layer": "span_member",
            mapping.span_member_id_column: Decimal(1),
        },
    ]
    receipt_table.items = [{"layer": "receipt", **receipt_meta(1, {1})}]
    adapter = DynamoDBAdapter(
        records_table,
        span_table,
        mapping=mapping,
        meta_key={"pk": "readiness", "sk": "meta"},
        receipt_table=receipt_table,
        receipt_key={"layer": "receipt"},
    )
    assert adapter.span_member_ids() == frozenset({1})

    with pytest.raises(RedactionDriftError, match="meta_key is required"):
        DynamoDBAdapter(records_table, span_table, mapping=mapping)
    with pytest.raises(RedactionDriftError, match="does not match"):
        DynamoDBAdapter(
            records_table,
            span_table,
            mapping=mapping,
            meta_key={"pk": "readiness"},
        )


def test_dynamodb_paginates_and_converts_decimals() -> None:
    # Page size 2 with 7 records forces multiple LastEvaluatedKey round trips
    # on every scan, and all ids arrive as Decimal.
    harness = DynamoHarness(RECORDS)
    assert harness.adapter.counts() == {"records": 7, "flagged": 2}
    assert all(isinstance(record_id, int) for record_id in harness.adapter.span_member_ids())


def test_dynamodb_uses_strongly_consistent_reads() -> None:
    harness = DynamoHarness(RECORDS)
    harness.adapter.verification_state()
    assert harness.records_table.scan_calls
    assert harness.span_table.scan_calls
    assert harness.span_table.get_calls
    assert harness.receipt_table.get_calls
    assert all(call.get("ConsistentRead") is True for call in harness.records_table.scan_calls)
    assert all(call.get("ConsistentRead") is True for call in harness.span_table.scan_calls)
    assert all(call.get("ConsistentRead") is True for call in harness.span_table.get_calls)
    assert all(call.get("ConsistentRead") is True for call in harness.receipt_table.get_calls)


def test_dynamodb_refuses_generation_change_during_scan() -> None:
    harness = DynamoHarness(RECORDS)

    def advance_generation() -> None:
        harness.span_table.items[0]["generation"] += 1

    harness.span_table.after_scan = advance_generation
    with pytest.raises(RedactionDriftError, match="generation"):
        harness.adapter.verification_state()


def test_dynamodb_rejects_scan_response_without_items() -> None:
    harness = DynamoHarness(RECORDS)

    def malformed_scan(**_kwargs: Any) -> dict[str, Any]:
        return {"Count": 0, "ScannedCount": 0}

    harness.records_table.scan = malformed_scan  # type: ignore[method-assign]
    with pytest.raises(RedactionDriftError, match="invalid response"):
        harness.adapter.verification_state()


@pytest.mark.parametrize(
    "field_name",
    [
        "record_id_column",
        "flag_column",
        "span_member_id_column",
        "mirror_id_column",
        "mirror_reason_column",
        "mirror_flag_column",
    ],
)
def test_couchbase_rejects_scan_metadata_field_collisions(field_name: str) -> None:
    mapping = SchemaMapping(**{field_name: "id"})
    with pytest.raises(RedactionDriftError, match="scan metadata"):
        CouchbaseAdapter(
            FakeCouchbaseCollection(),
            FakeCouchbaseCollection(),
            FakeCouchbaseCollection(),
            scan=fake_couchbase_scan,
            mapping=mapping,
            current_reads=True,
        )


def test_couchbase_meta_doc_never_counted_as_member() -> None:
    adapter = CouchbaseHarness(RECORDS).adapter
    assert adapter.span_member_ids() == SPAN_MEMBERS


@pytest.mark.parametrize("harness_name", sorted(HARNESSES))
def test_wiped_members_refuse_even_without_flags(harness_name: str) -> None:
    harness = HARNESSES[harness_name]({1: 0, 4: 0, 5: 0, 6: 0})
    if harness_name == "in-memory":
        harness.adapter.set_span_members(set())
    elif harness_name == "mongodb":
        harness.span._collections[harness.mapping.span_member_table] = [
            {"_id": "_span_meta", "state": "ready", "generation": harness.generation}
        ]
    elif harness_name == "redis":
        harness.client.delete("guard_test:span_members")
    elif harness_name == "dynamodb":
        harness.span_table.items = [
            item for item in harness.span_table.items if item.get("layer") != "span_member"
        ]
    elif harness_name == "couchbase":
        harness.span_collection.docs = {
            "_span_meta": {"state": "ready", "generation": harness.generation}
        }
    else:
        span_docs = harness.client.collection(harness.mapping.span_member_table).docs()
        span_docs.clear()
        span_docs["_span_meta"] = {
            "state": "ready",
            "generation": harness.generation,
        }
    with pytest.raises(RedactionDriftError):
        assert_adapter_current(harness.adapter)


@pytest.mark.parametrize("harness_name", ["mongodb", "redis", "dynamodb", "couchbase", "firestore"])
def test_generation_metadata_rejects_boolean(harness_name: str) -> None:
    harness = HARNESSES[harness_name](RECORDS)
    if harness_name == "mongodb":
        harness.span._collections[harness.mapping.span_member_table][0]["generation"] = True
    elif harness_name == "redis":
        harness.client.set("guard_test:span_layer_ready", "ready:True")
    elif harness_name == "dynamodb":
        harness.span_table.items[0]["generation"] = True
    elif harness_name == "couchbase":
        harness.span_collection.docs["_span_meta"]["generation"] = True
    else:
        harness.client.collection(harness.mapping.span_member_table).docs()["_span_meta"][
            "generation"
        ] = True
    with pytest.raises(RedactionDriftError, match="generation"):
        harness.adapter.verification_state()


@pytest.mark.parametrize(
    "harness_name",
    ["mongodb", "redis", "dynamodb", "couchbase", "firestore"],
)
def test_missing_span_snapshot_rechecks_receipt_after_primary_read(
    harness_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = HARNESSES[harness_name]({1: 0, 2: 0})

    if harness_name == "mongodb":
        harness.span.drop_collection(harness.mapping.span_member_table)

        def advance() -> None:
            harness.primary._collections[harness.mapping.meta_table][0]["generation"] += 1

        original = harness.adapter._record_flags

        def read_mongo_primary() -> list[tuple[int, int]]:
            rows = original()
            advance()
            return rows

        monkeypatch.setattr(harness.adapter, "_record_flags", read_mongo_primary)
    elif harness_name == "redis":
        harness.client.delete("guard_test:span_layer_ready")
        original_set_ids = harness.adapter._set_ids

        def read_set(key: str) -> frozenset[int]:
            ids = original_set_ids(key)
            if key == "guard_test:record_ids":
                current = int(harness.receipt_client.get("guard_test:receipt_generation"))
                harness.receipt_client.set("guard_test:receipt_generation", current + 1)
            return ids

        monkeypatch.setattr(harness.adapter, "_set_ids", read_set)
    elif harness_name == "dynamodb":
        harness.span_table.items = [
            item for item in harness.span_table.items if item.get("layer") != "meta"
        ]
        original = harness.adapter._record_flags

        def read_dynamo_primary() -> list[tuple[int, int]]:
            rows = original()
            harness.receipt_table.items[0]["generation"] += 1
            return rows

        monkeypatch.setattr(harness.adapter, "_record_flags", read_dynamo_primary)
    elif harness_name == "couchbase":
        harness.span_collection.docs.clear()
        original = harness.adapter._record_flags

        def read_couchbase_primary() -> list[tuple[int, int]]:
            rows = original()
            harness.receipt_collection.docs["_span_meta"]["generation"] += 1
            return rows

        monkeypatch.setattr(harness.adapter, "_record_flags", read_couchbase_primary)
    else:
        harness.client.collection(harness.mapping.span_member_table).docs().clear()
        original = harness.adapter._record_flags

        def read_firestore_primary() -> list[tuple[int, int]]:
            rows = original()
            receipt = harness.client.collection(harness.mapping.meta_table).docs()
            receipt["_span_meta"]["generation"] += 1
            return rows

        monkeypatch.setattr(harness.adapter, "_record_flags", read_firestore_primary)

    with pytest.raises(RedactionDriftError, match="generation changed"):
        harness.adapter.verification_state()


# ---------------------------------------------------------------------------
# Corrupt store data must fail closed (RedactionDriftError naming the store),
# never a raw ValueError/TypeError and never a silently truncated float.
# ---------------------------------------------------------------------------


def test_in_memory_refuses_corrupt_flags() -> None:
    with pytest.raises(RedactionDriftError, match="flag must be 0 or 1"):
        InMemoryAdapter({1: 2})

    adapter = InMemoryAdapter({1: 0})
    with pytest.raises(RedactionDriftError, match="flag is not an integral value"):
        adapter.set_flag(1, 3.7)


def test_in_memory_refuses_canonical_duplicate_record_ids() -> None:
    with pytest.raises(RedactionDriftError, match="canonical duplicate") as caught:
        InMemoryAdapter({1: 1, "01": 0})  # type: ignore[dict-item]

    assert caught.value.code == "primary_ids_malformed"


def test_in_memory_init_refuses_canonical_duplicate_span_member_ids() -> None:
    with pytest.raises(RedactionDriftError, match="duplicate record ids"):
        InMemoryAdapter({1: 0}, span_members={1, "01"})  # type: ignore[arg-type]


@pytest.mark.parametrize("members", ["10", b"10", bytearray(b"10"), {10: True}])
def test_in_memory_refuses_scalar_and_mapping_span_member_collections(
    members: object,
) -> None:
    with pytest.raises(RedactionDriftError, match="not an id collection"):
        InMemoryAdapter({0: 0, 1: 0, 10: 0}, span_members=members)  # type: ignore[arg-type]


def test_in_memory_set_span_members_refuses_canonical_duplicate_ids() -> None:
    adapter = InMemoryAdapter({1: 0})

    with pytest.raises(RedactionDriftError, match="duplicate record ids"):
        adapter.set_span_members({1, "01"})  # type: ignore[arg-type]


def test_in_memory_rebuild_refuses_canonical_duplicate_span_member_ids() -> None:
    adapter = InMemoryAdapter({1: 0})

    with pytest.raises(RedactionDriftError, match="duplicate record ids"):
        adapter.rebuild_derived_layer(span_members={1, "01"})  # type: ignore[arg-type]


def test_in_memory_neutral_record_insert_requires_explicit_rederivation() -> None:
    adapter = InMemoryAdapter({1: 1})
    adapter.rebuild_derived_layer(span_members={1})

    adapter.set_flag(2, 0)

    with pytest.raises(RedactionDriftError, match="record ids changed"):
        assert_adapter_current(adapter)
    with pytest.raises(RedactionDriftError, match="pass the newly derived"):
        adapter.rebuild_derived_layer()

    adapter.rebuild_derived_layer(span_members={1, 2})
    assert_adapter_current(adapter)
    guard = load_guard_from_adapter(adapter)
    assert guard.classify(2, 0) == HIDDEN


@pytest.mark.parametrize("option", ["false", 0, 1, None])
@pytest.mark.parametrize("field", ["available", "hardened_receipt"])
def test_in_memory_boolean_options_require_booleans(field: str, option: object) -> None:
    with pytest.raises(RedactionDriftError, match="must be a boolean"):
        InMemoryAdapter({1: 0}, **{field: option})  # type: ignore[arg-type]


def test_mongo_corrupt_span_member_id_fails_closed() -> None:
    harness = MongoHarness(RECORDS)
    harness.span.create_collection_with(
        harness.mapping.span_member_table,
        [{harness.mapping.span_member_id_column: "abc"}],
    )
    with pytest.raises(RedactionDriftError, match="mongodb"):
        harness.adapter.span_member_ids()


def test_mongo_non_integral_float_span_member_id_fails_closed() -> None:
    harness = MongoHarness(RECORDS)
    harness.span.create_collection_with(
        harness.mapping.span_member_table,
        [{harness.mapping.span_member_id_column: 3.7}],
    )
    with pytest.raises(RedactionDriftError, match="mongodb"):
        harness.adapter.span_member_ids()


def test_mongo_missing_span_member_id_fails_closed() -> None:
    harness = MongoHarness(RECORDS)
    harness.span.create_collection_with(
        harness.mapping.span_member_table,
        [{"wrong_field": 4}],
    )
    with pytest.raises(RedactionDriftError, match="missing required field"):
        harness.adapter.span_member_ids()


def test_mongo_corrupt_flag_fails_closed() -> None:
    harness = MongoHarness(RECORDS)
    harness.primary._collections[harness.mapping.record_table][0][harness.mapping.flag_column] = 2
    with pytest.raises(RedactionDriftError, match="flag must be 0 or 1"):
        harness.adapter.flagged_ids()


def test_redis_corrupt_span_member_id_fails_closed() -> None:
    harness = RedisHarness(RECORDS)
    harness.client.sadd("guard_test:span_members", "abc")
    with pytest.raises(RedactionDriftError, match="redis"):
        harness.adapter.span_member_ids()


def test_redis_counts_rejects_junk_record_count() -> None:
    harness = RedisHarness(RECORDS)
    harness.client.set("guard_test:record_count", "not-a-number")
    with pytest.raises(RedactionDriftError, match="record count"):
        harness.adapter.counts()


def test_redis_counts_missing_count_key_with_flags_refuses() -> None:
    """records: 0 alongside flagged: N is a provably wrong report -- refuse it."""

    harness = RedisHarness(RECORDS)
    harness.client.delete("guard_test:record_count")
    with pytest.raises(RedactionDriftError, match="record.count"):
        harness.adapter.counts()


def test_redis_counts_missing_count_key_without_flags_refuses() -> None:
    harness = RedisHarness({})
    harness.client.delete("guard_test:record_count")
    with pytest.raises(RedactionDriftError, match="record.count"):
        harness.adapter.counts()


def test_redis_counts_rejects_negative_record_count() -> None:
    harness = RedisHarness(RECORDS)
    harness.client.set("guard_test:record_count", "-3")
    with pytest.raises(RedactionDriftError, match="negative"):
        harness.adapter.counts()


def test_redis_counts_rejects_records_below_flagged() -> None:
    """Fewer records than flagged ids is a provably wrong report -- refuse it."""

    harness = RedisHarness(RECORDS)  # 2 flagged
    harness.client.set("guard_test:record_count", "1")
    with pytest.raises(RedactionDriftError, match="record.count"):
        harness.adapter.counts()


def test_dynamodb_corrupt_span_member_id_fails_closed() -> None:
    harness = DynamoHarness(RECORDS)
    harness.span_table.items.append(
        {"layer": "span_member", harness.mapping.span_member_id_column: "abc"}
    )
    with pytest.raises(RedactionDriftError, match="dynamodb"):
        harness.adapter.span_member_ids()


def test_dynamodb_missing_span_member_id_fails_closed() -> None:
    harness = DynamoHarness(RECORDS)
    harness.span_table.items.append({"layer": "span_member", "wrong_field": Decimal(4)})
    with pytest.raises(RedactionDriftError, match="missing required attribute"):
        harness.adapter.span_member_ids()


def test_dynamodb_non_integral_decimal_span_member_id_fails_closed() -> None:
    harness = DynamoHarness(RECORDS)
    harness.span_table.items.append(
        {"layer": "span_member", harness.mapping.span_member_id_column: Decimal("3.5")}
    )
    with pytest.raises(RedactionDriftError, match="dynamodb"):
        harness.adapter.span_member_ids()


def test_dynamodb_integral_decimal_span_member_id_passes() -> None:
    harness = DynamoHarness(RECORDS)
    harness.span_table.items.append(
        {"layer": "span_member", harness.mapping.span_member_id_column: Decimal("3")}
    )
    assert 3 in harness.adapter.span_member_ids()


def test_dynamodb_counts_across_pagination() -> None:
    # Page size 2 over 7 records forces multiple LastEvaluatedKey round trips.
    harness = DynamoHarness(RECORDS)
    assert harness.records_table.page_size == 2
    assert harness.adapter.counts() == {"records": 7, "flagged": 2}


def test_dynamodb_corrupt_flag_fails_closed() -> None:
    harness = DynamoHarness(RECORDS)
    harness.records_table.items[0][harness.mapping.flag_column] = Decimal(2)
    with pytest.raises(RedactionDriftError, match="flag must be 0 or 1"):
        harness.adapter.flagged_ids()


def test_dynamodb_counts_include_boolean_stored_flags() -> None:
    # Both the ID set and counts accept BOOL true through coerce_flag.
    harness = DynamoHarness({1: 0, 2: 1, 3: 0})
    for item in harness.records_table.items:
        if item[harness.mapping.record_id_column] == Decimal(3):
            item[harness.mapping.flag_column] = True
    harness.rebuild()
    assert harness.adapter.flagged_ids() == {2, 3}
    assert harness.adapter.counts() == {"records": 3, "flagged": 2}


def test_dynamodb_counts_include_string_stored_flags() -> None:
    harness = DynamoHarness({1: 0, 2: 1})
    harness.records_table.items[0][harness.mapping.flag_column] = "1"
    assert harness.adapter.counts() == {"records": 2, "flagged": 2}


def test_adapter_status_reports_counts_refusal_instead_of_raising() -> None:
    harness = RedisHarness(RECORDS)
    harness.client.delete("guard_test:record_count")
    report = adapter_status(harness.adapter)
    assert report["layers_in_sync"] is False
    assert report["counts"] is None
    assert "record_count" in report["refusal"]


def test_firestore_corrupt_span_member_id_fails_closed() -> None:
    harness = FirestoreHarness(RECORDS)
    span_docs = harness.client.collection(harness.mapping.span_member_table).docs()
    span_docs["bad"] = {harness.mapping.span_member_id_column: "abc"}
    with pytest.raises(RedactionDriftError, match="firestore"):
        harness.adapter.span_member_ids()


def test_firestore_missing_span_member_id_fails_closed() -> None:
    harness = FirestoreHarness(RECORDS)
    span_docs = harness.client.collection(harness.mapping.span_member_table).docs()
    span_docs["bad"] = {"wrong_field": 4}
    with pytest.raises(RedactionDriftError, match="missing required field"):
        harness.adapter.span_member_ids()


def test_firestore_corrupt_flag_fails_closed() -> None:
    harness = FirestoreHarness(RECORDS)
    docs = harness.client.collection(harness.mapping.record_table).docs()
    docs["r1"][harness.mapping.flag_column] = "not-a-flag"
    with pytest.raises(RedactionDriftError, match="firestore"):
        harness.adapter.flagged_ids()


def test_firestore_missing_flag_fails_closed() -> None:
    harness = FirestoreHarness(RECORDS)
    docs = harness.client.collection(harness.mapping.record_table).docs()
    del docs["r1"][harness.mapping.flag_column]
    with pytest.raises(RedactionDriftError, match="missing required field"):
        harness.adapter.flagged_ids()


def test_firestore_primary_meta_named_record_is_not_skipped() -> None:
    harness = FirestoreHarness({1: 0})
    docs = harness.client.collection(harness.mapping.record_table).docs()
    docs["_span_meta"] = {
        harness.mapping.record_id_column: 8,
        harness.mapping.flag_column: 1,
    }
    assert harness.adapter.flagged_ids() == frozenset({8})
    assert harness.adapter.counts() == {"records": 2, "flagged": 1}


def test_firestore_to_dict_error_fails_closed() -> None:
    harness = FirestoreHarness({1: 0})
    collection = harness.client.collection(harness.mapping.record_table)

    class BrokenSnapshot(FakeFirestoreSnapshot):
        def to_dict(self) -> dict | None:
            raise RuntimeError("decode failed")

    collection.stream = lambda: [BrokenSnapshot("r1", {"record_id": 1, "sensitive": 0})]
    harness.adapter._collection = lambda name: (
        collection if name == harness.mapping.record_table else harness.client.collection(name)
    )
    with pytest.raises(RedactionDriftError, match="firestore"):
        harness.adapter.flagged_ids()


def test_couchbase_corrupt_span_member_id_fails_closed() -> None:
    harness = CouchbaseHarness(RECORDS)
    harness.span_collection.docs["bad"] = {harness.mapping.span_member_id_column: "abc"}
    with pytest.raises(RedactionDriftError, match="couchbase"):
        harness.adapter.span_member_ids()


def test_couchbase_marker_without_id_is_tolerated() -> None:
    """A "document body" scan (no id attached) must still exclude the marker.

    The _span_meta marker carries no member-id field, so it is skipped, not
    refused; a field-less body cannot un-hide a record.  A body that does
    carry the field with a corrupt value still refuses (see the test above).
    """

    records = FakeCouchbaseCollection()
    records.docs = {"r1": {"record_id": 1, "sensitive": 0}}
    spans = FakeCouchbaseCollection()
    spans.docs = {
        "_span_meta": {"state": "ready", "generation": 1},
        "m5": {"record_id": 5},
    }
    mirror = FakeCouchbaseCollection()

    def body_only_scan(collection: FakeCouchbaseCollection) -> list[dict]:
        collection._check()
        return [dict(body) for body in collection.docs.values()]

    adapter = CouchbaseAdapter(records, spans, mirror, scan=body_only_scan, current_reads=True)
    assert adapter.span_member_ids() == frozenset({5})


def test_couchbase_non_marker_without_member_id_refuses() -> None:
    harness = CouchbaseHarness(RECORDS)
    harness.span_collection.docs["broken"] = {"wrong_field": 5}
    with pytest.raises(RedactionDriftError, match="missing required field"):
        harness.adapter.span_member_ids()


def test_couchbase_corrupt_flag_fails_closed() -> None:
    harness = CouchbaseHarness(RECORDS)
    harness.records_collection.docs["r1"][harness.mapping.flag_column] = 3.7
    with pytest.raises(RedactionDriftError, match="couchbase"):
        harness.adapter.flagged_ids()


def test_couchbase_missing_flag_fails_closed() -> None:
    harness = CouchbaseHarness(RECORDS)
    del harness.records_collection.docs["r1"][harness.mapping.flag_column]
    with pytest.raises(RedactionDriftError, match="missing required field"):
        harness.adapter.flagged_ids()


def test_couchbase_refuses_a_corrupt_id_on_a_non_flagged_mirror_row() -> None:
    harness = CouchbaseHarness(RECORDS)
    mirror_docs = harness.mirror_collection.docs
    key = next(key for key in mirror_docs if key != "_span_meta")
    mirror_docs[key][harness.mapping.mirror_reason_column] = harness.mapping.reason_span
    mirror_docs[key][harness.mapping.mirror_id_column] = "not-an-id"

    with pytest.raises(RedactionDriftError, match="couchbase"):
        harness.adapter.mirror_flagged_ids()


def test_redis_receipt_fields_use_bracketed_single_key_reads() -> None:
    class TrackingRedis(FakeRedisClient):
        def __init__(self) -> None:
            super().__init__()
            self.get_calls: list[str] = []

        def get(self, key: str) -> bytes | None:
            self.get_calls.append(key)
            return super().get(key)

        def mget(self, keys: tuple[str, ...]) -> list[bytes | None]:
            raise AssertionError("receipt reads must not use MGET")

    primary = FakeRedisClient()
    receipt = TrackingRedis()
    metadata = receipt_meta(3, {1, 2})
    for field, value in metadata.items():
        receipt.set(f"guard_test:receipt_{field}", value)
    adapter = RedisAdapter(
        primary,
        prefix="guard_test",
        receipt_client=receipt,
        current_reads=True,
    )

    assert adapter.span_receipt() == LayerReceipt.from_members({1, 2})
    assert receipt.get_calls == [
        "guard_test:receipt_state",
        "guard_test:receipt_generation",
        "guard_test:receipt_member_count",
        "guard_test:receipt_member_digest",
        "guard_test:receipt_member_digest",
        "guard_test:receipt_member_count",
        "guard_test:receipt_generation",
        "guard_test:receipt_state",
    ]


def test_redis_receipt_read_refuses_a_generation_change() -> None:
    class ChangingRedis(FakeRedisClient):
        changed = False

        def get(self, key: str) -> bytes | None:
            value = super().get(key)
            if key == "guard_test:receipt_member_count" and not self.changed:
                self.changed = True
                self.set("guard_test:receipt_generation", 4)
            return value

    primary = FakeRedisClient()
    receipt = ChangingRedis()
    metadata = receipt_meta(3, {1, 2})
    for field, value in metadata.items():
        receipt.set(f"guard_test:receipt_{field}", value)
    adapter = RedisAdapter(
        primary,
        prefix="guard_test",
        receipt_client=receipt,
        current_reads=True,
    )

    with pytest.raises(RedactionDriftError, match="changed while it was read"):
        adapter.span_receipt()


def test_redis_receipt_read_refuses_a_non_string_value() -> None:
    harness = RedisHarness(RECORDS)
    harness.receipt_client._strings["guard_test:receipt_state"] = object()  # type: ignore[assignment]

    with pytest.raises(RedactionDriftError, match="cannot be decoded"):
        harness.adapter.span_receipt()


def test_redis_refuses_non_string_driver_values() -> None:
    harness = RedisHarness(RECORDS)
    harness.client._sets["guard_test:span_members"].add(7)  # type: ignore[arg-type]

    with pytest.raises(RedactionDriftError, match="cannot be decoded"):
        harness.adapter.span_member_ids()


def test_adapter_id_collection_sanitizes_runtime_iterator_failures() -> None:
    from jaenys.adapters.protocol import _canonical_id_collection

    class BrokenIds:
        def __iter__(self):
            raise RuntimeError("stored-record-content")

    with pytest.raises(RedactionDriftError) as raised:
        _canonical_id_collection(
            BrokenIds(),
            origin="test-store",
            location="members",
        )

    assert "stored-record-content" not in str(raised.value)
    assert raised.value.__cause__ is None


@pytest.mark.parametrize(
    "factory",
    [
        lambda: MongoDBAdapter(
            FakeMongoDatabase(),
            mapping=None,  # type: ignore[arg-type]
            current_reads=True,
        ),
        lambda: DynamoDBAdapter(
            FakeDynamoTable(),
            FakeDynamoTable(),
            mapping=None,  # type: ignore[arg-type]
            meta_key={"layer": "meta", "entry_key": "meta"},
        ),
        lambda: CouchbaseAdapter(
            FakeCouchbaseCollection(),
            FakeCouchbaseCollection(),
            FakeCouchbaseCollection(),
            scan=fake_couchbase_scan,
            mapping=None,  # type: ignore[arg-type]
            current_reads=True,
        ),
        lambda: FirestoreAdapter(
            FakeFirestoreClient(),
            mapping=None,  # type: ignore[arg-type]
        ),
    ],
)
def test_document_adapter_invalid_mapping_refuses_cleanly(factory: Callable[[], object]) -> None:
    with pytest.raises(RedactionDriftError, match="SchemaMapping"):
        factory()


@pytest.mark.parametrize(
    "factory",
    [
        lambda: MongoDBAdapter(
            FakeMongoDatabase(),
            name=None,  # type: ignore[arg-type]
            current_reads=True,
        ),
        lambda: RedisAdapter(
            FakeRedisClient(),
            name=None,  # type: ignore[arg-type]
            current_reads=True,
        ),
    ],
)
def test_adapter_invalid_name_refuses_cleanly(factory: Callable[[], object]) -> None:
    with pytest.raises(RedactionDriftError, match="name must be"):
        factory()
