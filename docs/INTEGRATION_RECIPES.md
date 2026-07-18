# Integration recipes

These recipes put Jaenys at one data-access chokepoint. They keep the
application available on a refusal while withholding normal output until the
derivation is rebuilt.

## First integration checklist

1. Put every page, search, and export behind one repository or service method.
2. Add the guard predicate or filtered-row step inside that method.
3. Catch `RedactionDriftError` at the HTTP boundary and return 503.
4. Rebuild both layers after every detection, policy, or source-order change.
5. Run `jaenys inspect --primary-db ... --span-db ...` in deployment checks.
6. Use `sqlite.rebuild_layers` for SQLite rather than separate writer calls.
7. Keep every raw store client private to the repository layer.

## FastAPI

```python
import sqlite3
from contextlib import closing

from fastapi import FastAPI, HTTPException
from jaenys import RedactionDriftError
from jaenys.sql import sqlite

app = FastAPI()


def load_records(primary_path: str, span_path: str) -> list[dict]:
    with closing(sqlite.open_readonly(primary_path)) as conn:
        conn.row_factory = sqlite3.Row  # open_readonly returns tuple rows by default
        with sqlite.guarded_read(conn, span_path) as guard:
            predicate = guard.predicate("r", include_blur=False)
            rows = predicate.fetchall(
                "SELECT r.* FROM {primary} r "
                "WHERE {predicate} ORDER BY r.record_id"
            )
    return [dict(row) for row in rows]


@app.get("/records")
def records() -> list[dict]:
    try:
        return load_records("primary.db", "span.db")
    except RedactionDriftError:
        raise HTTPException(
            status_code=503,
            detail="content temporarily unavailable",
        ) from None
```

## Flask service layer

Keep framework code thin. A shared service returns data or raises; the route
only translates a refusal into 503.

```python
from flask import jsonify
from jaenys import RedactionDriftError


def record_page():
    try:
        return jsonify(load_records(PRIMARY_DB, SPAN_DB))
    except RedactionDriftError:
        return {"error": "content temporarily unavailable"}, 503
```

## Django service layer

```python
from django.http import JsonResponse
from jaenys import RedactionDriftError


def record_page(request):
    try:
        rows = load_records(PRIMARY_DB, SPAN_DB)
    except RedactionDriftError:
        return JsonResponse({"error": "content temporarily unavailable"}, status=503)
    return JsonResponse(rows, safe=False)
```

Do not catch the error in the repository and retry an unguarded query.
These handlers use `include_blur=False`, so neither HIDDEN nor BLUR content is
returned. If a product needs BLUR rows, replace their sensitive fields inside
the repository method before returning them. A boolean marker alone does not
redact the raw value.

## SQLAlchemy with PostgreSQL

Use the same connection for the transaction, guard, and query. Driver-level
execution preserves Jaenys's parameterized predicate. Execute through a cursor
from the raw connection: psycopg2 connections have no `execute` method, so a
cursor is the form that works on both psycopg2 and psycopg 3. Both drivers
can run with autocommit enabled or disabled. Let `sql_read_snapshot` choose
the correct transaction statement from the connection's current mode.

```python
from jaenys import SchemaMapping
from jaenys.sql import POSTGRESQL, guard_for_connection, sql_read_snapshot


with engine.connect() as connection:
    raw = connection.connection.driver_connection
    with sql_read_snapshot(
        raw,
        dialect=POSTGRESQL,
    ) as snapshot:
        guard = guard_for_connection(
            raw,
            mapping=SchemaMapping(
                primary_namespace="app",
                span_namespace="redaction_span",
            ),
            dialect=POSTGRESQL,
            snapshot=snapshot,
        )
        predicate = guard.predicate("r", include_blur=False)
        result = predicate.fetchall(
            "SELECT r.* FROM {primary} r "
            "WHERE {predicate} ORDER BY r.record_id"
        )
```

For MySQL, begin a consistent read transaction appropriate for the deployment.
Every mapped record, witness, and detected span table must use InnoDB. The
guard checks `information_schema.tables` and refuses other storage engines
because MySQL consistent snapshots do not cover them.
For SQL Server, the helper switches the guarded transaction to `SERIALIZABLE`
and restores the connection's prior isolation level afterward. The critical
rule is unchanged: freshness verification and the served query must share one
guarded transaction. The bound predicate rechecks the layers before and after
the query, so a relevant write on that connection refuses. A `BIT` sensitivity
column is supported; drivers that return its values as `False` and `True`
still satisfy the binary flag domain.

Route every guarded SQL connection to authoritative data or a synchronously
current replica. An asynchronous primary and span replica can agree on the
same old generation, so transaction stability alone does not prove that pair
is current.

## PostgreSQL namespaced span layer

Place the primary and span tables in schemas the connection can read. Set
`SchemaMapping(primary_namespace="app",
span_namespace="redaction_span")` so verification and anti-joins use fixed
relations. Non-SQLite SQL readers refuse if either namespace is omitted.
Grant the application role `SELECT` only on the required tables, and expose
no raw repository bypass.

## Adapter publish generations

A ready adapter layer needs one coherent read of the live flags, members,
mirror, counts, and independently persisted receipt. Implement
`verification_state()` as the read chokepoint:

```python
from jaenys import LayerReceipt, RedactionDriftError


def verification_state(self):
    primary_before = self.read_primary_ready_metadata()
    span_before = self.read_span_ready_metadata()
    if primary_before["state"] != "ready" or span_before["state"] != "ready":
        raise RedactionDriftError("adapter generation is not ready")
    generation = primary_before["generation"]
    if span_before["generation"] != generation:
        raise RedactionDriftError("adapter generations do not match")

    record_ids = self.read_record_ids()
    flagged = self.read_flagged_ids()
    members = self.read_span_member_ids()
    mirror = self.read_mirror_flagged_ids()
    receipt_data = self.read_primary_receipt()
    counts = self.read_counts()

    primary_after = self.read_primary_ready_metadata()
    span_after = self.read_span_ready_metadata()
    if primary_after != primary_before or span_after != span_before:
        raise RedactionDriftError("adapter generation changed during verification")
    if receipt_data["generation"] != generation:
        raise RedactionDriftError("adapter receipt generation does not match")

    return {
        "record_ids": record_ids,
        "span_member_ids": members,
        "flagged_ids": flagged,
        "mirror_flagged_ids": mirror,
        "span_receipt": LayerReceipt(
            receipt_data["member_count"], receipt_data["member_digest"]
        ),
        "counts": counts,
    }
```

The method names above are placeholders for the client's transactional or
conditional reads. Use a database snapshot where the backend supports one.
Otherwise, compare ready metadata before and after the data reads as shown.
The primary receipt must live outside the span collection or keyspace, so
losing the span store cannot also erase the evidence that members existed.

Publish a new generation in this order:

1. Mark the next generation as `building` in primary and span metadata.
2. Write the live flags, span members, and complete flag mirror for that generation.
3. Write the primary-side receipt with the member count, digest, and generation.
4. Mark the span metadata ready for that generation.
5. Mark the primary metadata ready for the same generation.

Readers refuse while either marker is building, when the generations differ,
or when a marker changes during the read. Do not leave old ready markers in
place while replacing members or the mirror. A mirrorless or receiptless
layer is incomplete and refuses by default.

## Pagination, search, and export

Apply the guard predicate before `ORDER BY`, `LIMIT`, cursor pagination, search
ranking, and export selection. A result count, next-page token, or export
generated from an unguarded query can disclose the existence of hidden rows.
