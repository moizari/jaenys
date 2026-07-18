"""PostgreSQL integration tests (optional; auto-skipped without a server).

Set ``JAENYS_PG_DSN`` to a DSN with DDL rights, e.g. after::

    docker run --rm -e POSTGRES_PASSWORD=pw -p 5432:5432 postgres:16
    export JAENYS_PG_DSN="postgresql://postgres:pw@localhost:5432/postgres"

Each test creates uniquely named schemas and drops them afterwards.
"""

from __future__ import annotations

import os
import uuid
from typing import Any, Iterator

import pytest

from jaenys import SchemaMapping, RedactionDriftError, span_member_digest
from jaenys.sql import (
    POSTGRESQL,
    dialect_for,
    guard_for_connection,
    materialized_filter_visible_ids,
    sql_read_snapshot,
)

DSN = os.environ.get("JAENYS_PG_DSN")

pytestmark = pytest.mark.skipif(
    not DSN, reason="JAENYS_PG_DSN not set; skipping PostgreSQL integration tests"
)


def _connect(*, autocommit: bool = True) -> Any:
    try:
        import psycopg
    except ImportError:
        psycopg = None
    if psycopg is not None:
        try:
            conn = psycopg.connect(DSN)
            conn.autocommit = autocommit
            return conn
        except Exception:
            pytest.fail("PostgreSQL integration connection failed", pytrace=False)
    try:
        import psycopg2
    except ImportError:
        pytest.fail("PostgreSQL integration driver is not installed", pytrace=False)
    try:
        conn = psycopg2.connect(DSN)
        conn.autocommit = autocommit
        return conn
    except Exception:
        pytest.fail("PostgreSQL integration connection failed", pytrace=False)


@pytest.fixture()
def pg(request: pytest.FixtureRequest) -> Iterator[tuple[Any, str, str]]:
    """(connection, primary_schema, span_schema) with tables built and seeded.

    8 records: id 2 standalone flagged; ids 5-7 a span; mirror fresh.
    """

    conn = _connect()
    suffix = uuid.uuid4().hex[:10]
    primary_schema = f"guard_primary_{suffix}"
    span_schema = f"guard_span_{suffix}"
    try:
        cursor = conn.cursor()
        cursor.execute(f"CREATE SCHEMA {primary_schema}")
        cursor.execute(f"CREATE SCHEMA {span_schema}")
        cursor.execute(f"SET search_path TO {primary_schema}")
        cursor.execute(
            "CREATE TABLE records ("
            "record_id INTEGER PRIMARY KEY,"
            "body TEXT NOT NULL,"
            "sensitive INTEGER NOT NULL DEFAULT 0)"
        )
        for record_id in range(1, 9):
            cursor.execute(
                "INSERT INTO records VALUES (%s, %s, %s)",
                (record_id, f"synthetic line {record_id}", 1 if record_id == 2 else 0),
            )
        cursor.execute(
            "CREATE TABLE span_store_meta ("
            "layer TEXT PRIMARY KEY,"
            "member_count INTEGER NOT NULL,"
            "member_digest TEXT NOT NULL,"
            "derived_at TEXT NOT NULL)"
        )
        cursor.execute(
            "INSERT INTO span_store_meta VALUES (%s, %s, %s, %s)",
            ("span", 3, span_member_digest({5, 6, 7}), "2026-01-01T00:00:00+00:00"),
        )
        cursor.execute(
            f"CREATE TABLE {span_schema}.span_members ("
            "span_id INTEGER NOT NULL,"
            "record_id INTEGER NOT NULL,"
            "position INTEGER NOT NULL,"
            "PRIMARY KEY (span_id, record_id))"
        )
        for position, record_id in enumerate((5, 6, 7), start=1):
            cursor.execute(
                f"INSERT INTO {span_schema}.span_members VALUES (1, %s, %s)",
                (record_id, position),
            )
        cursor.execute(
            f"CREATE TABLE {span_schema}.sensitive_records ("
            "record_id INTEGER NOT NULL,"
            "copy_reason TEXT NOT NULL,"
            "source_flag INTEGER NOT NULL DEFAULT 1)"
        )
        cursor.execute(f"INSERT INTO {span_schema}.sensitive_records VALUES (2, 'flagged', 1)")
        for record_id in (5, 6, 7):
            cursor.execute(
                f"INSERT INTO {span_schema}.sensitive_records VALUES (%s, 'span', 1)",
                (record_id,),
            )
        cursor.close()
    except Exception:
        try:
            cleanup = conn.cursor()
            cleanup.execute(f"DROP SCHEMA IF EXISTS {primary_schema} CASCADE")
            cleanup.execute(f"DROP SCHEMA IF EXISTS {span_schema} CASCADE")
            cleanup.close()
        except Exception:
            pass
        conn.close()
        pytest.fail("PostgreSQL integration setup failed", pytrace=False)
    try:
        yield conn, primary_schema, span_schema
    finally:
        cleanup_failed = False
        try:
            cursor = conn.cursor()
            cursor.execute(f"DROP SCHEMA IF EXISTS {primary_schema} CASCADE")
            cursor.execute(f"DROP SCHEMA IF EXISTS {span_schema} CASCADE")
            cursor.close()
        except Exception:
            cleanup_failed = True
        finally:
            conn.close()
        if cleanup_failed:
            pytest.fail("PostgreSQL integration cleanup failed", pytrace=False)


def test_snapshot_sets_repeatable_read_on_default_connection() -> None:
    conn = _connect(autocommit=False)
    try:
        with sql_read_snapshot(conn, dialect=POSTGRESQL):
            cursor = conn.cursor()
            try:
                cursor.execute("SHOW transaction_isolation")
                isolation = cursor.fetchone()[0]
                cursor.execute("SHOW transaction_read_only")
                read_only = cursor.fetchone()[0]
            finally:
                cursor.close()
        assert isolation == "repeatable read"
        assert read_only == "on"
    finally:
        conn.close()


def test_dialect_autodetected_from_live_connection(pg: tuple[Any, str, str]) -> None:
    conn, _, _ = pg
    assert dialect_for(conn) is POSTGRESQL


def test_anti_join_chokepoint_three_states(pg: tuple[Any, str, str]) -> None:
    conn, primary_schema, span_schema = pg
    mapping = SchemaMapping(
        primary_namespace=primary_schema,
        span_namespace=span_schema,
    )
    with sql_read_snapshot(conn, dialect=POSTGRESQL) as snapshot:
        guard = guard_for_connection(
            conn,
            mapping=mapping,
            dialect=POSTGRESQL,
            snapshot=snapshot,
        )

        predicate = guard.predicate("r", include_blur=True)
        deliverable = predicate.fetchall(
            'SELECT r."record_id", r."sensitive" '
            "FROM {primary} r "
            'WHERE {predicate} ORDER BY r."record_id"'
        )
        assert [row[0] for row in deliverable] == [1, 2, 3, 4, 8]
        assert [row[0] for row in deliverable if row[1] == 1] == [2]

        strict = guard.predicate("r")
        count = strict.fetchall("SELECT COUNT(*) FROM {primary} r WHERE {predicate}")[0][0]
        assert count == 4


def test_flag_edit_without_rebuild_refuses(pg: tuple[Any, str, str]) -> None:
    conn, primary_schema, span_schema = pg
    mapping = SchemaMapping(
        primary_namespace=primary_schema,
        span_namespace=span_schema,
    )
    cursor = conn.cursor()
    cursor.execute("UPDATE records SET sensitive = 1 WHERE record_id = 1")

    with pytest.raises(RedactionDriftError):
        with sql_read_snapshot(conn, dialect=POSTGRESQL) as snapshot:
            guard_for_connection(
                conn,
                mapping=mapping,
                dialect=POSTGRESQL,
                snapshot=snapshot,
            )

    # Restoring the mirror restores service.
    cursor.execute(f"INSERT INTO {span_schema}.sensitive_records VALUES (1, 'flagged', 1)")
    with sql_read_snapshot(conn, dialect=POSTGRESQL) as snapshot:
        guard = guard_for_connection(
            conn,
            mapping=mapping,
            dialect=POSTGRESQL,
            snapshot=snapshot,
        )
        assert guard.span_layer_ready is True


def test_temporary_tables_cannot_replace_the_verified_primary(
    pg: tuple[Any, str, str],
) -> None:
    conn, primary_schema, span_schema = pg
    cursor = conn.cursor()
    cursor.execute(f"CREATE TEMP TABLE records AS TABLE {primary_schema}.records")
    cursor.execute(f"CREATE TEMP TABLE span_store_meta AS TABLE {primary_schema}.span_store_meta")
    cursor.execute(f"UPDATE {primary_schema}.records SET sensitive = 1 WHERE record_id = 1")
    cursor.close()

    mapping = SchemaMapping(
        primary_namespace=primary_schema,
        span_namespace=span_schema,
    )
    with pytest.raises(RedactionDriftError):
        with sql_read_snapshot(conn, dialect=POSTGRESQL) as snapshot:
            guard_for_connection(
                conn,
                mapping=mapping,
                dialect=POSTGRESQL,
                snapshot=snapshot,
            )


def test_drift_witness_rejects_lost_members_with_no_live_flags(
    pg: tuple[Any, str, str],
) -> None:
    conn, primary_schema, span_schema = pg
    mapping = SchemaMapping(
        primary_namespace=primary_schema,
        span_namespace=span_schema,
    )
    cursor = conn.cursor()
    cursor.execute("UPDATE records SET sensitive = 0")
    cursor.execute(f"DELETE FROM {span_schema}.sensitive_records WHERE copy_reason = 'flagged'")
    cursor.execute(f"DELETE FROM {span_schema}.span_members WHERE record_id = 7")
    cursor.execute(
        f"DELETE FROM {span_schema}.sensitive_records WHERE copy_reason = 'span' AND record_id = 7"
    )
    cursor.close()

    with pytest.raises(RedactionDriftError) as caught:
        with sql_read_snapshot(conn, dialect=POSTGRESQL) as snapshot:
            guard_for_connection(
                conn,
                mapping=mapping,
                dialect=POSTGRESQL,
                snapshot=snapshot,
            )
    assert caught.value.code == "witness_mismatch"


def test_two_connection_materialized_path(pg: tuple[Any, str, str]) -> None:
    """The cross-store topology reads one fresh snapshot pair per call."""

    conn, primary_schema, span_schema = pg
    mapping = SchemaMapping(
        primary_namespace=primary_schema,
        span_namespace=span_schema,
    )
    span_conn = _connect()
    try:
        span_cursor = span_conn.cursor()
        span_cursor.execute(f"SET search_path TO {span_schema}")
        span_cursor.close()
        assert materialized_filter_visible_ids(
            conn,
            span_conn,
            list(range(1, 9)),
            mapping=mapping,
            primary_dialect=POSTGRESQL,
            span_dialect=POSTGRESQL,
            origin="pg-span-schema",
        ) == [1, 3, 4, 8]

        cursor = conn.cursor()
        cursor.execute("UPDATE records SET sensitive = 1 WHERE record_id = 8")
        cursor.close()
        with pytest.raises(RedactionDriftError):
            materialized_filter_visible_ids(
                conn,
                span_conn,
                list(range(1, 9)),
                mapping=mapping,
                primary_dialect=POSTGRESQL,
                span_dialect=POSTGRESQL,
                origin="pg-span-schema",
            )
    finally:
        span_conn.close()
