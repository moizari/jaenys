"""SQL-backend fail-closed drift matrix on the SQLite reference engine.

Every path where the two sensitivity layers cannot be proven equal must
refuse to serve -- for both the materialized (two-store) guard and the
single-connection anti-join guard.
"""

from __future__ import annotations

import dataclasses
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

import jaenys.sql.guard as sql_guard
from jaenys import RedactionDriftError, verify_guard_current
from jaenys.derivation import DerivationSourceSnapshot, DerivedLayers, Session
from jaenys.sql import (
    MSSQL,
    MYSQL,
    SQLITE,
    SqlReadSnapshot,
    assert_guard_current,
    filter_visible_ids,
    load_guard,
    materialized_filter_visible_ids,
    sql_read_snapshot,
    sqlite,
)
from tests.conftest import build_primary_db, create_mirror_table, create_span_member_table


# -- materialized guard (two stores, verified in Python) ---------------------


def test_clean_sync_serves(store_pair: tuple[Path, Path]) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1, 0, 0])
    create_span_member_table(span, [ids[2], ids[3]])
    create_mirror_table(span, flagged_ids=[ids[1]], span_ids=[ids[2], ids[3]])
    guard = sqlite.load_guard(span)
    with closing(sqlite.open_readonly(primary)) as conn:
        assert_guard_current(conn, guard)  # must not raise


def test_sqlite_path_guard_reads_each_span_state_inside_a_snapshot(
    store_pair: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1, 0])
    create_span_member_table(span, [ids[2]])
    create_mirror_table(span, flagged_ids=[ids[1]], span_ids=[ids[2]])
    observed_transaction_states: list[bool] = []
    original_span_sources = sqlite.span_sources

    def checked_span_sources(conn, **kwargs):
        observed_transaction_states.append(conn.in_transaction)
        return original_span_sources(conn, **kwargs)

    monkeypatch.setattr(sqlite, "span_sources", checked_span_sources)
    guard = sqlite.load_guard(span)
    with closing(sqlite.open_readonly(primary)) as conn:
        assert_guard_current(conn, guard)

    assert observed_transaction_states == [True, True]


def test_flag_added_without_rebuild_refuses(store_pair: tuple[Path, Path]) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1, 0])
    create_span_member_table(span, [ids[1]])
    create_mirror_table(span, flagged_ids=[ids[1]])
    guard = sqlite.load_guard(span)
    with closing(sqlite3.connect(primary)) as conn:
        conn.execute("UPDATE records SET sensitive = 1 WHERE record_id = ?", (ids[0],))
        conn.commit()
    with closing(sqlite.open_readonly(primary)) as conn:
        with pytest.raises(RedactionDriftError, match="stale"):
            assert_guard_current(conn, guard)


def test_flag_cleared_without_rebuild_refuses(store_pair: tuple[Path, Path]) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1])
    create_span_member_table(span, [ids[1]])
    create_mirror_table(span, flagged_ids=[ids[1]])
    guard = sqlite.load_guard(span)
    with closing(sqlite3.connect(primary)) as conn:
        conn.execute("UPDATE records SET sensitive = 0 WHERE record_id = ?", (ids[1],))
        conn.commit()
    with closing(sqlite.open_readonly(primary)) as conn:
        with pytest.raises(RedactionDriftError, match="stale"):
            assert_guard_current(conn, guard)


def test_placeholder_span_store_with_flags_refuses(store_pair: tuple[Path, Path]) -> None:
    primary, span = store_pair  # span stays a 0-byte placeholder
    build_primary_db(primary, [0, 1])
    guard = sqlite.load_guard(span)
    assert guard.span_layer_ready is False
    with closing(sqlite.open_readonly(primary)) as conn:
        with pytest.raises(RedactionDriftError, match="unavailable"):
            assert_guard_current(conn, guard)


def test_placeholder_span_store_without_flags_refuses(store_pair: tuple[Path, Path]) -> None:
    primary, span = store_pair
    build_primary_db(primary, [0, 0, 0])
    guard = sqlite.load_guard(span)
    with closing(sqlite.open_readonly(primary)) as conn:
        with pytest.raises(RedactionDriftError) as caught:
            assert_guard_current(conn, guard)
    assert caught.value.code == "span_layer_unavailable"


def test_ready_span_store_with_no_span_tables_refuses_when_flagged(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    build_primary_db(primary, [1])
    with closing(sqlite3.connect(span)) as conn:
        conn.execute("CREATE TABLE unrelated (x INTEGER)")
        conn.commit()
    with pytest.raises(RedactionDriftError, match="mirror"):
        sqlite.load_guard(span)


def test_unreadable_span_store_refuses(store_pair: tuple[Path, Path]) -> None:
    primary, span = store_pair
    build_primary_db(primary, [0, 1])
    span.write_bytes(b"this is not a database file, but it is not empty either")
    with pytest.raises(RedactionDriftError, match="unreadable"):
        sqlite.load_guard(span)


def test_span_store_corrupted_after_load_refuses(store_pair: tuple[Path, Path]) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1])
    create_span_member_table(span, [ids[1]])
    create_mirror_table(span, flagged_ids=[ids[1]])
    guard = sqlite.load_guard(span)
    span.write_bytes(b"corrupted after load")  # freshness re-check must see this
    with closing(sqlite.open_readonly(primary)) as conn:
        with pytest.raises(RedactionDriftError, match="unreadable"):
            assert_guard_current(conn, guard)


def test_membership_change_after_load_refuses(store_pair: tuple[Path, Path]) -> None:
    """A span re-derivation pulls a new neutral record into a span, flags untouched.

    The mirror only witnesses the FLAG layer, so this drift is invisible to
    the mirror comparison -- the membership re-read must catch it, and the
    guard must refuse rather than silently adopt the new set.
    """

    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1, 0, 0])
    create_span_member_table(span, [ids[2]])
    create_mirror_table(span, flagged_ids=[ids[1]])
    guard = sqlite.load_guard(span)
    with closing(sqlite.open_readonly(primary)) as conn:
        assert_guard_current(conn, guard)  # in sync at load

    with closing(sqlite3.connect(span)) as grow:
        grow.execute("INSERT INTO span_members VALUES (1, ?, 2)", (ids[3],))
        grow.commit()

    with closing(sqlite.open_readonly(primary)) as conn:
        with pytest.raises(RedactionDriftError, match="membership .* changed"):
            assert_guard_current(conn, guard)
    # Reloading the guard adopts the new membership and restores service.
    create_mirror_table(span)
    reloaded = sqlite.load_guard(span)
    with closing(sqlite.open_readonly(primary)) as conn:
        assert_guard_current(conn, reloaded)


def test_filter_visible_ids_refuses_on_membership_drift(store_pair: tuple[Path, Path]) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1, 0, 0])
    create_span_member_table(span, [ids[2]])
    create_mirror_table(span, flagged_ids=[ids[1]])
    guard = sqlite.load_guard(span)
    with closing(sqlite.open_readonly(primary)) as conn:
        assert filter_visible_ids(conn, ids, guard=guard) == [ids[0], ids[3]]

    with closing(sqlite3.connect(span)) as grow:
        grow.execute("INSERT INTO span_members VALUES (1, ?, 2)", (ids[3],))
        grow.commit()

    with closing(sqlite.open_readonly(primary)) as conn:
        with pytest.raises(RedactionDriftError, match="membership .* changed"):
            filter_visible_ids(conn, ids, guard=guard)
    create_mirror_table(span)
    reloaded = sqlite.load_guard(span)
    with closing(sqlite.open_readonly(primary)) as conn:
        assert filter_visible_ids(conn, ids, guard=reloaded) == [ids[0]]


def test_span_only_store_refuses_without_a_freshness_mirror(
    store_pair: tuple[Path, Path],
) -> None:

    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1, 0])
    create_span_member_table(span, [ids[2]])
    with pytest.raises(RedactionDriftError, match="mirror"):
        sqlite.load_guard(span)


def test_mirror_without_flag_column_refuses(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1])
    create_mirror_table(span, span_ids=[ids[0]], modern=False)
    with pytest.raises(RedactionDriftError, match="mirror"):
        sqlite.load_guard(span)


def test_mirror_span_row_with_invalid_source_flag_refuses(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 0])
    create_span_member_table(span, [ids[1]])
    create_mirror_table(span, span_ids=[ids[1]])
    with closing(sqlite3.connect(span)) as conn:
        conn.execute("UPDATE sensitive_records SET source_flag = 2 WHERE copy_reason = 'span'")
        conn.commit()

    with pytest.raises(RedactionDriftError, match="flag must be 0 or 1"):
        sqlite.load_guard(span)


# -- single-connection (attached) guard ---------------------------------------


def test_attached_clean_sync_serves(store_pair: tuple[Path, Path]) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1, 0, 1, 0])
    create_span_member_table(span, [ids[2], ids[3]])
    create_mirror_table(span, flagged_ids=[ids[1], ids[3]], span_ids=[ids[2], ids[3]])
    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            predicate = guard.predicate("r")
            rows = predicate.fetchall(
                "SELECT r.record_id FROM {primary} r WHERE {predicate} ORDER BY r.record_id"
            )
    # 2nd and 4th are flagged; 3rd and 4th are in-span.  Only clean,
    # out-of-span rows remain visible on normal surfaces.
    assert [row[0] for row in rows] == [ids[0], ids[4]]


def test_attached_guard_rechecks_flags_after_same_transaction_write(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [1, 0])
    create_span_member_table(span, [])
    create_mirror_table(span, flagged_ids=[ids[0]])

    with closing(sqlite3.connect(f"{primary.resolve().as_uri()}?mode=rw", uri=True)) as conn:
        with sqlite.guarded_read(conn, span) as guard:
            predicate = guard.predicate("r")
            conn.execute(
                "UPDATE records SET sensitive = 0 WHERE record_id = ?",
                (ids[0],),
            )
            with pytest.raises(RedactionDriftError, match="stale"):
                predicate.fetchall(
                    "SELECT r.record_id FROM {primary} r WHERE {predicate} ORDER BY r.record_id"
                )


def test_namespaced_guard_rechecks_flags_after_same_transaction_write(
    tmp_path: Path,
) -> None:
    database = tmp_path / "primary.db"
    ids = build_primary_db(database, [1, 0])
    create_span_member_table(database, [])
    create_mirror_table(database, flagged_ids=[ids[0]])

    with closing(sqlite3.connect(database)) as conn:
        with sql_read_snapshot(conn, dialect=SQLITE) as snapshot:
            guard = sql_guard.guard_for_connection(
                conn,
                dialect=SQLITE,
                namespace=None,
                snapshot=snapshot,
            )
            predicate = guard.predicate("r")
            conn.execute(
                "UPDATE records SET sensitive = 0 WHERE record_id = ?",
                (ids[0],),
            )
            with pytest.raises(RedactionDriftError, match="stale"):
                predicate.fetchall(
                    "SELECT r.record_id FROM {primary} r WHERE {predicate} ORDER BY r.record_id"
                )


def test_attached_stale_mirror_refuses(store_pair: tuple[Path, Path]) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1, 1])
    create_span_member_table(span, [ids[1]])
    create_mirror_table(span, flagged_ids=[ids[1]])  # missing ids[2]
    with closing(sqlite.open_readonly(primary)) as conn:
        with pytest.raises(RedactionDriftError, match="stale"):
            with sqlite.attached_guard(conn, span):
                pass


def test_attached_orphan_mirror_row_refuses(store_pair: tuple[Path, Path]) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1])
    create_span_member_table(span, [ids[1]])
    create_mirror_table(span, flagged_ids=[ids[1], 9999])  # 9999 not live-flagged
    with closing(sqlite.open_readonly(primary)) as conn:
        with pytest.raises(RedactionDriftError, match="stale"):
            with sqlite.attached_guard(conn, span):
                pass


def test_attached_witness_digest_mismatch_refuses_even_with_same_count(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 0, 0, 0, 0, 0, 0])
    with closing(sqlite3.connect(primary)) as conn:
        conn.row_factory = sqlite3.Row
        source_rows = conn.execute(
            "SELECT record_id, body, sensitive FROM records ORDER BY record_id"
        ).fetchall()
    source_snapshot = DerivationSourceSnapshot.from_rows(
        source_rows,
        id_key="record_id",
        text_key="body",
        flag_key="sensitive",
    )
    recorded = DerivedLayers(
        flagged_ids=frozenset(),
        sessions=(Session(tuple(ids[1:4]), "end_of_data"),),
        source_record_ids=frozenset(ids),
        source_snapshot=source_snapshot,
    )
    actual = DerivedLayers(
        flagged_ids=frozenset(),
        sessions=(Session(tuple(ids[4:7]), "end_of_data"),),
        source_record_ids=frozenset(ids),
    )
    sqlite.write_flags(primary, recorded)
    sqlite.write_span_layer(span, actual)

    with closing(sqlite.open_readonly(primary)) as conn:
        with pytest.raises(RedactionDriftError, match="does not match"):
            with sqlite.attached_guard(conn, span):
                pass


def test_attached_placeholder_span_store_with_flags_refuses(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    build_primary_db(primary, [1])
    with closing(sqlite.open_readonly(primary)) as conn:
        with pytest.raises(RedactionDriftError, match="unavailable"):
            with sqlite.attached_guard(conn, span):
                pass


def test_attached_placeholder_span_store_without_flags_refuses(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    build_primary_db(primary, [0, 0])
    with closing(sqlite.open_readonly(primary)) as conn:
        with pytest.raises(RedactionDriftError) as caught:
            with sqlite.attached_guard(conn, span):
                pass
    assert caught.value.code == "witness_unavailable"


def test_attached_span_only_store_refuses_without_mirror(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1, 0])
    create_span_member_table(span, [ids[2]])  # no mirror table at all
    with closing(sqlite.open_readonly(primary)) as conn:
        with pytest.raises(RedactionDriftError, match="mirror"):
            with sqlite.attached_guard(conn, span):
                pass


def test_filter_visible_ids_refuses_on_drift(store_pair: tuple[Path, Path]) -> None:
    """Serve-path helpers re-verify freshness on every call."""

    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1, 0])
    create_span_member_table(span, [ids[1]])
    create_mirror_table(span, flagged_ids=[ids[1]])
    guard = sqlite.load_guard(span)
    with closing(sqlite.open_readonly(primary)) as conn:
        assert filter_visible_ids(conn, ids, guard=guard) == [ids[0], ids[2]]
    with closing(sqlite3.connect(primary)) as edit:
        edit.execute("UPDATE records SET sensitive = 1 WHERE record_id = ?", (ids[0],))
        edit.commit()
    with closing(sqlite.open_readonly(primary)) as conn:
        with pytest.raises(RedactionDriftError, match="stale"):
            filter_visible_ids(conn, ids, guard=guard)


def test_loaded_guard_methods_recheck_bound_stores(store_pair: tuple[Path, Path]) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1, 0])
    create_span_member_table(span, [ids[1]])
    create_mirror_table(span, flagged_ids=[ids[1]], span_ids=[ids[1]])
    guard = sqlite.load_guard(span)
    rows = [
        {"record_id": ids[0], "sensitive": 0},
        {"record_id": ids[2], "sensitive": 0},
    ]

    with pytest.raises(RedactionDriftError, match="not bound"):
        guard.filter_rows(rows)

    with closing(sqlite.open_readonly(primary)) as conn:
        assert_guard_current(conn, guard)
        assert guard.filter_rows(rows) == rows
        with closing(sqlite3.connect(span)) as edit:
            edit.execute("INSERT INTO span_members VALUES (1, ?, 2)", (ids[2],))
            edit.commit()
        with pytest.raises(RedactionDriftError, match="membership"):
            guard.filter_rows(rows)


def test_loaded_guard_binding_refuses_a_caller_transaction(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    build_primary_db(primary, [0])
    create_span_member_table(span, [])
    create_mirror_table(span)
    guard = sqlite.load_guard(span)

    with closing(sqlite.open_readonly(primary)) as stale:
        stale.execute("BEGIN")
        with pytest.raises(RedactionDriftError) as caught:
            assert_guard_current(stale, guard)
        assert caught.value.code == "sql_snapshot_conflict"


def test_sql_read_snapshot_refuses_an_active_caller_transaction() -> None:
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("BEGIN")
        with pytest.raises(RedactionDriftError) as caught:
            with sql_read_snapshot(conn):
                pass
        assert caught.value.code == "sql_snapshot_conflict"
        assert conn.in_transaction is True


def test_connection_load_guard_requires_an_active_snapshot_pair(
    store_pair: tuple[Path, Path],
) -> None:
    _primary, span = store_pair
    create_span_member_table(span, [])
    create_mirror_table(span)

    with closing(sqlite3.connect(span)) as span_conn:
        with pytest.raises(RedactionDriftError) as caught:
            load_guard(span_conn, dialect=SQLITE)

    assert caught.value.code == "sql_snapshot_missing"


def test_connection_load_guard_accepts_its_active_snapshot_pair(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1, 0])
    create_span_member_table(span, [ids[2]])
    create_mirror_table(span, flagged_ids=[ids[1]], span_ids=[ids[2]])

    with (
        closing(sqlite.open_readonly(primary)) as primary_conn,
        closing(sqlite3.connect(span)) as span_conn,
        sql_read_snapshot(primary_conn, dialect=SQLITE) as primary_snapshot,
        sql_read_snapshot(span_conn, dialect=SQLITE) as span_snapshot,
    ):
        guard = load_guard(
            span_conn,
            dialect=SQLITE,
            primary_snapshot=primary_snapshot,
            snapshot=span_snapshot,
        )

    assert guard.span_member_ids == frozenset({ids[2]})
    assert guard._sql_connection_scoped is True


def test_materialized_filter_owns_one_fresh_snapshot_pair(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1, 0, 0])
    create_span_member_table(span, [ids[2]])
    create_mirror_table(span, flagged_ids=[ids[1]], span_ids=[ids[2]])

    with (
        closing(sqlite.open_readonly(primary)) as primary_conn,
        closing(sqlite3.connect(span)) as span_conn,
    ):
        visible = materialized_filter_visible_ids(
            primary_conn,
            span_conn,
            ids,
            primary_dialect=SQLITE,
            span_dialect=SQLITE,
        )
        assert primary_conn.in_transaction is False
        assert span_conn.in_transaction is False

    assert visible == [ids[0], ids[3]]


def test_materialized_filter_pins_primary_view_before_span_read(
    store_pair: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1, 0])
    with closing(sqlite3.connect(primary)) as conn:
        conn.execute("PRAGMA journal_mode = WAL")
    create_span_member_table(span, [ids[2]])
    create_mirror_table(span, flagged_ids=[ids[1]], span_ids=[ids[2]])
    original_span_sources = sql_guard.span_sources
    published = False

    def publish_after_primary_pin(conn, **kwargs):
        nonlocal published
        if not published:
            with closing(sqlite3.connect(primary)) as writer:
                writer.execute(
                    "UPDATE records SET sensitive = 1 WHERE record_id = ?",
                    (ids[0],),
                )
                writer.commit()
            published = True
        return original_span_sources(conn, **kwargs)

    monkeypatch.setattr(sql_guard, "span_sources", publish_after_primary_pin)
    with (
        closing(sqlite.open_readonly(primary)) as primary_conn,
        closing(sqlite3.connect(span)) as span_conn,
    ):
        visible = materialized_filter_visible_ids(
            primary_conn,
            span_conn,
            ids,
            primary_dialect=SQLITE,
            span_dialect=SQLITE,
        )

    assert published is True
    assert visible == [ids[0]]
    with closing(sqlite3.connect(primary)) as conn:
        assert conn.execute(
            "SELECT sensitive FROM records WHERE record_id = ?",
            (ids[0],),
        ).fetchone() == (1,)


def test_connection_load_guard_requires_primary_first_snapshot_order(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    build_primary_db(primary, [0])
    create_span_member_table(span, [])
    create_mirror_table(span)

    with (
        closing(sqlite.open_readonly(primary)) as primary_conn,
        closing(sqlite3.connect(span)) as span_conn,
        sql_read_snapshot(span_conn, dialect=SQLITE) as span_snapshot,
        sql_read_snapshot(primary_conn, dialect=SQLITE) as primary_snapshot,
    ):
        with pytest.raises(RedactionDriftError) as caught:
            load_guard(
                span_conn,
                dialect=SQLITE,
                primary_snapshot=primary_snapshot,
                snapshot=span_snapshot,
            )

    assert caught.value.code == "sql_snapshot_order"


def test_connection_load_guard_refuses_reused_snapshot_pair(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    build_primary_db(primary, [0])
    create_span_member_table(span, [])
    create_mirror_table(span)

    with (
        closing(sqlite.open_readonly(primary)) as primary_conn,
        closing(sqlite3.connect(span)) as span_conn,
        sql_read_snapshot(primary_conn, dialect=SQLITE) as primary_snapshot,
        sql_read_snapshot(span_conn, dialect=SQLITE) as span_snapshot,
    ):
        load_guard(
            span_conn,
            dialect=SQLITE,
            primary_snapshot=primary_snapshot,
            snapshot=span_snapshot,
        )
        with pytest.raises(RedactionDriftError) as caught:
            load_guard(
                span_conn,
                dialect=SQLITE,
                primary_snapshot=primary_snapshot,
                snapshot=span_snapshot,
            )

    assert caught.value.code == "sql_snapshot_reused"


def test_connection_guard_and_dataclass_copy_refuse_reusable_serve_apis(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0])
    create_span_member_table(span, [])
    create_mirror_table(span)

    with (
        closing(sqlite.open_readonly(primary)) as primary_conn,
        closing(sqlite3.connect(span)) as span_conn,
        sql_read_snapshot(primary_conn, dialect=SQLITE) as primary_snapshot,
        sql_read_snapshot(span_conn, dialect=SQLITE) as span_snapshot,
    ):
        guard = load_guard(
            span_conn,
            dialect=SQLITE,
            primary_snapshot=primary_snapshot,
            snapshot=span_snapshot,
        )
        copied_guard = dataclasses.replace(guard)
        for candidate in (guard, copied_guard):
            with pytest.raises(RedactionDriftError) as caught:
                filter_visible_ids(
                    primary_conn,
                    ids,
                    guard=candidate,
                    dialect=SQLITE,
                    snapshot=primary_snapshot,
                )
            assert caught.value.code == "materialized_guard_operation_required"

            with pytest.raises(RedactionDriftError) as caught:
                candidate.annotate_rows([{"record_id": ids[0], "sensitive": 0}])
            assert caught.value.code == "materialized_guard_operation_required"

            with pytest.raises(RedactionDriftError) as caught:
                verify_guard_current([], candidate)
            assert caught.value.code == "materialized_guard_operation_required"

        with pytest.raises(RedactionDriftError) as caught:
            assert_guard_current(
                primary_conn,
                guard,
                dialect=SQLITE,
                snapshot=primary_snapshot,
            )
        assert caught.value.code == "materialized_guard_operation_required"


def test_materialized_filter_refuses_a_partial_span_publish(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1, 0])
    create_span_member_table(span, [])
    create_mirror_table(span, flagged_ids=[ids[1]])
    with closing(sqlite3.connect(span)) as conn:
        conn.execute("PRAGMA journal_mode = WAL")

    with (
        closing(sqlite.open_readonly(primary)) as old_primary_conn,
        closing(sqlite3.connect(span)) as old_span_conn,
        sql_read_snapshot(old_primary_conn, dialect=SQLITE) as old_primary_snapshot,
        sql_read_snapshot(old_span_conn, dialect=SQLITE) as old_span_snapshot,
    ):
        old_guard = load_guard(
            old_span_conn,
            dialect=SQLITE,
            primary_snapshot=old_primary_snapshot,
            snapshot=old_span_snapshot,
        )

        with closing(sqlite3.connect(span)) as publisher:
            publisher.execute(
                "INSERT INTO span_members VALUES (1, ?, 1)",
                (ids[2],),
            )
            publisher.commit()

        with (
            closing(sqlite.open_readonly(primary)) as fresh_primary_conn,
            closing(sqlite3.connect(span)) as fresh_span_conn,
        ):
            with pytest.raises(RedactionDriftError) as caught:
                filter_visible_ids(fresh_primary_conn, ids, guard=old_guard)
            assert caught.value.code == "materialized_guard_operation_required"

            with pytest.raises(RedactionDriftError) as caught:
                materialized_filter_visible_ids(
                    fresh_primary_conn,
                    fresh_span_conn,
                    ids,
                    primary_dialect=SQLITE,
                    span_dialect=SQLITE,
                )
            assert caught.value.code == "witness_mismatch"
            assert fresh_primary_conn.in_transaction is False
            assert fresh_span_conn.in_transaction is False


def test_materialized_filter_requires_distinct_connections() -> None:
    with closing(sqlite3.connect(":memory:")) as conn:
        with pytest.raises(RedactionDriftError) as caught:
            materialized_filter_visible_ids(
                conn,
                conn,
                [],
                primary_dialect=SQLITE,
                span_dialect=SQLITE,
            )

    assert caught.value.code == "materialized_connection_overlap"


def test_connection_load_guard_refuses_a_foreign_span_snapshot(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    build_primary_db(primary, [0])
    create_span_member_table(span, [])
    create_mirror_table(span)

    with (
        closing(sqlite.open_readonly(primary)) as primary_conn,
        closing(sqlite3.connect(span)) as token_conn,
        closing(sqlite3.connect(span)) as span_conn,
        sql_read_snapshot(primary_conn, dialect=SQLITE) as primary_snapshot,
        sql_read_snapshot(token_conn, dialect=SQLITE) as span_snapshot,
    ):
        with pytest.raises(RedactionDriftError) as caught:
            load_guard(
                span_conn,
                dialect=SQLITE,
                primary_snapshot=primary_snapshot,
                snapshot=span_snapshot,
            )

    assert caught.value.code == "sql_snapshot_missing"


def test_connection_load_guard_refuses_a_replaced_span_transaction(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1, 0])
    create_span_member_table(span, [ids[2]])
    create_mirror_table(span, flagged_ids=[ids[1]], span_ids=[ids[2]])

    with (
        closing(sqlite.open_readonly(primary)) as primary_conn,
        closing(sqlite3.connect(span)) as span_conn,
        sql_read_snapshot(primary_conn, dialect=SQLITE) as primary_snapshot,
        sql_read_snapshot(span_conn, dialect=SQLITE) as span_snapshot,
    ):
        guard = load_guard(
            span_conn,
            dialect=SQLITE,
            primary_snapshot=primary_snapshot,
            snapshot=span_snapshot,
        )
        span_conn.commit()
        span_conn.execute("BEGIN")

        with pytest.raises(RedactionDriftError) as caught:
            guard._refresh()

    assert caught.value.code == "sql_snapshot_missing"


def test_connection_load_guard_expires_with_its_span_snapshot(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1])
    create_span_member_table(span, [])
    create_mirror_table(span, flagged_ids=[ids[1]])

    with (
        closing(sqlite.open_readonly(primary)) as primary_conn,
        closing(sqlite3.connect(span)) as span_conn,
        sql_read_snapshot(primary_conn, dialect=SQLITE) as primary_snapshot,
    ):
        with sql_read_snapshot(span_conn, dialect=SQLITE) as span_snapshot:
            guard = load_guard(
                span_conn,
                dialect=SQLITE,
                primary_snapshot=primary_snapshot,
                snapshot=span_snapshot,
            )

        with pytest.raises(RedactionDriftError) as caught:
            guard._refresh()

    assert caught.value.code == "sql_snapshot_missing"


def test_sql_read_snapshot_sanitizes_a_broken_transaction_state_property() -> None:
    class BrokenStateConnection:
        @property
        def in_transaction(self) -> bool:
            raise RuntimeError("private connection detail")

    with pytest.raises(RedactionDriftError) as caught:
        with sql_read_snapshot(BrokenStateConnection(), dialect=SQLITE):
            pass

    assert caught.value.code == "sql_snapshot_missing"
    assert caught.value.__cause__ is None
    assert "private connection detail" not in str(caught.value)


@pytest.mark.parametrize(
    ("autocommit", "expected_start"),
    [
        (False, "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"),
        (True, "BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"),
    ],
)
def test_postgresql_snapshot_start_matches_driver_autocommit_state(
    autocommit: bool, expected_start: str
) -> None:
    class RecordingConnection:
        def __init__(self) -> None:
            self.autocommit = autocommit
            self.in_transaction = False
            self.statements: list[str] = []

        def execute(self, sql: str) -> None:
            self.statements.append(sql)
            if sql.startswith(("BEGIN TRANSACTION", "SET TRANSACTION")):
                self.in_transaction = True

        def rollback(self) -> None:
            self.in_transaction = False

    conn = RecordingConnection()
    with sql_read_snapshot(conn, dialect="postgresql"):
        pass

    assert conn.statements[0] == expected_start
    assert conn.statements[1].startswith('SAVEPOINT "jaenys_snapshot_')


def test_postgresql_snapshot_refuses_unknown_autocommit_state() -> None:
    class RecordingConnection:
        in_transaction = False

        def execute(self, sql: str) -> None:
            raise AssertionError(f"unexpected statement: {sql}")

    with pytest.raises(RedactionDriftError) as caught:
        with sql_read_snapshot(RecordingConnection(), dialect="postgresql"):
            pass

    assert caught.value.code == "sql_snapshot_missing"


def test_sql_read_snapshot_pins_repeatable_read_on_mysql() -> None:
    """MySQL honors WITH CONSISTENT SNAPSHOT only at REPEATABLE READ, so the
    snapshot must pin that level for its own transaction before starting it."""

    class RecordingConnection:
        def __init__(self) -> None:
            self.in_transaction = False
            self.statements: list[str] = []
            self.rolled_back = False

        def execute(self, sql: str) -> None:
            self.statements.append(sql)
            if sql.startswith("START TRANSACTION"):
                self.in_transaction = True

        def rollback(self) -> None:
            self.rolled_back = True
            self.in_transaction = False

    conn = RecordingConnection()
    with sql_read_snapshot(conn, dialect=MYSQL):
        pass

    assert conn.statements[:2] == [
        "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ",
        "START TRANSACTION WITH CONSISTENT SNAPSHOT, READ ONLY",
    ]
    assert len(conn.statements) == 3
    assert conn.statements[2].startswith("SAVEPOINT `jaenys_snapshot_")
    assert conn.rolled_back is True


@pytest.mark.parametrize("dialect_name", ["oracle", "redshift", "tidb", "vitess"])
def test_sql_read_snapshot_refuses_unverified_dialect_snapshots(
    dialect_name: str,
) -> None:
    class RecordingConnection:
        def __init__(self) -> None:
            self.in_transaction = False
            self.statements: list[str] = []

        def execute(self, sql: str) -> None:
            self.statements.append(sql)
            if sql.startswith("START TRANSACTION"):
                self.in_transaction = True

        def rollback(self) -> None:
            self.in_transaction = False

    conn = RecordingConnection()
    with pytest.raises(RedactionDriftError) as caught:
        with sql_read_snapshot(
            conn,
            dialect=dialect_name,
            begin_sql="START TRANSACTION WITH CONSISTENT SNAPSHOT, READ ONLY",
        ):
            pass

    assert caught.value.code == "sql_snapshot_unsupported"
    assert conn.statements == []


def test_sql_read_snapshot_rejects_a_statement_that_does_not_start_a_transaction() -> None:
    with closing(sqlite3.connect(":memory:")) as conn:
        with pytest.raises(RedactionDriftError) as caught:
            with sql_read_snapshot(conn, begin_sql="SELECT 1"):
                pass

    assert caught.value.code == "sql_snapshot_missing"


def test_sql_read_snapshot_refuses_a_replacement_transaction() -> None:
    with closing(sqlite3.connect(":memory:")) as conn:
        with sql_read_snapshot(conn) as snapshot:
            conn.commit()
            conn.execute("BEGIN")
            with pytest.raises(RedactionDriftError, match="ended or was replaced") as caught:
                snapshot.assert_active(conn)

    assert caught.value.code == "sql_snapshot_missing"


def test_sql_read_snapshot_preserves_caller_savepoints() -> None:
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.row_factory = sqlite3.Row
        with sql_read_snapshot(conn) as snapshot:
            conn.execute("SAVEPOINT caller_work")

            snapshot.assert_active(conn)

            conn.execute("ROLLBACK TO SAVEPOINT caller_work")
            conn.execute("RELEASE SAVEPOINT caller_work")


def test_sql_read_snapshot_rejects_a_hand_built_token() -> None:
    with closing(sqlite3.connect(":memory:")) as conn:
        token = SqlReadSnapshot(connection=conn, dialect=SQLITE)

        with pytest.raises(RedactionDriftError) as caught:
            token.assert_active(conn)

    assert caught.value.code == "sql_snapshot_missing"


def test_sql_read_snapshot_rejects_a_dialect_mismatch() -> None:
    with closing(sqlite3.connect(":memory:")) as conn:
        with sql_read_snapshot(conn, dialect=SQLITE) as snapshot:
            mismatched = dataclasses.replace(SQLITE, name="other_sqlite")
            with pytest.raises(RedactionDriftError) as caught:
                snapshot.assert_active(conn, dialect=mismatched)

    assert caught.value.code == "sql_snapshot_missing"


def test_sql_read_snapshot_restores_mssql_isolation_level() -> None:
    class Cursor:
        def __init__(self, connection: "RecordingConnection") -> None:
            self.connection = connection
            self.sql = ""

        def execute(self, sql: str) -> None:
            self.sql = sql
            self.connection.statements.append(sql)
            if sql == "BEGIN TRANSACTION":
                self.connection.in_transaction = True

        def fetchone(self) -> tuple[int] | None:
            if "sys.dm_exec_sessions" in self.sql:
                return (2,)
            if self.sql == "SELECT CURRENT_TRANSACTION_ID()":
                return (73,)
            return None

        def close(self) -> None:
            pass

    class RecordingConnection:
        def __init__(self) -> None:
            self.in_transaction = False
            self.statements: list[str] = []

        def cursor(self) -> Cursor:
            return Cursor(self)

        def rollback(self) -> None:
            self.in_transaction = False

    conn = RecordingConnection()
    with sql_read_snapshot(conn, dialect=MSSQL):
        assert conn.in_transaction is True

    assert conn.statements == [
        "SELECT transaction_isolation_level FROM sys.dm_exec_sessions WHERE session_id = @@SPID",
        "SET TRANSACTION ISOLATION LEVEL SERIALIZABLE",
        "BEGIN TRANSACTION",
        "SELECT CURRENT_TRANSACTION_ID()",
        "SET TRANSACTION ISOLATION LEVEL READ COMMITTED",
    ]


def test_sql_read_snapshot_restores_mssql_state_after_startup_interrupt() -> None:
    class Cursor:
        def __init__(self, connection: "RecordingConnection") -> None:
            self.connection = connection
            self.sql = ""

        def execute(self, sql: str) -> None:
            self.sql = sql
            self.connection.statements.append(sql)
            if sql == "BEGIN TRANSACTION":
                self.connection.in_transaction = True
                raise KeyboardInterrupt

        def fetchone(self) -> tuple[int] | None:
            if "sys.dm_exec_sessions" in self.sql:
                return (2,)
            return None

        def close(self) -> None:
            pass

    class RecordingConnection:
        def __init__(self) -> None:
            self.in_transaction = False
            self.statements: list[str] = []
            self.rollbacks = 0

        def cursor(self) -> Cursor:
            return Cursor(self)

        def rollback(self) -> None:
            self.rollbacks += 1
            self.in_transaction = False

    conn = RecordingConnection()
    with pytest.raises(KeyboardInterrupt):
        with sql_read_snapshot(conn, dialect=MSSQL):
            pass

    assert conn.in_transaction is False
    assert conn.rollbacks == 1
    assert conn.statements == [
        "SELECT transaction_isolation_level FROM sys.dm_exec_sessions WHERE session_id = @@SPID",
        "SET TRANSACTION ISOLATION LEVEL SERIALIZABLE",
        "BEGIN TRANSACTION",
        "SET TRANSACTION ISOLATION LEVEL READ COMMITTED",
    ]


def test_sql_read_snapshot_preserves_body_error_when_cleanup_fails() -> None:
    class Cursor:
        def __init__(self, connection: "RecordingConnection") -> None:
            self.connection = connection
            self.sql = ""

        def execute(self, sql: str) -> None:
            self.sql = sql
            self.connection.statements.append(sql)
            if sql == "BEGIN TRANSACTION":
                self.connection.in_transaction = True

        def fetchone(self) -> tuple[int] | None:
            if "sys.dm_exec_sessions" in self.sql:
                return (2,)
            if self.sql == "SELECT CURRENT_TRANSACTION_ID()":
                return (123,)
            return None

        def close(self) -> None:
            pass

    class RecordingConnection:
        def __init__(self) -> None:
            self.in_transaction = False
            self.statements: list[str] = []

        def cursor(self) -> Cursor:
            return Cursor(self)

        def rollback(self) -> None:
            self.in_transaction = False
            raise RuntimeError("rollback transport failed")

    conn = RecordingConnection()
    with pytest.raises(ValueError, match="caller failure"):
        with sql_read_snapshot(conn, dialect=MSSQL):
            raise ValueError("caller failure")

    assert conn.statements[-1] == "SET TRANSACTION ISOLATION LEVEL READ COMMITTED"


def test_sql_read_snapshot_refuses_when_mssql_transaction_identity_is_unavailable() -> None:
    class Cursor:
        def __init__(self, connection: "RecordingConnection") -> None:
            self.connection = connection
            self.sql = ""

        def execute(self, sql: str) -> None:
            self.sql = sql
            self.connection.statements.append(sql)
            if sql == "BEGIN TRANSACTION":
                self.connection.in_transaction = True
            if sql == "SELECT CURRENT_TRANSACTION_ID()":
                raise RuntimeError("identity unavailable")

        def fetchone(self) -> tuple[int] | None:
            if "sys.dm_exec_sessions" in self.sql:
                return (2,)
            return None

        def close(self) -> None:
            pass

    class RecordingConnection:
        def __init__(self) -> None:
            self.in_transaction = False
            self.statements: list[str] = []
            self.rolled_back = False

        def cursor(self) -> Cursor:
            return Cursor(self)

        def rollback(self) -> None:
            self.rolled_back = True
            self.in_transaction = False

    conn = RecordingConnection()
    with pytest.raises(RedactionDriftError) as caught:
        with sql_read_snapshot(conn, dialect=MSSQL):
            pass

    assert caught.value.code == "sql_snapshot_missing"
    assert conn.rolled_back is True
    assert conn.in_transaction is False
    assert conn.statements == [
        "SELECT transaction_isolation_level FROM sys.dm_exec_sessions WHERE session_id = @@SPID",
        "SET TRANSACTION ISOLATION LEVEL SERIALIZABLE",
        "BEGIN TRANSACTION",
        "SELECT CURRENT_TRANSACTION_ID()",
        "SET TRANSACTION ISOLATION LEVEL READ COMMITTED",
    ]


def test_core_guard_verification_requires_a_sql_witness(
    store_pair: tuple[Path, Path],
) -> None:
    _primary, span = store_pair
    create_span_member_table(span, [])
    create_mirror_table(span)
    guard = sqlite.load_guard(span)

    with pytest.raises(RedactionDriftError) as caught:
        verify_guard_current([], guard)

    assert caught.value.code == "witness_unavailable"


def test_materialized_guard_refuses_duplicate_witness_rows(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    build_primary_db(primary, [0])
    create_span_member_table(span, [])
    create_mirror_table(span)
    guard = sqlite.load_guard(span)

    with closing(sqlite3.connect(primary)) as conn:
        witness = conn.execute(
            "SELECT member_count, member_digest, derived_at "
            "FROM span_store_meta WHERE layer = 'span'"
        ).fetchone()
        conn.execute("DROP TABLE span_store_meta")
        conn.execute(
            "CREATE TABLE span_store_meta ("
            "layer TEXT NOT NULL, member_count INTEGER NOT NULL, "
            "member_digest TEXT NOT NULL, derived_at TEXT NOT NULL)"
        )
        conn.executemany(
            "INSERT INTO span_store_meta VALUES ('span', ?, ?, ?)",
            [witness, witness],
        )
        conn.commit()

    with closing(sqlite.open_readonly(primary)) as conn:
        with pytest.raises(RedactionDriftError) as caught:
            assert_guard_current(conn, guard)
    assert caught.value.code == "invalid_receipt"


def test_materialized_guard_refuses_orphan_span_members(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    build_primary_db(primary, [0])
    create_span_member_table(span, [99])
    create_mirror_table(span, span_ids=[99])
    guard = sqlite.load_guard(span)

    with closing(sqlite.open_readonly(primary)) as conn:
        with pytest.raises(RedactionDriftError) as caught:
            assert_guard_current(conn, guard)
    assert caught.value.code == "orphan_span_members"


def test_closed_connection_refuses_via_redaction_drift_error(
    store_pair: tuple[Path, Path],
) -> None:
    """A raw driver error on a serve-path entry must surface as a refusal."""

    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1, 0])
    create_span_member_table(span, [ids[1]])
    create_mirror_table(span, flagged_ids=[ids[1]])
    guard = sqlite.load_guard(span)
    conn = sqlite.open_readonly(primary)
    conn.close()  # every read now raises a raw ProgrammingError
    with pytest.raises(RedactionDriftError, match="unreadable") as caught:
        filter_visible_ids(conn, ids, guard=guard)
    assert caught.value.__cause__ is None
