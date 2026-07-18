"""SQL comparison, connection cleanup, and serving order on the SQLite engine.

Verification converts ids, flags, and versions to integers in Python, while
the anti-join predicates compare stored values in SQL. These tests pin the
refusals that keep the two views in agreement, the cleanup that ends a read
or layer-write transaction on autocommit connections, and the integer record
order used for derivation when ids are stored as text.
"""

from __future__ import annotations

import io
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from jaenys import RedactionDriftError, span_member_digest, span_version_member_digest
from jaenys.console import ConsoleConfig, JaenysConsole
from jaenys.derivation import (
    END_CUE,
    CueSessionDeriver,
    DerivationSourceSnapshot,
    DerivedLayers,
    Session,
    derive_layers,
)
from jaenys.sql import filter_visible_ids, sqlite
from jaenys.sql.guard import _rollback_owned_transaction
from tests.conftest import build_primary_db


def _untyped_pair(
    tmp_path: Path,
    *,
    text_ids: bool,
    text_version: bool = False,
    text_flag: bool = False,
) -> tuple[Path, Path]:
    """Build a store pair whose columns carry no declared type.

    SQLite applies no conversion between text and integer values in such
    columns, so a text ``'5'`` and an integer ``5`` compare unequal in SQL
    even though both convert to record 5 in Python.
    """

    primary = tmp_path / "primary.db"
    span = tmp_path / "span.db"
    with closing(sqlite3.connect(primary)) as conn:
        conn.execute("CREATE TABLE records (record_id, body TEXT, sensitive)")
        for record_id in range(1, 9):
            stored_id: Any = str(record_id) if text_ids else record_id
            stored_flag: Any = "0" if text_flag and record_id == 1 else 0
            conn.execute(
                "INSERT INTO records VALUES (?, ?, ?)",
                (stored_id, f"synthetic line {record_id}", stored_flag),
            )
        conn.execute(
            "CREATE TABLE span_store_meta (layer TEXT PRIMARY KEY, member_count INTEGER "
            "NOT NULL, member_digest TEXT NOT NULL, derived_at TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO span_store_meta VALUES ('span', 3, ?, 'test')",
            (span_member_digest([5, 6, 7]),),
        )
        conn.execute(
            "INSERT INTO span_store_meta VALUES ('span_versioned', 3, ?, 'test')",
            (span_version_member_digest([(3, 5), (3, 6), (3, 7)]),),
        )
        conn.commit()
    with closing(sqlite3.connect(span)) as conn:
        conn.execute("CREATE TABLE span_members (span_id INTEGER, record_id, position)")
        conn.executemany("INSERT INTO span_members VALUES (1, ?, ?)", [(5, 1), (6, 2), (7, 3)])
        conn.execute("CREATE TABLE spans (span_id INTEGER PRIMARY KEY, source_version_id)")
        conn.execute("INSERT INTO spans VALUES (1, ?)", ("3" if text_version else 3,))
        conn.execute(
            "CREATE TABLE sensitive_records "
            "(record_id INTEGER, copy_reason TEXT, source_flag INTEGER)"
        )
        conn.commit()
    return primary, span


def _served_ids(primary: Path, span: Path, *, version_id: int | None = None) -> list[int]:
    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.guarded_read(conn, span) as guard:
            predicate = guard.predicate("r", version_id=version_id)
            rows = predicate.fetchall(
                "SELECT r.record_id FROM {primary} r WHERE {predicate} ORDER BY r.record_id"
            )
    return [int(row[0]) for row in rows]


def test_untyped_consistent_ids_still_serve(tmp_path: Path) -> None:
    primary, span = _untyped_pair(tmp_path, text_ids=False)

    assert _served_ids(primary, span) == [1, 2, 3, 4, 8]
    assert _served_ids(primary, span, version_id=3) == [1, 2, 3, 4, 8]


def test_text_ids_that_miss_the_sql_anti_join_refuse(tmp_path: Path) -> None:
    primary, span = _untyped_pair(tmp_path, text_ids=True)

    with pytest.raises(RedactionDriftError) as caught:
        _served_ids(primary, span)

    assert caught.value.code == "sql_integer_noncanonical"


def test_text_versions_that_miss_the_versioned_anti_join_refuse(tmp_path: Path) -> None:
    primary, span = _untyped_pair(tmp_path, text_ids=False, text_version=True)

    with pytest.raises(RedactionDriftError) as caught:
        _served_ids(primary, span, version_id=3)

    assert caught.value.code == "sql_integer_noncanonical"


def test_text_flags_that_sql_cannot_compare_refuse(tmp_path: Path) -> None:
    primary, span = _untyped_pair(tmp_path, text_ids=False, text_flag=True)

    with pytest.raises(RedactionDriftError) as caught:
        _served_ids(primary, span)
    assert caught.value.code == "primary_flags_malformed"

    report = sqlite.status(primary, span)
    assert report["layers_in_sync"] is False
    assert report["refusal_code"] == "primary_flags_malformed"


def _published_pair(tmp_path: Path) -> tuple[Path, Path, list[int]]:
    primary = tmp_path / "primary.db"
    span = tmp_path / "span.db"
    ids = build_primary_db(primary, [0, 1, 0, 0, 0])
    with closing(sqlite3.connect(primary)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT record_id, body, sensitive FROM records ORDER BY record_id"
        ).fetchall()
    layers = derive_layers(
        rows,
        deriver=CueSessionDeriver(start_cues=(f"line {ids[3]}",), end_cues=(f"line {ids[4]}",)),
        id_key="record_id",
        text_key="body",
        flag_key="sensitive",
    )
    sqlite.rebuild_layers(primary, span, layers)
    return primary, span, ids


@pytest.mark.parametrize("alias", ["span_store", "main", "jaenys_primary"])
def test_outer_alias_may_share_a_namespace_spelling(tmp_path: Path, alias: str) -> None:
    primary, span, ids = _published_pair(tmp_path)

    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.guarded_read(conn, span) as guard:
            rows = guard.predicate(alias).fetchall(
                f"SELECT {alias}.record_id FROM {{primary}} {alias} WHERE {{predicate}} "
                f"ORDER BY {alias}.record_id"
            )

    assert [row[0] for row in rows] == [ids[0], ids[2]]


needs_autocommit_attribute = pytest.mark.skipif(
    sys.version_info < (3, 12), reason="sqlite3 autocommit attribute arrived in Python 3.12"
)


@needs_autocommit_attribute
def test_autocommit_connection_ends_the_read_transaction(tmp_path: Path) -> None:
    primary, span, ids = _published_pair(tmp_path)
    guard = sqlite.load_guard(span)

    conn = sqlite3.connect(primary, autocommit=True)
    try:
        assert filter_visible_ids(conn, ids, guard=guard) == [ids[0], ids[2]]
        assert conn.in_transaction is False
        with closing(sqlite3.connect(primary, timeout=0.1)) as writer:
            writer.execute("UPDATE records SET body = body")
            writer.commit()
        assert filter_visible_ids(conn, ids, guard=guard) == [ids[0], ids[2]]
    finally:
        conn.close()


@needs_autocommit_attribute
def test_autocommit_connection_closes_an_attached_guarded_read(tmp_path: Path) -> None:
    primary, span, ids = _published_pair(tmp_path)
    uri = f"{primary.resolve().as_uri()}?mode=ro"

    with closing(sqlite3.connect(uri, uri=True, autocommit=True)) as conn:
        for _ in range(2):
            with sqlite.guarded_read(conn, span) as guard:
                rows = guard.predicate("r").fetchall(
                    "SELECT r.record_id FROM {primary} r WHERE {predicate} ORDER BY r.record_id"
                )
            assert [row[0] for row in rows] == [ids[0], ids[2]]
            assert conn.in_transaction is False


@needs_autocommit_attribute
def test_write_flags_commits_on_an_autocommit_connection(tmp_path: Path) -> None:
    primary = tmp_path / "primary.db"
    ids = build_primary_db(primary, [0, 0, 0])

    with closing(sqlite3.connect(primary, autocommit=True)) as conn:
        sqlite.write_flags(conn, [ids[1]])
        # "with conn:" does nothing in this mode, so the write used to stay
        # open and uncommitted, holding the write lock.
        assert conn.in_transaction is False
        with closing(sqlite3.connect(primary, timeout=0.1)) as other:
            flagged = other.execute("SELECT record_id FROM records WHERE sensitive = 1")
            assert flagged.fetchall() == [(ids[1],)]
            other.execute("UPDATE records SET body = body")
            other.commit()


@needs_autocommit_attribute
def test_refused_write_flags_rolls_back_on_an_autocommit_connection(tmp_path: Path) -> None:
    primary = tmp_path / "primary.db"
    ids = build_primary_db(primary, [0, 0, 0])

    with closing(sqlite3.connect(primary, autocommit=True)) as conn:
        with pytest.raises(RedactionDriftError, match="nothing was changed"):
            sqlite.write_flags(conn, [ids[0], 999])
        assert conn.in_transaction is False
        count = conn.execute("SELECT COUNT(*) FROM records WHERE sensitive = 1").fetchone()
        assert count == (0,)


@needs_autocommit_attribute
def test_write_span_layer_commits_on_an_autocommit_connection(tmp_path: Path) -> None:
    span = tmp_path / "span.db"
    layers = DerivedLayers(
        flagged_ids=frozenset(),
        sessions=(Session((2, 3), END_CUE),),
        source_record_ids=frozenset({1, 2, 3}),
    )

    with closing(sqlite3.connect(span, autocommit=True)) as conn:
        sqlite.write_span_layer(conn, layers)
        assert conn.in_transaction is False

    with closing(sqlite3.connect(span)) as check:
        members = check.execute("SELECT record_id FROM span_members ORDER BY record_id")
        assert members.fetchall() == [(2,), (3,)]


@needs_autocommit_attribute
def test_strict_autocommit_false_connection_refuses_with_a_clear_code(tmp_path: Path) -> None:
    primary, span, ids = _published_pair(tmp_path)

    with closing(sqlite3.connect(primary, autocommit=False)) as conn:
        with pytest.raises(RedactionDriftError, match="autocommit=False") as caught:
            filter_visible_ids(conn, ids, guard=sqlite.load_guard(span))
        assert caught.value.code == "sql_snapshot_conflict"
        with pytest.raises(RedactionDriftError, match="autocommit=False"):
            with sqlite.guarded_read(conn, span):
                pass


class _NoOpRollbackConnection:
    """Driver double whose rollback() does nothing in autocommit mode."""

    def __init__(self) -> None:
        self.in_transaction = True
        self.statements: list[str] = []

    def rollback(self) -> None:
        return None

    def execute(self, sql: str) -> None:
        self.statements.append(sql)
        if sql == "ROLLBACK":
            self.in_transaction = False


def test_owned_transaction_rollback_sends_rollback_when_the_driver_skips_it() -> None:
    conn = _NoOpRollbackConnection()

    _rollback_owned_transaction(conn)

    assert conn.statements == ["ROLLBACK"]
    assert conn.in_transaction is False


def test_owned_transaction_rollback_reports_a_transaction_that_stays_open() -> None:
    conn = _NoOpRollbackConnection()
    conn.execute = conn.statements.append  # type: ignore[method-assign]

    with pytest.raises(RuntimeError):
        _rollback_owned_transaction(conn)


def _text_id_primary(tmp_path: Path) -> Path:
    primary = tmp_path / "primary.db"
    with closing(sqlite3.connect(primary)) as conn:
        conn.execute(
            "CREATE TABLE records (record_id TEXT PRIMARY KEY, text TEXT, "
            "sensitive INTEGER NOT NULL DEFAULT 0)"
        )
        for record_id in range(1, 13):
            body = {9: "open cue", 11: "close cue"}.get(record_id, f"line {record_id}")
            conn.execute("INSERT INTO records VALUES (?, ?, 0)", (str(record_id), body))
        conn.commit()
    return primary


def test_console_derives_sessions_in_integer_record_order(tmp_path: Path) -> None:
    primary = _text_id_primary(tmp_path)
    span = tmp_path / "span.db"
    console = JaenysConsole(config_path=tmp_path / "console.json", output=io.StringIO())
    console.config = ConsoleConfig(
        primary_db=str(primary),
        span_db=str(span),
        start_cues=["open cue"],
        end_cues=["close cue"],
    )

    layers, _count = console._layers()
    assert [session.member_ids for session in layers.sessions] == [(9, 10, 11)]

    sqlite.rebuild_layers(primary, span, layers, mapping=console.config.mapping())
    assert sqlite.status(primary, span, mapping=console.config.mapping())["layers_in_sync"]


def test_rebuild_refuses_text_ids_derived_in_string_order(tmp_path: Path) -> None:
    primary = _text_id_primary(tmp_path)
    with closing(sqlite3.connect(primary)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT record_id, text, sensitive FROM records ORDER BY record_id"
        ).fetchall()
    layers = derive_layers(
        rows,
        deriver=CueSessionDeriver(start_cues=("open cue",), end_cues=("close cue",)),
        id_key="record_id",
        text_key="text",
        flag_key="sensitive",
    )

    with pytest.raises(RedactionDriftError) as caught:
        sqlite.rebuild_layers(primary, tmp_path / "span.db", layers)

    assert caught.value.code == "source_snapshot_changed"


def _versioned_pair(tmp_path: Path, versions: int, *, version_type: str = "INTEGER") -> tuple:
    primary = tmp_path / f"primary{versions}.db"
    span = tmp_path / f"span{versions}.db"
    pairs = [(version, version) for version in range(1, versions + 1)]
    with closing(sqlite3.connect(primary)) as conn:
        conn.execute("CREATE TABLE records (record_id INTEGER PRIMARY KEY, sensitive INTEGER)")
        conn.executemany(
            "INSERT INTO records VALUES (?, 0)", [(v,) for v in range(1, versions + 1)]
        )
        conn.execute(
            "CREATE TABLE span_store_meta (layer TEXT PRIMARY KEY, member_count INTEGER "
            "NOT NULL, member_digest TEXT NOT NULL, derived_at TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO span_store_meta VALUES ('span', ?, ?, 'test')",
            (versions, span_member_digest(range(1, versions + 1))),
        )
        conn.execute(
            "INSERT INTO span_store_meta VALUES ('span_versioned', ?, ?, 'test')",
            (versions, span_version_member_digest(pairs)),
        )
        conn.commit()
    with closing(sqlite3.connect(span)) as conn:
        conn.execute("CREATE TABLE span_members (span_id INTEGER, record_id INTEGER, position)")
        conn.execute(
            f"CREATE TABLE spans (span_id INTEGER PRIMARY KEY, source_version_id {version_type})"
        )
        conn.execute(
            "CREATE TABLE sensitive_records "
            "(record_id INTEGER, copy_reason TEXT, source_flag INTEGER)"
        )
        conn.executemany("INSERT INTO span_members VALUES (?, ?, 1)", pairs)
        conn.executemany(
            "INSERT INTO spans VALUES (?, ?)",
            [
                (span_id, str(version) if version_type == "TEXT" else version)
                for span_id, version in pairs
            ],
        )
        conn.commit()
    return primary, span


def _statements_for_one_read(primary: Path, span: Path) -> int:
    statements: list[str] = []
    with closing(sqlite.open_readonly(primary)) as conn:
        conn.set_trace_callback(statements.append)
        with sqlite.guarded_read(conn, span) as guard:
            guard.predicate("r", version_id=1).fetchall(
                "SELECT r.record_id FROM {primary} r WHERE {predicate}"
            )
    return len(statements)


def test_version_check_statement_count_does_not_grow_with_versions(tmp_path: Path) -> None:
    few = _statements_for_one_read(*_versioned_pair(tmp_path, 3))
    many = _statements_for_one_read(*_versioned_pair(tmp_path, 60))

    assert many == few


def test_text_affinity_versions_compare_like_the_anti_join(tmp_path: Path) -> None:
    primary, span = _versioned_pair(tmp_path, 4, version_type="TEXT")

    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.guarded_read(conn, span) as guard:
            rows = guard.predicate("r", version_id=2).fetchall(
                "SELECT r.record_id FROM {primary} r WHERE {predicate} ORDER BY r.record_id"
            )

    assert [row[0] for row in rows] == [1, 3, 4]


def _write_layers(primary: Path, span: Path, members: list[int], flagged: list[int]) -> None:
    with closing(sqlite3.connect(primary)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT record_id, body, sensitive FROM records ORDER BY record_id")
        snapshot = DerivationSourceSnapshot.from_rows(
            rows.fetchall(), id_key="record_id", text_key="body", flag_key="sensitive"
        )
    layers = DerivedLayers(
        flagged_ids=frozenset(flagged),
        sessions=(Session(tuple(members), END_CUE),),
        source_record_ids=frozenset(snapshot.record_ids),
        source_snapshot=snapshot,
    )
    sqlite.write_flags(primary, layers)
    sqlite.write_span_layer(span, layers)


def _guarded_read_steps(folder: Path, records: int) -> int:
    """Count SQLite work units for one guarded read of a generated pair."""

    folder.mkdir()
    primary, span = folder / "primary.db", folder / "span.db"
    ids = build_primary_db(primary, [0] * records)
    members = ids[: records // 5]
    _write_layers(primary, span, members, flagged=ids[-(records // 5) :])
    steps = 0

    def count_step() -> int:
        nonlocal steps
        steps += 1
        return 0

    with closing(sqlite.open_readonly(primary)) as conn:
        conn.set_progress_handler(count_step, 100)
        with sqlite.guarded_read(conn, span) as guard:
            rows = guard.predicate("r", include_blur=True).fetchall(
                "SELECT r.record_id FROM {primary} r WHERE {predicate}"
            )
        conn.set_progress_handler(None, 0)
    assert {row[0] for row in rows} == set(ids) - set(members)
    return steps


def test_guarded_read_work_grows_with_the_store_not_its_square(tmp_path: Path) -> None:
    """Without an index on the record id, each row scanned both span tables."""

    small = _guarded_read_steps(tmp_path / "small", 500)
    large = _guarded_read_steps(tmp_path / "large", 2000)
    assert large < small * 6


def test_span_layer_can_be_rewritten_over_an_indexed_one(tmp_path: Path) -> None:
    """A second write replaces the tables and leaves one index on each."""

    primary, span = tmp_path / "primary.db", tmp_path / "span.db"
    ids = build_primary_db(primary, [0, 0, 0])
    for member in ids[:2]:
        _write_layers(primary, span, [member], flagged=[])
    with closing(sqlite3.connect(span)) as conn:
        indexed = conn.execute(
            "SELECT tbl_name FROM sqlite_master WHERE type = 'index' AND sql IS NOT NULL "
            "ORDER BY tbl_name"
        ).fetchall()
    assert indexed == [("sensitive_records",), ("span_members",)]
    guard = sqlite.load_guard(span)
    with closing(sqlite.open_readonly(primary)) as conn:
        assert filter_visible_ids(conn, ids, guard=guard) == [ids[0], ids[2]]
