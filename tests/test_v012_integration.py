"""v0.1.2 integration helpers: rebuilds, receipts, reads, CLI, and console."""

from __future__ import annotations

import io
import json
import os
import sqlite3
import stat
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from jaenys import RedactionDriftError, assert_adapter_current, refusal_details
from jaenys.adapters import InMemoryAdapter
from jaenys.cli import main as cli_main
from jaenys.console import JaenysConsole
from jaenys.derivation import (
    DerivationSourceSnapshot,
    DerivedLayers,
    KeywordDetector,
    Session,
    derive_layers,
)
from jaenys.sql import SqlPredicate, assert_guard_current, combine_predicates, sqlite
from tests.conftest import build_primary_db


def _snapshot(primary: Path) -> DerivationSourceSnapshot:
    with closing(sqlite3.connect(primary)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT record_id, body, sensitive FROM records ORDER BY record_id"
        ).fetchall()
    return DerivationSourceSnapshot.from_rows(
        rows,
        id_key="record_id",
        text_key="body",
        flag_key="sensitive",
    )


def _layers(primary: Path, ids: list[int]) -> DerivedLayers:
    return DerivedLayers(
        flagged_ids=frozenset({ids[1]}),
        sessions=(Session((ids[2], ids[3]), "end"),),
        source_record_ids=frozenset(ids),
        source_snapshot=_snapshot(primary),
    )


def test_staged_rebuild_publishes_a_verified_pair(store_pair: tuple[Path, Path]) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 0, 0, 0])

    report = sqlite.rebuild_layers(primary, span, _layers(primary, ids))

    assert report.flagged_records == 1
    assert report.span_members == 2
    assert report.layers_in_sync is True
    assert sqlite.status(primary, span)["layers_in_sync"] is True


def test_staged_rebuild_replaces_a_corrupt_span_store(tmp_path: Path) -> None:
    primary = tmp_path / "primary.db"
    span = tmp_path / "span.db"
    ids = build_primary_db(primary, [0, 0, 0, 0])
    span.write_bytes(b"not a sqlite database")

    report = sqlite.rebuild_layers(primary, span, _layers(primary, ids))

    assert report.layers_in_sync is True
    assert sqlite.status(primary, span)["layers_in_sync"] is True


def test_database_replacement_flushes_file_and_parent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "staged.db"
    destination = tmp_path / "published.db"
    source.write_bytes(b"published")
    flushed: list[Path] = []

    monkeypatch.setattr(sqlite, "_flush_replaced_file", lambda path: flushed.append(path))
    monkeypatch.setattr(sqlite, "_flush_parent_directory", lambda path: flushed.append(path))

    sqlite._replace_database_file(source, destination)

    assert destination.read_bytes() == b"published"
    assert flushed == [destination, destination.parent]


def test_failed_replacement_flush_restores_the_previous_span(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = tmp_path / "primary.db"
    span = tmp_path / "span.db"
    ids = build_primary_db(primary, [0, 0, 0, 0])
    original = _layers(primary, ids)
    sqlite.rebuild_layers(primary, span, original)
    replacement = DerivedLayers(
        flagged_ids=frozenset({ids[0]}),
        sessions=(Session((ids[0], ids[1]), "end"),),
        source_record_ids=frozenset(ids),
        source_snapshot=_snapshot(primary),
    )
    real_flush = sqlite._flush_replaced_file
    failed = False

    def fail_once(path: Path) -> None:
        nonlocal failed
        if path == span and not failed:
            failed = True
            raise OSError("flush failed")
        real_flush(path)

    monkeypatch.setattr(sqlite, "_flush_replaced_file", fail_once)

    with pytest.raises(RedactionDriftError) as raised:
        sqlite.rebuild_layers(primary, span, replacement)

    assert raised.value.code == "span_publish_failed"
    assert sqlite.load_guard(span).span_member_ids == original.span_member_ids
    assert sqlite.status(primary, span)["layers_in_sync"] is True


@pytest.mark.parametrize("suffix", ["-journal", "-wal", "-shm"])
def test_staged_rebuild_refuses_sqlite_journal_sidecars(
    tmp_path: Path,
    suffix: str,
) -> None:
    primary = tmp_path / "primary.db"
    span = tmp_path / "span.db"
    ids = build_primary_db(primary, [0, 0, 0, 0])
    original = _layers(primary, ids)
    sqlite.rebuild_layers(primary, span, original)
    primary_before = primary.read_bytes()
    span_before = span.read_bytes()
    sidecar = span.with_name(f"{span.name}{suffix}")
    sidecar.write_bytes(b"pending sqlite recovery")
    replacement = DerivedLayers(
        flagged_ids=frozenset({ids[0]}),
        sessions=(Session((ids[0], ids[1]), "end"),),
        source_record_ids=frozenset(ids),
        source_snapshot=_snapshot(primary),
    )

    with pytest.raises(RedactionDriftError) as raised:
        sqlite.rebuild_layers(primary, span, replacement)

    assert raised.value.code == "span_journal_present"
    assert primary.read_bytes() == primary_before
    assert span.read_bytes() == span_before
    assert sidecar.read_bytes() == b"pending sqlite recovery"


def test_staged_rebuild_refuses_a_crash_residual_wal(tmp_path: Path) -> None:
    primary = tmp_path / "primary.db"
    span = tmp_path / "span.db"
    ids = build_primary_db(primary, [0, 0, 0, 0])
    original = _layers(primary, ids)
    sqlite.rebuild_layers(primary, span, original)
    child_code = (
        "import os, sqlite3, sys; "
        "connection = sqlite3.connect(sys.argv[1]); "
        "connection.execute('PRAGMA journal_mode = WAL'); "
        "connection.execute('PRAGMA wal_autocheckpoint = 0'); "
        "connection.execute('CREATE TABLE stale_page(value)'); "
        "connection.execute('INSERT INTO stale_page VALUES (1)'); "
        "connection.commit(); "
        "os._exit(0)"
    )
    subprocess.run(
        [sys.executable, "-B", "-c", child_code, str(span)],
        check=True,
    )
    wal_path = span.with_name(f"{span.name}-wal")
    assert wal_path.exists()
    primary_before = primary.read_bytes()
    span_before = span.read_bytes()
    wal_before = wal_path.read_bytes()
    replacement = DerivedLayers(
        flagged_ids=frozenset({ids[0]}),
        sessions=(Session((ids[0], ids[1]), "end"),),
        source_record_ids=frozenset(ids),
        source_snapshot=_snapshot(primary),
    )

    with pytest.raises(RedactionDriftError) as raised:
        sqlite.rebuild_layers(primary, span, replacement)

    assert raised.value.code == "span_journal_present"
    assert primary.read_bytes() == primary_before
    assert span.read_bytes() == span_before
    assert wal_path.read_bytes() == wal_before


def test_failed_primary_write_restores_a_corrupt_span_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = tmp_path / "primary.db"
    span = tmp_path / "span.db"
    ids = build_primary_db(primary, [0, 0, 0, 0])
    original = b"not a sqlite database"
    span.write_bytes(original)

    def refuse_write(*args: object, **kwargs: object) -> None:
        raise RedactionDriftError("primary write refused")

    monkeypatch.setattr(sqlite, "write_flags", refuse_write)
    with pytest.raises(RedactionDriftError, match="primary write refused"):
        sqlite.rebuild_layers(primary, span, _layers(primary, ids))

    assert span.read_bytes() == original


def test_interrupted_primary_write_restores_the_previous_span_layer(
    store_pair: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 0, 0, 0])
    original = _layers(primary, ids)
    sqlite.rebuild_layers(primary, span, original)
    replacement = DerivedLayers(
        flagged_ids=frozenset({ids[0]}),
        sessions=(Session((ids[0], ids[1]), "end"),),
        source_record_ids=frozenset(ids),
        source_snapshot=_snapshot(primary),
    )

    def interrupt_write(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(sqlite, "write_flags", interrupt_write)
    with pytest.raises(KeyboardInterrupt):
        sqlite.rebuild_layers(primary, span, replacement)

    assert sqlite.load_guard(span).span_member_ids == original.span_member_ids
    assert sqlite.status(primary, span)["layers_in_sync"] is True


def test_interrupt_after_primary_commit_keeps_the_new_span_layer(
    store_pair: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 0, 0, 0])
    original = _layers(primary, ids)
    sqlite.rebuild_layers(primary, span, original)
    replacement = DerivedLayers(
        flagged_ids=frozenset({ids[0]}),
        sessions=(Session((ids[0], ids[1]), "end"),),
        source_record_ids=frozenset(ids),
        source_snapshot=_snapshot(primary),
    )
    real_write_flags = sqlite.write_flags

    def interrupt_after_write(*args: object, **kwargs: object) -> None:
        real_write_flags(*args, **kwargs)
        raise KeyboardInterrupt

    monkeypatch.setattr(sqlite, "write_flags", interrupt_after_write)
    with pytest.raises(KeyboardInterrupt):
        sqlite.rebuild_layers(primary, span, replacement)

    assert sqlite.load_guard(span).span_member_ids == replacement.span_member_ids
    assert sqlite.status(primary, span)["layers_in_sync"] is True


@pytest.mark.parametrize("writer", ["span", "rebuild"])
def test_layer_writers_refuse_invalid_layer_objects(
    tmp_path: Path,
    writer: str,
) -> None:
    primary = tmp_path / "primary.db"
    span = tmp_path / "span.db"
    build_primary_db(primary, [0, 0])

    with pytest.raises(RedactionDriftError, match="DerivedLayers"):
        if writer == "span":
            sqlite.write_span_layer(span, object())  # type: ignore[arg-type]
        else:
            sqlite.rebuild_layers(primary, span, object())  # type: ignore[arg-type]
    assert not span.exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes only")
def test_staged_rebuild_preserves_existing_span_file_mode(tmp_path: Path) -> None:
    primary = tmp_path / "primary.db"
    span = tmp_path / "span.db"
    ids = build_primary_db(primary, [0, 0, 0, 0])
    sqlite.rebuild_layers(primary, span, _layers(primary, ids))
    span.chmod(0o640)

    sqlite.rebuild_layers(primary, span, _layers(primary, ids))

    assert stat.S_IMODE(span.stat().st_mode) == 0o640


@pytest.mark.skipif(os.name != "posix", reason="POSIX ownership only")
def test_staged_rebuild_preserves_existing_span_file_owner_and_group(tmp_path: Path) -> None:
    primary = tmp_path / "primary.db"
    span = tmp_path / "span.db"
    ids = build_primary_db(primary, [0, 0, 0, 0])
    sqlite.rebuild_layers(primary, span, _layers(primary, ids))
    before = span.stat()

    sqlite.rebuild_layers(primary, span, _layers(primary, ids))

    after = span.stat()
    assert (after.st_uid, after.st_gid) == (before.st_uid, before.st_gid)


@pytest.mark.skipif(os.name != "posix", reason="POSIX extended attributes only")
def test_staged_rebuild_preserves_existing_span_file_xattrs(tmp_path: Path) -> None:
    if not all(hasattr(os, name) for name in ("setxattr", "getxattr")):
        pytest.skip("extended attribute functions are unavailable")
    primary = tmp_path / "primary.db"
    span = tmp_path / "span.db"
    ids = build_primary_db(primary, [0, 0, 0, 0])
    sqlite.rebuild_layers(primary, span, _layers(primary, ids))
    try:
        os.setxattr(span, "user.jaenys_test", b"retained")
    except OSError:
        pytest.skip("the test filesystem does not support user extended attributes")

    sqlite.rebuild_layers(primary, span, _layers(primary, ids))

    assert os.getxattr(span, "user.jaenys_test") == b"retained"


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes only")
def test_failed_primary_write_restores_existing_span_file_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    primary = tmp_path / "primary.db"
    span = tmp_path / "span.db"
    ids = build_primary_db(primary, [0, 0, 0, 0])
    sqlite.rebuild_layers(primary, span, _layers(primary, ids))
    span.chmod(0o640)
    original = span.read_bytes()
    # Read again: the first rebuild wrote flags, so its own snapshot is stale.
    layers = _layers(primary, ids)

    def refuse_write(*args: object, **kwargs: object) -> None:
        raise RedactionDriftError("primary write refused")

    monkeypatch.setattr(sqlite, "write_flags", refuse_write)
    with pytest.raises(RedactionDriftError, match="primary write refused"):
        sqlite.rebuild_layers(primary, span, layers)

    assert span.read_bytes() == original
    assert stat.S_IMODE(span.stat().st_mode) == 0o640


def test_rebuild_staging_failure_refuses_instead_of_raising_oserror(
    store_pair: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    # An unwritable span directory surfaces as OSError from mkstemp; the
    # rebuild must convert it into the standard publish refusal.
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 0, 0, 0])

    def deny(*args: object, **kwargs: object) -> tuple[int, str]:
        raise PermissionError("denied")

    monkeypatch.setattr("jaenys.sql.sqlite.tempfile.mkstemp", deny)
    with pytest.raises(RedactionDriftError) as raised:
        sqlite.rebuild_layers(primary, span, _layers(primary, ids))
    assert raised.value.code == "span_publish_failed"


def test_failed_rebuild_validation_preserves_the_existing_pair(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 0, 0, 0])
    sqlite.rebuild_layers(primary, span, _layers(primary, ids))
    primary_before = primary.read_bytes()
    span_before = span.read_bytes()
    current_snapshot = _snapshot(primary)
    invalid = DerivedLayers(
        flagged_ids=frozenset({999}),
        sessions=(Session((ids[1],), "end"),),
        source_record_ids=frozenset({*ids, 999}),
        source_snapshot=DerivationSourceSnapshot(
            record_ids=(*current_snapshot.record_ids, 999),
            fields=current_snapshot.fields,
            digest=current_snapshot.digest,
            at_key=current_snapshot.at_key,
            flag_key=current_snapshot.flag_key,
        ),
    )

    with pytest.raises(RedactionDriftError):
        sqlite.rebuild_layers(primary, span, invalid)

    assert primary.read_bytes() == primary_before
    assert span.read_bytes() == span_before
    assert sqlite.status(primary, span)["layers_in_sync"] is True


def test_rebuild_refuses_the_same_database_for_both_layers(tmp_path: Path) -> None:
    primary = tmp_path / "primary.db"
    ids = build_primary_db(primary, [0, 0, 0, 0])

    with pytest.raises(RedactionDriftError, match="different files"):
        sqlite.rebuild_layers(primary, primary, _layers(primary, ids))

    with closing(sqlite3.connect(primary)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM records").fetchone()[0] == 4


def test_rebuild_refuses_a_span_database_with_hard_link_aliases(tmp_path: Path) -> None:
    primary = tmp_path / "primary.db"
    span = tmp_path / "span.db"
    alias = tmp_path / "span-alias.db"
    ids = build_primary_db(primary, [0, 0, 0, 0])
    layers = _layers(primary, ids)
    sqlite.rebuild_layers(primary, span, layers)
    try:
        os.link(span, alias)
    except (OSError, NotImplementedError):
        pytest.skip("hard links are not supported on this filesystem")
    primary_before = primary.read_bytes()
    span_before = span.read_bytes()

    with pytest.raises(RedactionDriftError) as caught:
        sqlite.rebuild_layers(primary, alias, layers)

    assert caught.value.code == "span_hardlink_unsupported"
    assert "hard links" in refusal_details(caught.value)["remediation"]
    assert os.path.samefile(span, alias)
    assert primary.read_bytes() == primary_before
    assert span.read_bytes() == span_before
    assert sqlite.status(primary, span)["layers_in_sync"] is True


def test_rebuild_refuses_if_the_primary_record_set_changed_after_derivation(
    tmp_path: Path,
) -> None:
    primary = tmp_path / "primary.db"
    span = tmp_path / "span.db"
    ids = build_primary_db(primary, [0, 0, 0, 0])
    layers = _layers(primary, ids)
    with closing(sqlite3.connect(primary)) as conn:
        conn.execute(
            "INSERT INTO records (sender, sent_at, body, sensitive) VALUES (?, ?, ?, 0)",
            ("agent_a", "2024-01-01 11:00:00", "new synthetic ticket line"),
        )
        conn.commit()

    with pytest.raises(RedactionDriftError) as caught:
        sqlite.rebuild_layers(primary, span, layers)

    assert caught.value.code == "source_snapshot_changed"
    assert not span.exists()
    with closing(sqlite3.connect(primary)) as conn:
        assert set(conn.execute("SELECT sensitive FROM records")) == {(0,)}


def test_write_flags_refuses_a_stale_derived_snapshot(tmp_path: Path) -> None:
    primary = tmp_path / "primary.db"
    ids = build_primary_db(primary, [0, 0, 0, 0])
    layers = _layers(primary, ids)
    with closing(sqlite3.connect(primary)) as conn:
        conn.execute("DELETE FROM records WHERE record_id = ?", (ids[-1],))
        conn.commit()

    with pytest.raises(RedactionDriftError) as caught:
        sqlite.write_flags(primary, layers)

    assert caught.value.code == "source_snapshot_changed"
    with closing(sqlite3.connect(primary)) as conn:
        assert set(conn.execute("SELECT sensitive FROM records")) == {(0,)}


def test_empty_primary_can_publish_a_zero_member_receipt(tmp_path: Path) -> None:
    primary = tmp_path / "primary.db"
    span = tmp_path / "span.db"
    build_primary_db(primary, [])
    with closing(sqlite3.connect(primary)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT record_id, body, sensitive FROM records ORDER BY record_id"
        ).fetchall()
    layers = derive_layers(
        rows,
        detector=KeywordDetector(("synthetic-keyword",)),
        id_key="record_id",
        text_key="body",
        flag_key="sensitive",
    )

    report = sqlite.rebuild_layers(primary, span, layers)

    assert report.flagged_records == 0
    assert report.span_members == 0
    assert sqlite.status(primary, span)["layers_in_sync"] is True


def test_write_flags_rolls_back_source_changes_made_by_a_trigger(tmp_path: Path) -> None:
    primary = tmp_path / "primary.db"
    ids = build_primary_db(primary, [0, 0, 0, 0])
    layers = _layers(primary, ids)
    with closing(sqlite3.connect(primary)) as conn:
        conn.execute(
            "CREATE TRIGGER mutate_source AFTER UPDATE OF sensitive ON records "
            f"WHEN NEW.record_id = {ids[0]} BEGIN "
            "UPDATE records SET body = 'changed by trigger' "
            f"WHERE record_id = {ids[0]}; END"
        )
        conn.commit()

    with pytest.raises(RedactionDriftError) as caught:
        sqlite.write_flags(primary, layers)

    assert caught.value.code == "source_snapshot_changed"
    with closing(sqlite3.connect(primary)) as conn:
        row = conn.execute(
            "SELECT body, sensitive FROM records WHERE record_id = ?", (ids[0],)
        ).fetchone()
        flags = {value for (value,) in conn.execute("SELECT sensitive FROM records")}
    assert row == ("synthetic ticket line 1", 0)
    assert flags == {0}


def test_rebuild_verifies_the_configured_serving_order(tmp_path: Path) -> None:
    primary = tmp_path / "primary.db"
    span = tmp_path / "span.db"
    ids = build_primary_db(primary, [0, 0])
    with closing(sqlite3.connect(primary)) as conn:
        conn.execute("ALTER TABLE records ADD COLUMN serve_order INTEGER NOT NULL DEFAULT 0")
        conn.execute("UPDATE records SET serve_order = 2 WHERE record_id = ?", (ids[0],))
        conn.execute("UPDATE records SET serve_order = 1 WHERE record_id = ?", (ids[1],))
        conn.commit()
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT record_id, body, sensitive, serve_order FROM records "
            "ORDER BY serve_order, record_id"
        ).fetchall()
    layers = derive_layers(
        rows,
        detector=KeywordDetector(("synthetic-keyword",)),
        id_key="record_id",
        text_key="body",
        flag_key="sensitive",
        order_keys=("serve_order", "record_id"),
    )
    sqlite.rebuild_layers(primary, span, layers)

    with closing(sqlite3.connect(primary)) as conn:
        conn.execute("UPDATE records SET serve_order = 0 WHERE record_id = ?", (ids[0],))
        conn.commit()

    with pytest.raises(RedactionDriftError) as caught:
        sqlite.rebuild_layers(primary, span, layers)
    assert caught.value.code == "source_snapshot_changed"


def test_guarded_read_uses_an_attached_verified_snapshot(store_pair: tuple[Path, Path]) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 0, 0])
    sqlite.rebuild_layers(
        primary,
        span,
        DerivedLayers(
            frozenset(),
            (Session((ids[1],), "end"),),
            frozenset(ids),
            _snapshot(primary),
        ),
    )

    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.guarded_read(conn, span) as guard:
            predicate = guard.predicate("r")
            served = predicate.fetchall(
                "SELECT r.record_id FROM {primary} r WHERE {predicate} ORDER BY r.record_id"
            )
            counted = predicate.fetchall(
                "SELECT count(*) AS records FROM {primary} r WHERE {predicate}"
            )
    assert [row[0] for row in served] == [ids[0], ids[2]]
    assert counted == [(2,)]


def test_guarded_query_cannot_be_shadowed_by_a_temporary_primary(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 0, 0])
    sqlite.rebuild_layers(
        primary,
        span,
        DerivedLayers(
            frozenset(),
            (Session((ids[1],), "end"),),
            frozenset(ids),
            _snapshot(primary),
        ),
    )

    with closing(sqlite.open_readonly(primary)) as conn:
        conn.execute(
            "CREATE TEMP TABLE records ("
            "record_id INTEGER PRIMARY KEY, body TEXT, sensitive INTEGER)"
        )
        conn.execute("INSERT INTO records VALUES (999, 'temporary row', 0)")
        conn.commit()
        with sqlite.guarded_read(conn, span) as guard:
            predicate = guard.predicate("r")
            served = predicate.fetchall(
                "SELECT r.record_id FROM {primary} r WHERE {predicate} ORDER BY r.record_id"
            )

    assert served == [(ids[0],), (ids[2],)]


def test_attached_guard_refuses_a_replacement_transaction(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 0, 0])
    sqlite.rebuild_layers(
        primary,
        span,
        DerivedLayers(
            frozenset(),
            (Session((ids[1],), "end"),),
            frozenset(ids),
            _snapshot(primary),
        ),
    )

    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            conn.commit()
            conn.execute("BEGIN")
            with pytest.raises(RedactionDriftError) as caught:
                guard.predicate("r")

    assert caught.value.code == "sql_snapshot_missing"


def test_snapshot_bound_predicate_refuses_raw_or_late_execution(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 0, 0])
    sqlite.rebuild_layers(
        primary,
        span,
        DerivedLayers(
            frozenset(),
            (Session((ids[1],), "end"),),
            frozenset(ids),
            _snapshot(primary),
        ),
    )

    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.guarded_read(conn, span) as guard:
            predicate = guard.predicate("r")
            for read_raw in (
                lambda: predicate.sql,
                lambda: predicate.params,
                lambda: predicate.render("sqlite"),
            ):
                with pytest.raises(RedactionDriftError) as caught:
                    read_raw()
                assert caught.value.code == "sql_snapshot_execution_required"

            assert predicate.fetchall(
                "SELECT r.record_id FROM {primary} r WHERE {predicate} ORDER BY r.record_id"
            ) == [(ids[0],), (ids[2],)]

            combined = predicate.and_(SqlPredicate("r.record_id >= ?", (ids[2],)))
            assert combined.fetchall(
                "SELECT r.record_id FROM {primary} r WHERE {predicate} ORDER BY r.record_id"
            ) == [(ids[2],)]

            with pytest.raises(RedactionDriftError, match=r"\{primary\}"):
                predicate.fetchall("SELECT r.record_id FROM records r WHERE {predicate}")

            conn.commit()
            with pytest.raises(RedactionDriftError) as caught:
                predicate.fetchall("SELECT r.record_id FROM {primary} r WHERE {predicate}")
            assert caught.value.code == "sql_snapshot_missing"


def test_attached_guard_preserves_caller_savepoints(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 0, 0, 0])
    sqlite.rebuild_layers(primary, span, _layers(primary, ids))

    with closing(sqlite.open_readonly(primary)) as conn:
        conn.row_factory = sqlite3.Row
        with sqlite.attached_guard(conn, span) as guard:
            conn.execute("SAVEPOINT caller_work")

            guard.predicate("r")

            conn.execute("ROLLBACK TO SAVEPOINT caller_work")
            conn.execute("RELEASE SAVEPOINT caller_work")


def test_attached_guard_converts_detach_failure_to_a_refusal(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 0, 0, 0])
    sqlite.rebuild_layers(primary, span, _layers(primary, ids))

    with closing(sqlite.open_readonly(primary)) as conn:
        conn.set_authorizer(
            lambda action, _arg1, _arg2, _database, _source: (
                sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_DETACH else sqlite3.SQLITE_OK
            )
        )
        with pytest.raises(RedactionDriftError) as raised:
            with sqlite.attached_guard(conn, span):
                pass

    assert raised.value.code == "sqlite_cleanup_failed"


def test_attached_guard_cleanup_does_not_replace_the_caller_exception(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 0, 0, 0])
    sqlite.rebuild_layers(primary, span, _layers(primary, ids))

    with closing(sqlite.open_readonly(primary)) as conn:
        conn.set_authorizer(
            lambda action, _arg1, _arg2, _database, _source: (
                sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_DETACH else sqlite3.SQLITE_OK
            )
        )
        with pytest.raises(ValueError, match="caller failure"):
            with sqlite.attached_guard(conn, span):
                raise ValueError("caller failure")


def test_materialized_guard_refuses_rows_from_a_stale_flag_snapshot(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 0, 0, 0])
    original = _layers(primary, ids)
    sqlite.rebuild_layers(primary, span, original)
    guard = sqlite.load_guard(span)
    stale_row = {"record_id": ids[0], "sensitive": 0, "body": "synthetic"}
    rebuilt = DerivedLayers(
        flagged_ids=original.flagged_ids | {ids[0]},
        sessions=original.sessions,
        source_record_ids=original.source_record_ids,
        source_snapshot=_snapshot(primary),
    )
    sqlite.rebuild_layers(primary, span, rebuilt)

    with closing(sqlite.open_readonly(primary)) as conn:
        assert_guard_current(conn, guard)
        with pytest.raises(RedactionDriftError) as caught:
            guard.annotate_rows([stale_row])

    assert caught.value.code == "stale_input_flags"


def test_guarded_read_refuses_before_the_first_derived_layer_exists(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    build_primary_db(primary, [0, 0])

    with closing(sqlite.open_readonly(primary)) as conn:
        with pytest.raises(RedactionDriftError) as caught:
            with sqlite.guarded_read(conn, span):
                pass
    assert caught.value.code == "witness_unavailable"


def test_guarded_read_refuses_flagged_records_without_a_span_layer(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    build_primary_db(primary, [0, 1])

    with closing(sqlite.open_readonly(primary)) as conn:
        with pytest.raises(RedactionDriftError, match="span isolation is unavailable"):
            with sqlite.guarded_read(conn, span):
                pass


def test_hardened_adapter_receipt_detects_a_wiped_zero_flag_span_layer() -> None:
    adapter = InMemoryAdapter({1: 0}, span_members={1}, hardened_receipt=True)
    adapter.rebuild_derived_layer()
    adapter.drop_span_layer()

    with pytest.raises(RedactionDriftError) as raised:
        assert_adapter_current(adapter)
    assert raised.value.code == "span_layer_unavailable"


def test_combine_predicates_preserves_parameter_order() -> None:
    combined = combine_predicates(
        SqlPredicate("r.kind = ?", ("a",)), SqlPredicate("r.open = ?", (1,))
    )
    assert combined.sql == "(r.kind = ?) AND (r.open = ?)"
    assert combined.params == ("a", 1)


def test_cli_inspect_and_template(
    store_pair: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 0, 0])
    sqlite.rebuild_layers(
        primary,
        span,
        DerivedLayers(
            frozenset(),
            (Session((ids[1],), "end"),),
            frozenset(ids),
            _snapshot(primary),
        ),
    )

    assert cli_main(["inspect", "--primary-db", str(primary), "--span-db", str(span)]) == 0
    assert "mapping" in json.loads(capsys.readouterr().out)
    template = tmp_path / "mapping.json"
    assert cli_main(["template", "--output", str(template)]) == 0
    assert json.loads(template.read_text(encoding="utf-8"))["record_table"] == "records"


def test_console_slash_commands_save_local_configuration(tmp_path: Path) -> None:
    output = io.StringIO()
    console = JaenysConsole(
        config_path=tmp_path / ".jaenys.json", input_fn=lambda _prompt: "", output=output
    )

    console.dispatch("/keywords add account number")
    console.dispatch("/cues start add verify identity")
    console.dispatch("/cues end add verification complete")

    saved = json.loads((tmp_path / ".jaenys.json").read_text(encoding="utf-8"))
    assert saved["keywords"] == ["account number"]
    assert saved["start_cues"] == ["verify identity"]
    assert saved["end_cues"] == ["verification complete"]


def test_a_rebuild_replaces_a_clean_wal_mode_span_store(tmp_path: Path) -> None:
    # Reading a WAL-mode store leaves an empty -wal file and an -shm file
    # behind, and the rebuild itself reads the store to back it up, so a store
    # in this mode could never be rebuilt.
    primary = tmp_path / "primary.db"
    span = tmp_path / "span.db"
    ids = build_primary_db(primary, [0, 0, 0, 0])
    sqlite.rebuild_layers(primary, span, _layers(primary, ids))
    with closing(sqlite3.connect(span)) as conn:
        assert conn.execute("PRAGMA journal_mode = WAL").fetchone() == ("wal",)
    assert sqlite.status(primary, span)["layers_in_sync"] is True
    replacement = DerivedLayers(
        flagged_ids=frozenset({ids[0]}),
        sessions=(Session((ids[0], ids[1]), "end"),),
        source_record_ids=frozenset(ids),
        source_snapshot=_snapshot(primary),
    )

    report = sqlite.rebuild_layers(primary, span, replacement)

    assert report.layers_in_sync is True
    assert sqlite.load_guard(span).span_member_ids == {ids[0], ids[1]}
    assert not span.with_name("span.db-wal").exists()


def test_a_rebuild_refuses_while_a_wal_mode_span_store_is_open(tmp_path: Path) -> None:
    primary = tmp_path / "primary.db"
    span = tmp_path / "span.db"
    ids = build_primary_db(primary, [0, 0, 0, 0])
    sqlite.rebuild_layers(primary, span, _layers(primary, ids))
    with closing(sqlite3.connect(span)) as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("SELECT COUNT(*) FROM span_members").fetchone()
        span_before = span.read_bytes()

        with pytest.raises(RedactionDriftError) as raised:
            sqlite.rebuild_layers(primary, span, _layers(primary, ids))

        assert raised.value.code == "span_journal_present"
        assert span.read_bytes() == span_before
