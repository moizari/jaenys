"""Shared synthetic fixtures: a support-ticket transcript, fully generated.

Two SQLite stores model the two sensitivity layers:

* primary store: ``records`` with a live ``sensitive`` flag per row
* span store: ``span_members`` (+ optional ``spans`` groups) and the
  ``sensitive_records`` mirror captured when spans were derived
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from jaenys import span_member_digest, span_version_member_digest


def _write_test_witness(primary_db: Path, span_db: Path) -> None:
    """Record receipts for the synthetic span tables built by test helpers."""

    if not primary_db.exists():
        return
    try:
        with closing(sqlite3.connect(span_db)) as span_conn:
            tables = {
                row[0].lower()
                for row in span_conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
            }
            members: set[int] = set()
            if "span_members" in tables:
                members.update(
                    row[0] for row in span_conn.execute("SELECT record_id FROM span_members")
                )
            if "sensitive_records" in tables:
                columns = {
                    row[1].lower()
                    for row in span_conn.execute("PRAGMA table_info(sensitive_records)")
                }
                if {"record_id", "copy_reason"} <= columns:
                    members.update(
                        row[0]
                        for row in span_conn.execute(
                            "SELECT record_id FROM sensitive_records WHERE copy_reason = 'span'"
                        )
                    )
            version_pairs: set[tuple[int, int]] = set()
            if {"span_members", "spans"} <= tables:
                version_pairs.update(
                    (row[0], row[1])
                    for row in span_conn.execute(
                        "SELECT s.source_version_id, m.record_id "
                        "FROM span_members m JOIN spans s ON s.span_id = m.span_id"
                    )
                )
            member_digest = span_member_digest(members)
            version_digest = span_version_member_digest(version_pairs) if version_pairs else None
    except Exception:
        # Corruption tests deliberately build unreadable shapes. Let the
        # production reader report that corruption instead of failing here.
        return

    with closing(sqlite3.connect(primary_db)) as primary_conn:
        primary_conn.execute(
            "CREATE TABLE IF NOT EXISTS span_store_meta ("
            "layer TEXT PRIMARY KEY, member_count INTEGER NOT NULL, "
            "member_digest TEXT NOT NULL, derived_at TEXT NOT NULL)"
        )
        primary_conn.execute(
            "INSERT OR REPLACE INTO span_store_meta VALUES ('span', ?, ?, 'test')",
            (len(members), member_digest),
        )
        if version_pairs:
            primary_conn.execute(
                "INSERT OR REPLACE INTO span_store_meta VALUES ('span_versioned', ?, ?, 'test')",
                (len(version_pairs), version_digest),
            )
        else:
            primary_conn.execute("DELETE FROM span_store_meta WHERE layer = 'span_versioned'")
        primary_conn.commit()


def build_primary_db(path: Path, flags: list[int]) -> list[int]:
    """Create the primary store with one record per flag; return record ids."""

    ids: list[int] = []
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS records ("
            "record_id INTEGER PRIMARY KEY,"
            "sender TEXT NOT NULL,"
            "sent_at TEXT NOT NULL,"
            "body TEXT NOT NULL,"
            "sensitive INTEGER NOT NULL DEFAULT 0)"
        )
        for index, flag in enumerate(flags, start=1):
            cursor = conn.execute(
                "INSERT INTO records (sender, sent_at, body, sensitive) VALUES (?, ?, ?, ?)",
                (
                    "agent_a" if index % 2 else "customer_b",
                    f"2024-01-01 10:{index:02d}:00",
                    f"synthetic ticket line {index}",
                    flag,
                ),
            )
            ids.append(cursor.lastrowid)
        conn.commit()
    return ids


def create_span_member_table(
    span_db: Path,
    record_ids: list[int],
    *,
    span_id: int = 1,
    version_id: int | None = None,
) -> None:
    """Create the member-table span shape (+ optional versioned group)."""

    with closing(sqlite3.connect(span_db)) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS span_members ("
            "span_id INTEGER NOT NULL,"
            "record_id INTEGER NOT NULL,"
            "position INTEGER NOT NULL,"
            "PRIMARY KEY (span_id, record_id))"
        )
        conn.executemany(
            "INSERT INTO span_members VALUES (?, ?, ?)",
            [
                (span_id, record_id, position)
                for position, record_id in enumerate(record_ids, start=1)
            ],
        )
        if version_id is not None:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS spans ("
                "span_id INTEGER PRIMARY KEY,"
                "source_version_id INTEGER NOT NULL)"
            )
            conn.execute(
                "INSERT OR IGNORE INTO spans VALUES (?, ?)",
                (span_id, version_id),
            )
        conn.commit()


def create_mirror_table(
    span_db: Path,
    *,
    flagged_ids: list[int] = (),
    span_ids: list[int] = (),
    modern: bool = True,
) -> None:
    """Create the mirror table.

    ``modern=True`` includes the ``source_flag`` column needed for freshness
    verification; ``modern=False`` builds the legacy span-only shape.
    """

    with closing(sqlite3.connect(span_db)) as conn:
        if modern:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS sensitive_records ("
                "record_id INTEGER NOT NULL,"
                "copy_reason TEXT NOT NULL,"
                "source_flag INTEGER NOT NULL DEFAULT 1)"
            )
            conn.executemany(
                "INSERT INTO sensitive_records VALUES (?, 'flagged', 1)",
                [(record_id,) for record_id in flagged_ids],
            )
            conn.executemany(
                "INSERT INTO sensitive_records VALUES (?, 'span', 1)",
                [(record_id,) for record_id in span_ids],
            )
        else:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS sensitive_records ("
                "record_id INTEGER NOT NULL,"
                "copy_reason TEXT NOT NULL)"
            )
            conn.executemany(
                "INSERT INTO sensitive_records VALUES (?, 'span')",
                [(record_id,) for record_id in span_ids],
            )
        conn.commit()
    _write_test_witness(span_db.with_name("primary.db"), span_db)


@pytest.fixture()
def store_pair(tmp_path: Path) -> tuple[Path, Path]:
    """(primary_db, span_db) paths; span store starts as a 0-byte placeholder."""

    primary = tmp_path / "primary.db"
    span = tmp_path / "span.db"
    span.touch()
    return primary, span
