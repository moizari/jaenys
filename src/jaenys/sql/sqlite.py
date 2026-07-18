"""SQLite conveniences for the SQL backend.

SQLite is the reference engine: it ships with Python, so these helpers
provide path-based ergonomics -- open a read-only connection from a file
path, treat a missing or zero-byte span store as "no span layer yet", and
reach the span store from the primary connection via ``ATTACH DATABASE``.

It also carries the write half of the caller-owned derivation step for the
reference engine: :func:`write_flags` (the detector's write-back) and
:func:`write_span_layer` (span members + the flag-mirror snapshot), fed by
:mod:`jaenys.derivation` or any hand-rolled
:class:`~jaenys.derivation.DerivedLayers`.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import sqlite3
import stat
import tempfile
from collections.abc import Mapping
from contextlib import ExitStack, closing, contextmanager, suppress
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

from ..core import (
    DEFAULT_MAPPING,
    SchemaMapping,
    Guard,
    RedactionDriftError,
    coerce_record_id,
    refusal_details,
    span_member_digest,
    validate_name,
)
from ..derivation import DerivationSourceSnapshot, DerivedLayers, _normalized_moment
from .dialects import SQLITE
from .guard import (
    META_COUNT_COLUMN,
    META_DERIVED_AT_COLUMN,
    META_DIGEST_COLUMN,
    META_LAYER_COLUMN,
    META_LAYER_SPAN,
    AttachedGuard,
    _assert_attached_flag_layer_current,
    _assert_drift_witness_satisfied,
    _assert_versioned_witness_satisfied,
    _assert_primary_flags_well_formed,
    _assert_primary_ids_well_formed,
    _mirror_flagged_ids,
    _read_span_ids,
    _refuse_unavailable_span_layer,
    _scan_primary_rows,
    _span_group_versions,
    span_sources,
)
from . import guard as _guard

__all__ = [
    "open_readonly",
    "usable_span_db",
    "load_guard",
    "attached_guard",
    "status",
    "inspect",
    "write_flags",
    "write_span_layer",
    "rebuild_layers",
    "RebuildReport",
    "guarded_read",
    "DEFAULT_ATTACH_NAME",
]

DEFAULT_ATTACH_NAME = "span_store"


def _main_relation(table_name: str) -> str:
    """Quote a table in SQLite's primary database."""

    return f"{SQLITE.quote_identifier('main')}.{SQLITE.quote_identifier(table_name)}"


@dataclass(frozen=True)
class RebuildReport:
    """Counts-only result of a staged SQLite layer rebuild."""

    flagged_records: int
    span_members: int
    sessions: int
    layers_in_sync: bool


@contextmanager
def guarded_read(
    conn: sqlite3.Connection,
    span_db_path: Path | str,
    *,
    mapping: SchemaMapping = DEFAULT_MAPPING,
    attach_name: str = DEFAULT_ATTACH_NAME,
) -> Iterator[AttachedGuard]:
    """Yield a verified SQLite guard inside one read transaction.

    The transaction begins before the guard checks freshness and stays open
    through the caller's query, so verification and serving share one SQLite
    snapshot.  The context never commits caller writes and rolls back only
    the read transaction it opened.
    """

    with attached_guard(conn, span_db_path, mapping=mapping, attach_name=attach_name) as guard:
        yield guard


def open_readonly(db_path: Path | str) -> sqlite3.Connection:
    """Open a SQLite database read-only for serve-path use."""

    try:
        path = Path(db_path)
        if not path.exists():
            raise RedactionDriftError(f"{path} not found.")
        return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    except RedactionDriftError:
        raise
    except Exception:
        raise RedactionDriftError(
            "the SQLite database path is unreadable; refusing normal output."
        ) from None


def usable_span_db(path: Path | str) -> bool:
    """A missing or zero-byte file is treated as "no span layer yet"."""

    try:
        path = Path(path)
        return path.exists() and path.stat().st_size > 0
    except Exception:
        raise RedactionDriftError(
            "the span store path is inaccessible; refusing normal output."
        ) from None


def load_guard(
    span_db_path: Path | str,
    *,
    mapping: SchemaMapping = DEFAULT_MAPPING,
) -> Guard:
    """Materialize a guard from a span-store file path, read-only.

    Missing or zero-byte span-store files yield a not-ready guard. Any
    guarded serve verification refuses until a complete span layer has been
    published, including when the primary store currently has no flags. A
    non-empty file without the complete span layer (no flag mirror) refuses
    during load because a damaged store must not pass as a fresh one.
    Freshness re-verification reopens the path in a stable read snapshot, so
    later store changes are seen without mixing queries from two publishes.
    It also re-reads the full member set alongside the mirror, so a span
    re-derivation with unchanged flags is still caught as membership drift.
    """

    try:
        path = Path(span_db_path).resolve()
    except Exception:
        raise RedactionDriftError(
            "span store path is inaccessible; refusing normal output."
        ) from None
    origin = str(path)

    def _refresh() -> tuple[bool, tuple[str, ...], frozenset[int] | None, frozenset[int] | None]:
        if not usable_span_db(path):
            return False, (), None, None
        try:
            with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as conn:
                with _guard.sql_read_snapshot(conn, dialect=SQLITE):
                    sources = span_sources(conn, mapping=mapping, dialect=SQLITE)
                    mirror = _mirror_flagged_ids(conn, mapping=mapping, dialect=SQLITE)
                    _span_group_versions(conn, sources=sources, mapping=mapping, dialect=SQLITE)
                    members = frozenset(
                        _read_span_ids(conn, sources=sources, mapping=mapping, dialect=SQLITE)
                    )
                    if mirror is None:
                        raise RedactionDriftError(
                            f"span store {origin} has no complete flagged-record mirror; "
                            "rebuild the span derivation layer before serving."
                        )
        except (OSError, sqlite3.DatabaseError):
            raise RedactionDriftError(
                f"span store {origin} is unreadable; refusing normal output."
            ) from None
        return True, sources, mirror, members

    ready, sources, _, members = _refresh()
    return Guard(
        span_member_ids=members if members is not None else frozenset(),
        span_layer_ready=ready,
        span_sources=sources,
        origin=origin,
        mapping=mapping,
        _refresh=_refresh,
    )


def _attached_schema_paths(conn: sqlite3.Connection) -> dict[str, str]:
    """Map attached schema name -> its database file path (``""`` for none)."""

    try:
        return {row[1]: row[2] or "" for row in conn.execute("PRAGMA database_list")}
    except sqlite3.DatabaseError:
        raise RedactionDriftError("primary store is unreadable; refusing normal output.") from None


def _detach_database(conn: sqlite3.Connection, attach_name: str) -> None:
    """Detach one schema or return a controlled cleanup refusal."""

    try:
        conn.execute(f"DETACH DATABASE {SQLITE.quote_identifier(attach_name)}")
    except sqlite3.DatabaseError:
        raise RedactionDriftError(
            "the attached SQLite span store could not be detached; discard the connection.",
            code="sqlite_cleanup_failed",
        ) from None


def _same_database_file(existing_path: str, expected_path: Path) -> bool:
    """Compare an attached schema's file path against the expected one.

    An empty path (in-memory or temporary database) never matches.  When both
    files exist, identity is decided by ``os.path.samefile`` (device + inode),
    which is authoritative across case-insensitive filesystems (Windows and
    macOS) and through symlinks and hardlinks.  ``os.path.normcase`` alone is a
    no-op on POSIX, so it would miss case-only differences on a case-insensitive
    macOS volume.  When a file is absent (for example the real span store has not
    been created yet), fall back to comparing resolved paths, case-folded via
    ``os.path.normcase`` for Windows.
    """

    if not existing_path:
        return False
    try:
        if os.path.exists(existing_path) and expected_path.exists():
            return os.path.samefile(existing_path, expected_path)
    except OSError:
        pass
    try:
        resolved_existing = Path(existing_path).resolve()
    except OSError:
        return False
    return os.path.normcase(str(resolved_existing)) == os.path.normcase(str(expected_path))


def _remove_impostor_attach_file(bound_path: str, *, real_span_path: Path) -> None:
    """Delete a zero-byte file a literal-path ATTACH created instead of binding.

    A connection without ``uri=True`` treats the ``file:...?mode=ro`` URI as a
    literal path and on POSIX may create a zero-byte file by that name.  A
    zero-byte file whose name carries the URI query suffix is never real data,
    so it is removed; a non-empty file, or one that resolves to the real span
    path, is left untouched.
    """

    if not bound_path:
        return
    candidate = Path(bound_path)
    if "?mode=ro" not in candidate.name:
        return
    if _same_database_file(bound_path, real_span_path):
        return
    with suppress(OSError):
        if candidate.is_file() and candidate.stat().st_size == 0:
            candidate.unlink()


def _begin_sqlite_read(conn: sqlite3.Connection) -> None:
    try:
        conn.execute("BEGIN")
        conn.execute("PRAGMA defer_foreign_keys = ON")
        marker = conn.execute("PRAGMA defer_foreign_keys").fetchone()
        if not _guard._sqlite_transaction_marker_active(marker):
            raise sqlite3.DatabaseError
    except sqlite3.DatabaseError:
        if conn.in_transaction:
            with suppress(Exception):
                _guard._rollback_owned_transaction(conn)
        raise RedactionDriftError(
            "primary store could not start a guarded read; refusing normal output."
        ) from None


def _assert_sqlite_read_active(conn: sqlite3.Connection) -> None:
    try:
        active = conn.in_transaction
    except sqlite3.Error:
        # A closed connection raises here instead of reporting False.
        active = False
    if not active:
        raise RedactionDriftError(
            "the guarded SQLite read transaction is no longer active; start a new guarded read.",
            code="sql_snapshot_missing",
        )
    try:
        marker = conn.execute("PRAGMA defer_foreign_keys").fetchone()
    except sqlite3.Error:
        marker = None
    if not _guard._sqlite_transaction_marker_active(marker):
        raise RedactionDriftError(
            "the guarded SQLite read transaction ended or was replaced; start a new guarded read.",
            code="sql_snapshot_missing",
        )


def _assert_attached_layer_current(
    conn: sqlite3.Connection,
    *,
    mapping: SchemaMapping,
    namespace: str,
    origin: str,
    expected_sources: tuple[str, ...],
    expected_versions: frozenset[int] | None,
    expected_version_receipt: bool,
) -> None:
    """Recheck every value captured by an attached SQLite guard."""

    _assert_sqlite_read_active(conn)
    try:
        record_ids = _scan_primary_rows(conn, mapping=mapping, dialect=SQLITE)
        current_sources = span_sources(
            conn,
            mapping=mapping,
            dialect=SQLITE,
            namespace=namespace,
        )
        if current_sources != expected_sources:
            raise RedactionDriftError(
                "the span layer shape changed after verification; start a new guarded read.",
                code="sql_snapshot_changed",
            )
        _assert_attached_flag_layer_current(
            conn,
            mapping=mapping,
            dialect=SQLITE,
            namespace=namespace,
            sources=current_sources,
        )
        _assert_drift_witness_satisfied(
            conn,
            mapping=mapping,
            dialect=SQLITE,
            namespace=namespace,
            sources=current_sources,
            origin=origin,
            record_ids=record_ids,
        )
        current_versions = _span_group_versions(
            conn,
            sources=current_sources,
            mapping=mapping,
            dialect=SQLITE,
            namespace=namespace,
        )
        if current_versions != expected_versions:
            raise RedactionDriftError(
                "the span layer versions changed after verification; start a new guarded read.",
                code="sql_snapshot_changed",
            )
        current_version_receipt = _assert_versioned_witness_satisfied(
            conn,
            mapping=mapping,
            dialect=SQLITE,
            namespace=namespace,
            sources=current_sources,
            origin=origin,
        )
        if current_version_receipt != expected_version_receipt:
            raise RedactionDriftError(
                "the span layer receipt changed after verification; start a new guarded read.",
                code="sql_snapshot_changed",
            )
    except RedactionDriftError:
        raise
    except sqlite3.DatabaseError:
        raise RedactionDriftError(
            f"span store {origin} is unreadable; refusing normal output."
        ) from None


@contextmanager
def attached_guard(
    conn: sqlite3.Connection,
    span_db_path: Path | str,
    *,
    mapping: SchemaMapping = DEFAULT_MAPPING,
    attach_name: str = DEFAULT_ATTACH_NAME,
) -> Iterator[AttachedGuard]:
    """Attach the span store read-only and yield an anti-join guard.

    The primary connection should be opened with URI support (for example
    through :func:`open_readonly`).  If the span store is missing or still a
    zero-byte placeholder, the context refuses before yielding. An absent
    span layer cannot prove that no group-derived exclusions are missing,
    even when the primary store currently has no flags. An attached span
    store is likewise verified against the recorded witness's member digest.

    If ``attach_name`` is already attached on this connection, its bound file
    is verified against ``span_db_path`` rather than trusted blindly: a
    mismatch (including an in-memory/temporary attachment with no file path)
    refuses instead of silently reading the wrong database.
    """

    if conn.in_transaction:
        strict_refusal = _guard._sqlite_strict_autocommit_refusal(conn)
        if strict_refusal is not None:
            raise strict_refusal
        raise RedactionDriftError(
            "attached_guard requires a connection with no active transaction; "
            "finish it before starting a guarded read.",
            code="guarded_read_transaction_active",
        )
    try:
        path = Path(span_db_path).resolve()
    except Exception:
        raise RedactionDriftError(
            "span store path is inaccessible; refusing normal output."
        ) from None
    validate_name(attach_name, kind="attach name")

    if not usable_span_db(path):
        # A missing or zero-byte span store always refuses, even with zero
        # flags. The read below only picks the most specific refusal: corrupt
        # primary data, live flags, or a recorded drift witness.
        _begin_sqlite_read(conn)
        try:
            _scan_primary_rows(conn, mapping=mapping, dialect=SQLITE)
            _refuse_unavailable_span_layer(conn, mapping=mapping, dialect=SQLITE, origin=str(path))
        except sqlite3.DatabaseError:
            raise RedactionDriftError(
                "primary store is unreadable; refusing normal output."
            ) from None
        finally:
            # The refusal above is the reported outcome, so a failed cleanup
            # does not replace it.
            with suppress(sqlite3.Error, RuntimeError):
                if conn.in_transaction:
                    _guard._rollback_owned_transaction(conn)

    attached_paths = _attached_schema_paths(conn)
    attached_name = next(
        (name for name in attached_paths if name.casefold() == attach_name.casefold()),
        None,
    )
    attached_here = attached_name is None
    if attached_here:
        try:
            conn.execute(
                f"ATTACH DATABASE ? AS {SQLITE.quote_identifier(attach_name)}",
                (f"{path.as_uri()}?mode=ro",),
            )
        except sqlite3.DatabaseError:
            # The read-only attach uses a URI filename, which a connection
            # opened without uri=True treats as a literal (nonexistent) file
            # path.  Probe the span store directly so the refusal blames the
            # actual culprit instead of a perfectly readable span store.  The
            # probe must read the header: SELECT 1 is a constant that never
            # touches the file, so a corrupt store would slip through and be
            # misreported.  Reading sqlite_master forces the header to parse,
            # which is where SQLite builds that defer ATTACH-time validation
            # raise "file is not a database".
            try:
                with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as probe:
                    probe.execute("SELECT count(*) FROM sqlite_master").fetchone()
            except sqlite3.DatabaseError:
                raise RedactionDriftError(
                    f"span store {path} is unreadable; refusing normal output."
                ) from None
            raise RedactionDriftError(
                f"could not attach span store {path}: the primary connection does not "
                "accept URI filenames; open it with sqlite3.connect(..., uri=True) or "
                "jaenys.sql.sqlite.open_readonly."
            ) from None
        # A non-URI connection may also "succeed" by opening (even creating) a
        # file literally named ``file:...?mode=ro`` instead of the span store.
        # Serving against that empty impostor would silently drop the whole
        # span layer, so verify what actually got bound before trusting it.
        bound_path = _attached_schema_paths(conn).get(attach_name, "")
        if not _same_database_file(bound_path, path):
            _detach_database(conn, attach_name)
            _remove_impostor_attach_file(bound_path, real_span_path=path)
            raise RedactionDriftError(
                f"could not attach span store {path}: the primary connection does not "
                "accept URI filenames; open it with sqlite3.connect(..., uri=True) or "
                "jaenys.sql.sqlite.open_readonly."
            )
    elif not _same_database_file(attached_paths[attached_name], path):
        raise RedactionDriftError(
            f"attach name {attach_name!r} is already bound to a different database on "
            "this connection; refusing to read the wrong span store."
        )
    body_failed = False
    try:
        _begin_sqlite_read(conn)
        try:
            record_ids = _scan_primary_rows(conn, mapping=mapping, dialect=SQLITE)
            sources = span_sources(conn, mapping=mapping, dialect=SQLITE, namespace=attach_name)
            _assert_attached_flag_layer_current(
                conn, mapping=mapping, dialect=SQLITE, namespace=attach_name, sources=sources
            )
            _assert_drift_witness_satisfied(
                conn,
                mapping=mapping,
                dialect=SQLITE,
                namespace=attach_name,
                sources=sources,
                origin=str(path),
                record_ids=record_ids,
            )
            span_versions = _span_group_versions(
                conn, sources=sources, mapping=mapping, dialect=SQLITE, namespace=attach_name
            )
            version_receipt_verified = _assert_versioned_witness_satisfied(
                conn,
                mapping=mapping,
                dialect=SQLITE,
                namespace=attach_name,
                sources=sources,
                origin=str(path),
            )
        except RedactionDriftError:
            raise
        except sqlite3.DatabaseError:
            raise RedactionDriftError(
                f"span store {path} is unreadable; refusing normal output."
            ) from None
        yield AttachedGuard(
            namespace=attach_name,
            span_sources=sources,
            span_layer_ready=True,
            mapping=mapping,
            dialect=SQLITE,
            span_versions=span_versions,
            version_receipt_verified=version_receipt_verified,
            _snapshot_check=lambda: _assert_attached_layer_current(
                conn,
                mapping=mapping,
                namespace=attach_name,
                origin=str(path),
                expected_sources=sources,
                expected_versions=span_versions,
                expected_version_receipt=version_receipt_verified,
            ),
            _connection=conn,
            _active_check=lambda: _assert_sqlite_read_active(conn),
        )
    except BaseException:
        body_failed = True
        raise
    finally:
        cleanup_failed = False
        try:
            if conn.in_transaction:
                _guard._rollback_owned_transaction(conn)
        except (sqlite3.DatabaseError, RuntimeError):
            cleanup_failed = True
        if attached_here:
            try:
                _detach_database(conn, attach_name)
            except RedactionDriftError:
                cleanup_failed = True
        if cleanup_failed and not body_failed:
            raise RedactionDriftError(
                "the SQLite guarded read could not be closed cleanly; discard the connection.",
                code="sqlite_cleanup_failed",
            ) from None


@contextmanager
def _writable_connection(target: Path | str | sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Yield a writable connection; open (and later close) it when given a path."""

    if isinstance(target, sqlite3.Connection):
        if target.in_transaction:
            # The writers commit their own transaction on success; a
            # transaction the caller already had open would be committed
            # along with it as a silent side effect.
            raise RedactionDriftError(
                "layer writers need a connection with no active transaction; "
                "commit or roll back before writing.",
                code="writer_transaction_active",
            )
        yield target
        return
    try:
        conn = sqlite3.connect(Path(target))
    except Exception:
        raise RedactionDriftError(
            "the SQLite target is not writable; nothing was changed."
        ) from None
    try:
        yield conn
    finally:
        conn.close()


@contextmanager
def _writer_transaction(conn: sqlite3.Connection) -> Iterator[None]:
    """Own one immediate write transaction and end it in every connection mode.

    ``with conn:`` does nothing on a connection opened with
    ``autocommit=True``: the explicit BEGIN would stay open and hold the write
    lock, and the changes would be neither committed nor rolled back until
    the connection closed. Commit or roll back here instead, and send the
    statement directly when the driver method has no effect.
    """

    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
        conn.commit()
        if conn.in_transaction:
            conn.execute("COMMIT")
    except BaseException:
        try:
            if conn.in_transaction:
                _guard._rollback_owned_transaction(conn)
        except (sqlite3.Error, RuntimeError):
            raise RedactionDriftError(
                "the layer write could not be rolled back; discard the SQLite connection.",
                code="sqlite_cleanup_failed",
            ) from None
        raise


def _verify_derivation_source(
    conn: sqlite3.Connection,
    layers: DerivedLayers,
    *,
    mapping: SchemaMapping,
    expected_snapshot: DerivationSourceSnapshot | None = None,
) -> list[dict[str, Any]]:
    """Verify the exact ordered source rows inside the publish transaction."""

    snapshot = expected_snapshot or layers.source_snapshot
    if snapshot is None:
        raise RedactionDriftError(
            "the derivation has no source snapshot; derive the layers again before publishing.",
            code="source_snapshot_missing",
        )
    if snapshot.fields[0] != mapping.record_id_column:
        raise RedactionDriftError(
            "the derivation source id field does not match the configured record id column.",
            code="source_snapshot_changed",
        )
    if snapshot.flag_key is None:
        raise RedactionDriftError(
            "the derivation source snapshot has no live flag field; read the configured "
            "flag column before rebuilding layers.",
            code="source_snapshot_missing",
        )
    if snapshot.flag_key != mapping.flag_column:
        raise RedactionDriftError(
            "the derivation source flag field does not match the configured flag column.",
            code="source_snapshot_changed",
        )
    table = _main_relation(mapping.record_table)
    quoted_fields = [SQLITE.quote_identifier(field_name) for field_name in snapshot.fields]
    id_field = snapshot.fields[0]
    normalized_time_order = snapshot.at_key is not None and snapshot.order_keys == (
        snapshot.at_key,
        id_field,
    )
    query_order_keys = (id_field,) if normalized_time_order else snapshot.order_keys
    order_by = ", ".join(SQLITE.quote_identifier(field_name) for field_name in query_order_keys)
    try:
        raw_rows = conn.execute(
            f"SELECT {', '.join(quoted_fields)} FROM {table} ORDER BY {order_by}"
        ).fetchall()
    except sqlite3.DatabaseError:
        raise RedactionDriftError(
            "the primary source fields cannot be read; rerun derivation with the "
            "configured mapping.",
            code="source_snapshot_changed",
        ) from None
    ordered_rows: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    id_keyed_rows: list[tuple[int, dict[str, Any]]] = []
    for raw_row in raw_rows:
        row = dict(zip(snapshot.fields, raw_row))
        record_id = coerce_record_id(row[snapshot.fields[0]], origin=mapping.record_table)
        if record_id in seen_ids:
            raise RedactionDriftError(
                "the primary source contains duplicate record ids; refusing layer publication."
            )
        seen_ids.add(record_id)
        ordered_rows.append(row)
        id_keyed_rows.append((record_id, row))
    if snapshot.order_keys == (id_field,):
        # SQL sorts ids stored as text as strings ("10" before "2"). Derivation
        # contiguity must follow the integer record order, so an id-only order
        # is applied to the converted ids, exactly as the console sorts them.
        id_keyed_rows.sort(key=lambda item: item[0])
        ordered_rows = [row for _record_id, row in id_keyed_rows]
    if normalized_time_order:
        timed_rows: list[tuple[datetime, int, dict[str, Any]]] = []
        awareness: bool | None = None
        for index, row in enumerate(ordered_rows, start=1):
            moment = _normalized_moment(row, snapshot.at_key, index=index)
            current_awareness = moment.utcoffset() is not None
            if awareness is not None and current_awareness != awareness:
                raise RedactionDriftError(
                    f"timestamp column {snapshot.at_key!r} mixes timezone-aware and "
                    "timezone-naive values; make the timestamps consistent before rebuilding",
                    code="source_snapshot_changed",
                )
            awareness = current_awareness
            record_id = coerce_record_id(row[id_field], origin=mapping.record_table)
            timed_rows.append((moment, record_id, row))
        timed_rows.sort(key=lambda item: (item[0], item[1]))
        ordered_rows = [item[2] for item in timed_rows]
    snapshot.verify_rows(ordered_rows)
    return ordered_rows


def write_flags(
    primary: Path | str | sqlite3.Connection,
    flagged_ids: Iterable[int] | DerivedLayers,
    *,
    mapping: SchemaMapping = DEFAULT_MAPPING,
) -> None:
    """Replace the live flag layer: ``flagged_ids`` -> 1, every other row -> 0.

    This is the detector's write-back half.  Pair it with
    :func:`write_span_layer` from the same derivation so the mirror written
    there matches the flags written here; flags written alone leave the
    span store stale, and the guard will refuse (by design) until the span
    layer is re-derived.

    Prefer passing the whole :class:`~jaenys.derivation.DerivedLayers`
    (the same object :func:`write_span_layer` takes): the flags are then taken
    from ``layers.flagged_ids`` AND the **drift witness** -- span-member
    count + digest under ``mapping.meta_table`` -- is recorded in the same
    transaction.  The witness is what makes a lost or emptied span store
    refuse even when zero records are flagged.  Passing bare ids writes flags
    only and clears any existing span witness in the same transaction. Bare
    ids carry no source snapshot or span membership, so they cannot prove a
    complete derivation. Guarded serving remains refused until
    :func:`rebuild_layers` publishes the matching flags, span layer, mirror,
    and witness.

    The whole update is one transaction: on any failure -- including a
    flagged id that matches no record, which would otherwise desync the
    layers invisibly -- nothing is changed.
    """

    _guard._assert_mapping_roles_distinct(mapping, SQLITE)
    layers = flagged_ids if isinstance(flagged_ids, DerivedLayers) else None
    source_ids: Iterable[int] = layers.flagged_ids if layers is not None else flagged_ids
    if layers is None and isinstance(source_ids, (str, bytes, bytearray, Mapping)):
        raise RedactionDriftError(
            "write_flags needs a collection of record ids; nothing was changed."
        )
    try:
        ids = sorted(
            {coerce_record_id(record_id, origin="write_flags") for record_id in source_ids}
        )
    except RedactionDriftError:
        raise
    except Exception:
        raise RedactionDriftError(
            "write_flags needs a collection of record ids; nothing was changed."
        ) from None
    table = _main_relation(mapping.record_table)
    id_column = SQLITE.quote_identifier(mapping.record_id_column)
    flag_column = SQLITE.quote_identifier(mapping.flag_column)
    with _writable_connection(primary) as conn:
        try:
            with _writer_transaction(conn):
                _assert_primary_ids_well_formed(conn, mapping=mapping, dialect=SQLITE)
                expected_after: DerivationSourceSnapshot | None = None
                if layers is not None:
                    source_rows = _verify_derivation_source(conn, layers, mapping=mapping)
                    expected_rows = [dict(row) for row in source_rows]
                    for row in expected_rows:
                        row[mapping.flag_column] = int(
                            coerce_record_id(row[mapping.record_id_column]) in layers.flagged_ids
                        )
                    expected_after = DerivationSourceSnapshot.from_rows(
                        expected_rows,
                        id_key=layers.source_snapshot.fields[0],
                        text_key=layers.source_snapshot.fields[1],
                        at_key=layers.source_snapshot.at_key,
                        flag_key=layers.source_snapshot.flag_key,
                        order_keys=layers.source_snapshot.order_keys,
                    )
                conn.execute(f"UPDATE {table} SET {flag_column} = 0")
                if ids:
                    cursor = conn.executemany(
                        f"UPDATE {table} SET {flag_column} = 1 WHERE {id_column} = ?",
                        [(record_id,) for record_id in ids],
                    )
                    if cursor.rowcount < len(ids):
                        raise RedactionDriftError(
                            f"write_flags: {len(ids) - cursor.rowcount} flagged id(s) match no "
                            f"record in {mapping.record_table}; nothing was changed."
                        )
                    if cursor.rowcount > len(ids):
                        # Unreachable once uniqueness is proven above; kept as
                        # a last line of defense.
                        raise RedactionDriftError(
                            f"write_flags: {mapping.record_id_column} values in "
                            f"{mapping.record_table} are not unique; nothing was changed."
                        )
                if mapping.meta_table is not None:
                    if layers is not None:
                        _write_drift_witness(conn, layers, mapping=mapping)
                    elif _guard.table_exists(conn, mapping.meta_table, dialect=SQLITE):
                        # Bare ids carry no span membership, so any witness left
                        # from an earlier DerivedLayers write would describe a
                        # different derivation and make a freshly rewritten span
                        # layer look stale.  Clear only the span witness row (not
                        # the table) and fall back to mirror freshness, rather
                        # than leave a contradictory record.
                        conn.execute(
                            f"DELETE FROM {_main_relation(mapping.meta_table)} "
                            f"WHERE {META_LAYER_COLUMN} = ?",
                            (META_LAYER_SPAN,),
                        )
                if layers is not None and expected_after is not None:
                    _verify_derivation_source(
                        conn,
                        layers,
                        mapping=mapping,
                        expected_snapshot=expected_after,
                    )
        except (OverflowError, sqlite3.DatabaseError):
            raise RedactionDriftError(
                "primary store is unwritable; the flag layer was not changed."
            ) from None


def _write_drift_witness(
    conn: sqlite3.Connection, layers: DerivedLayers, *, mapping: SchemaMapping
) -> None:
    """Record the span derivation (count + digest) in the primary store.

    Runs inside write_flags' transaction.  A same-named table with a foreign
    shape fails the INSERT and rolls the whole write back -- rename via
    ``mapping.meta_table`` or set it to None.
    """

    meta = _main_relation(mapping.meta_table)
    members = layers.span_member_ids
    conn.execute(
        f"CREATE TABLE IF NOT EXISTS {meta} ("
        f"{META_LAYER_COLUMN} TEXT PRIMARY KEY,"
        f"{META_COUNT_COLUMN} INTEGER NOT NULL,"
        f"{META_DIGEST_COLUMN} TEXT NOT NULL,"
        f"{META_DERIVED_AT_COLUMN} TEXT NOT NULL)"
    )
    conn.execute(f"DELETE FROM {meta} WHERE {META_LAYER_COLUMN} = ?", (META_LAYER_SPAN,))
    conn.execute(
        f"INSERT INTO {meta} VALUES (?, ?, ?, ?)",
        (
            META_LAYER_SPAN,
            len(members),
            span_member_digest(members),
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
        ),
    )


def _create_lookup_index(
    conn: sqlite3.Connection, table_name: str, quoted_columns: tuple[str, ...]
) -> None:
    """Index a span-layer table by record id; dropping the table drops it."""

    index = _main_relation(f"jaenys_{table_name}_by_record")
    table = SQLITE.quote_identifier(table_name)
    conn.execute(f"CREATE INDEX IF NOT EXISTS {index} ON {table} ({', '.join(quoted_columns)})")


def write_span_layer(
    span_store: Path | str | sqlite3.Connection,
    layers: DerivedLayers,
    *,
    mapping: SchemaMapping = DEFAULT_MAPPING,
) -> None:
    """Rebuild the span store from a derivation: members + mirror snapshot.

    Drops and recreates the span-member table and the mirror table in one
    transaction.  The mirror rows written here are the freshness witness
    the guard verifies against, so re-run the derivation and this write
    after every flag change. Reload reusable path guards afterwards; the
    two-connection filtering helper builds a fresh guard for each call.

    ``layers.flagged_ids`` becomes the mirror's flag snapshot: it must be
    exactly what :func:`write_flags` wrote to the primary store (use the
    same :class:`~jaenys.derivation.DerivedLayers` for both calls).
    """

    if not isinstance(layers, DerivedLayers):
        raise RedactionDriftError("layers must be a DerivedLayers instance; nothing was changed.")
    _guard._assert_mapping_roles_distinct(mapping, SQLITE)
    members_table = _main_relation(mapping.span_member_table)
    member_id_column = SQLITE.quote_identifier(mapping.span_member_id_column)
    group_id_column = SQLITE.quote_identifier(mapping.span_group_id_column)
    mirror_table = _main_relation(mapping.mirror_table)
    mirror_id_column = SQLITE.quote_identifier(mapping.mirror_id_column)
    reason_column = SQLITE.quote_identifier(mapping.mirror_reason_column)
    flag_column = SQLITE.quote_identifier(mapping.mirror_flag_column)
    with _writable_connection(span_store) as conn:
        try:
            with _writer_transaction(conn):
                # This reference writer produces a non-versioned layer, so a
                # stale version-group table must not survive to be read later
                # as a live versioned source.
                if mapping.span_group_table is not None:
                    conn.execute(f"DROP TABLE IF EXISTS {_main_relation(mapping.span_group_table)}")
                conn.execute(f"DROP TABLE IF EXISTS {members_table}")
                conn.execute(
                    f"CREATE TABLE {members_table} ("
                    f"{group_id_column} INTEGER NOT NULL,"
                    f"{member_id_column} INTEGER NOT NULL,"
                    f"position INTEGER NOT NULL,"
                    f"PRIMARY KEY ({group_id_column}, {member_id_column}))"
                )
                for span_id, session in enumerate(layers.sessions, start=1):
                    conn.executemany(
                        f"INSERT INTO {members_table} VALUES (?, ?, ?)",
                        [
                            (span_id, member_id, position)
                            for position, member_id in enumerate(session.member_ids, start=1)
                        ],
                    )
                conn.execute(f"DROP TABLE IF EXISTS {mirror_table}")
                conn.execute(
                    f"CREATE TABLE {mirror_table} ("
                    f"{mirror_id_column} INTEGER NOT NULL,"
                    f"{reason_column} TEXT NOT NULL,"
                    f"{flag_column} INTEGER NOT NULL DEFAULT 1)"
                )
                conn.executemany(
                    f"INSERT INTO {mirror_table} VALUES (?, ?, 1)",
                    [
                        (record_id, mapping.reason_flagged)
                        for record_id in sorted(layers.flagged_ids)
                    ],
                )
                conn.executemany(
                    f"INSERT INTO {mirror_table} VALUES (?, ?, 1)",
                    [
                        (record_id, mapping.reason_span)
                        for record_id in sorted(layers.span_member_ids)
                    ],
                )
                # The anti-join looks up one record id at a time in both
                # tables, and SQLite would scan the whole table for each row.
                _create_lookup_index(conn, mapping.span_member_table, (member_id_column,))
                _create_lookup_index(conn, mapping.mirror_table, (mirror_id_column, reason_column))
        except (OverflowError, sqlite3.DatabaseError):
            raise RedactionDriftError(
                "span store is unwritable; the span layer was not changed."
            ) from None


def _preflight_primary_rebuild(
    primary_path: Path, layers: DerivedLayers, *, mapping: SchemaMapping
) -> None:
    """Validate the primary write before a staged span store is published."""

    if mapping.meta_table is None:
        raise RedactionDriftError(
            "a layer rebuild requires a drift witness table; nothing was changed.",
            code="witness_unavailable",
        )
    try:
        with closing(sqlite3.connect(primary_path)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                _assert_primary_ids_well_formed(conn, mapping=mapping, dialect=SQLITE)
                _assert_primary_flags_well_formed(conn, mapping=mapping, dialect=SQLITE)
                table = _main_relation(mapping.record_table)
                id_column = SQLITE.quote_identifier(mapping.record_id_column)
                _verify_derivation_source(conn, layers, mapping=mapping)
                missing = 0
                for record_id in layers.flagged_ids:
                    row = conn.execute(
                        f"SELECT 1 FROM {table} WHERE {id_column} = ? LIMIT 1",
                        (record_id,),
                    ).fetchone()
                    if row is None:
                        missing += 1
                if missing:
                    raise RedactionDriftError(
                        f"write_flags: {missing} flagged id(s) match no record in "
                        f"{mapping.record_table}; nothing was changed."
                    )
                if mapping.meta_table is not None and _guard.table_exists(
                    conn, mapping.meta_table, dialect=SQLITE
                ):
                    columns = _guard.table_columns(conn, mapping.meta_table, dialect=SQLITE)
                    required = {
                        META_LAYER_COLUMN,
                        META_COUNT_COLUMN,
                        META_DIGEST_COLUMN,
                        META_DERIVED_AT_COLUMN,
                    }
                    if not required <= columns:
                        raise RedactionDriftError(
                            f"{mapping.meta_table} has an incompatible layout; nothing was changed."
                        )
            finally:
                if conn.in_transaction:
                    conn.rollback()
    except RedactionDriftError:
        raise
    except (OSError, OverflowError, sqlite3.DatabaseError):
        raise RedactionDriftError(
            "primary store cannot accept a layer rebuild; nothing was changed."
        ) from None


def _same_rebuild_target(primary_path: Path, span_path: Path) -> bool:
    if os.path.normcase(str(primary_path)) == os.path.normcase(str(span_path)):
        return True
    try:
        if primary_path.exists() and span_path.exists():
            return os.path.samefile(primary_path, span_path)
    except OSError:
        raise RedactionDriftError(
            "database paths could not be compared safely; nothing was changed."
        ) from None
    return False


def _copy_posix_file_metadata(source: Path, target: Path) -> None:
    """Copy security and filesystem metadata before an atomic replacement."""

    if os.name != "posix":
        return
    source_stat = source.stat()
    os.chown(target, source_stat.st_uid, source_stat.st_gid)
    shutil.copystat(source, target)
    if all(hasattr(os, name) for name in ("listxattr", "getxattr", "setxattr", "removexattr")):
        source_names = set(os.listxattr(source))
        target_names = set(os.listxattr(target))
        for name in target_names - source_names:
            os.removexattr(target, name)
        for name in source_names:
            os.setxattr(target, name, os.getxattr(source, name))
        if set(os.listxattr(target)) != source_names or any(
            os.getxattr(target, name) != os.getxattr(source, name) for name in source_names
        ):
            raise OSError("span file extended attributes could not be preserved")
    target_stat = target.stat()
    if (
        target_stat.st_uid != source_stat.st_uid
        or target_stat.st_gid != source_stat.st_gid
        or stat.S_IMODE(target_stat.st_mode) != stat.S_IMODE(source_stat.st_mode)
    ):
        raise OSError("span file ownership or mode could not be preserved")


def _replace_database_file(source: Path, destination: Path) -> None:
    """Atomically replace a database without discarding destination metadata."""

    if os.name == "nt" and destination.exists():
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        replace_file = kernel32.ReplaceFileW
        replace_file.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_wchar_p,
            ctypes.c_wchar_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        replace_file.restype = ctypes.c_int
        if not replace_file(
            str(destination),
            str(source),
            None,
            0,
            None,
            None,
        ):
            raise ctypes.WinError(ctypes.get_last_error())
    else:
        os.replace(source, destination)
    _flush_replaced_file(destination)
    _flush_parent_directory(destination.parent)


def _flush_replaced_file(path: Path) -> None:
    """Flush replaced file data and metadata before reporting success."""

    mode = "r+b" if os.name == "nt" else "rb"
    with path.open(mode) as handle:
        os.fsync(handle.fileno())


def _flush_parent_directory(directory: Path) -> None:
    """Flush a POSIX directory so its renamed entry survives a restart."""

    if os.name != "posix":
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    descriptor = os.open(directory, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _rebuild_lock_path(database_path: Path) -> Path:
    return database_path.with_name(f".{database_path.name}.jaenys-rebuild.lock")


def _assert_single_link_span_target(span_path: Path) -> None:
    """Refuse an atomic replacement that would detach another hard-link path."""

    if not span_path.exists():
        return
    try:
        link_count = span_path.stat().st_nlink
    except OSError:
        raise RedactionDriftError(
            "the span database identity is unavailable; nothing was changed.",
            code="span_publish_failed",
        ) from None
    if link_count > 1:
        raise RedactionDriftError(
            "the span database has multiple hard links and cannot be replaced safely; "
            "nothing was changed.",
            code="span_hardlink_unsupported",
        )


def _assert_no_span_journal_sidecars(span_path: Path) -> None:
    """Refuse replacement while SQLite recovery files exist beside the span store."""

    for suffix in ("-journal", "-wal", "-shm"):
        sidecar = span_path.with_name(f"{span_path.name}{suffix}")
        try:
            os.lstat(sidecar)
        except FileNotFoundError:
            continue
        except OSError:
            raise RedactionDriftError(
                "the span database journal state is unavailable; nothing was changed.",
                code="span_publish_failed",
            ) from None
        else:
            raise RedactionDriftError(
                "the span database has SQLite journal sidecars; close every connection and "
                "checkpoint or recover it before rebuilding. Nothing was changed.",
                code="span_journal_present",
            )


def _clear_empty_wal(span_path: Path) -> None:
    """Let SQLite remove the empty WAL files a read-only connection leaves.

    Closing the last connection to a WAL-mode store removes its -wal and -shm
    files, but only when that connection could write. Every read here is
    read-only, so each one leaves an empty -wal file that would block the next
    rebuild. Opening and closing the store once cleans up. SQLite keeps the
    files while any other connection is open, and a WAL file with content is
    never touched, so the sidecar check that follows still refuses both.
    """

    try:
        if os.lstat(span_path.with_name(f"{span_path.name}-wal")).st_size != 0:
            return
        with closing(sqlite3.connect(f"{span_path.as_uri()}?mode=rw", uri=True, timeout=0)) as conn:
            conn.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()
    except (OSError, sqlite3.Error):
        return


@contextmanager
def _exclusive_rebuild_lock(lock_path: Path) -> Iterator[None]:
    """Hold one nonblocking process lock for a rebuild target."""

    try:
        handle = lock_path.open("a+b")
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
    except OSError:
        raise RedactionDriftError(
            "the layer rebuild lock is unavailable; nothing was changed.",
            code="rebuild_lock_unavailable",
        ) from None
    locked = False
    try:
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except (OSError, BlockingIOError):
            raise RedactionDriftError(
                "another layer rebuild is already using this database; nothing was changed.",
                code="rebuild_in_progress",
            ) from None
        yield
    finally:
        if locked:
            try:
                handle.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        handle.close()


@contextmanager
def _rebuild_locks(primary_path: Path, span_path: Path) -> Iterator[None]:
    lock_paths = sorted(
        {_rebuild_lock_path(primary_path), _rebuild_lock_path(span_path)},
        key=lambda path: os.path.normcase(str(path)),
    )
    with ExitStack() as stack:
        for lock_path in lock_paths:
            stack.enter_context(_exclusive_rebuild_lock(lock_path))
        yield


def rebuild_layers(
    primary_db_path: Path | str,
    span_db_path: Path | str,
    layers: DerivedLayers,
    *,
    mapping: SchemaMapping = DEFAULT_MAPPING,
) -> RebuildReport:
    """Publish one serialized SQLite layer rebuild.

    Rebuilds are serialized with a lock file beside each database
    (``.<name>.jaenys-rebuild.lock``). The files are left in place on
    purpose: deleting a lock file while another process has it open would
    let a third process lock a fresh file at the same path, and two
    rebuilds would then run at once. They hold one byte and no data.
    """

    if not isinstance(layers, DerivedLayers):
        raise RedactionDriftError("layers must be a DerivedLayers instance; nothing was changed.")
    if mapping.meta_table is None:
        raise RedactionDriftError(
            "a layer rebuild requires a drift witness table; nothing was changed.",
            code="witness_unavailable",
        )
    try:
        primary_path = Path(primary_db_path).resolve()
        span_path = Path(span_db_path).resolve()
    except Exception:
        raise RedactionDriftError("database paths are inaccessible; nothing was changed.") from None
    if _same_rebuild_target(primary_path, span_path):
        raise RedactionDriftError(
            "primary and span databases must be different files; nothing was changed."
        )
    if not primary_path.exists():
        raise RedactionDriftError(
            f"primary database {primary_path} not found; nothing was changed.",
            code="primary_store_missing",
        )
    if not span_path.parent.exists():
        raise RedactionDriftError(
            f"span database directory {span_path.parent} not found; nothing was changed.",
            code="span_store_missing",
        )
    _assert_single_link_span_target(span_path)
    _clear_empty_wal(span_path)
    _assert_no_span_journal_sidecars(span_path)
    with _rebuild_locks(primary_path, span_path):
        _assert_no_span_journal_sidecars(span_path)
        _assert_single_link_span_target(span_path)
        return _rebuild_layers_unlocked(
            primary_path,
            span_path,
            layers,
            mapping=mapping,
        )


def _rebuild_layers_unlocked(
    primary_db_path: Path | str,
    span_db_path: Path | str,
    layers: DerivedLayers,
    *,
    mapping: SchemaMapping = DEFAULT_MAPPING,
) -> RebuildReport:
    """Stage and publish a complete SQLite derivation rebuild.

    The next span layer is written and validated in a sibling temporary file,
    then atomically replaced before the primary flags and drift witness are
    committed.  Cross-file SQLite transactions do not exist, so a failed
    publish can leave the pair unavailable, but never makes the guarded path
    accept mismatched layers.  The final verification is the release gate.

    On Windows the publish step uses the native replace operation so the
    existing file's security metadata survives. It fails while another
    process or connection holds the span store open, so serving connections
    must be closed before rebuilding there. The failure refuses cleanly and
    changes nothing.
    """

    try:
        primary_path = Path(primary_db_path).resolve()
        span_path = Path(span_db_path).resolve()
        primary_exists = primary_path.exists()
        span_parent_exists = span_path.parent.exists()
    except Exception:
        raise RedactionDriftError("database paths are inaccessible; nothing was changed.") from None
    if _same_rebuild_target(primary_path, span_path):
        raise RedactionDriftError(
            "primary and span databases must be different files; nothing was changed."
        )
    if not primary_exists:
        raise RedactionDriftError(
            f"primary database {primary_path} not found; nothing was changed.",
            code="primary_store_missing",
        )
    if not span_parent_exists:
        raise RedactionDriftError(
            f"span database directory {span_path.parent} not found; nothing was changed.",
            code="span_store_missing",
        )
    _assert_no_span_journal_sidecars(span_path)
    _preflight_primary_rebuild(primary_path, layers, mapping=mapping)
    try:
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{span_path.stem}.jaenys-", suffix=".db", dir=span_path.parent
        )
        os.close(descriptor)
    except OSError:
        # An unwritable span directory must refuse like every other publish
        # failure, not escape as a raw OSError.
        raise RedactionDriftError(
            "could not stage the next span layer; normal output remains fail-closed.",
            code="span_publish_failed",
        ) from None
    temporary_path = Path(temporary_name)
    backup_path: Path | None = None
    try:
        write_span_layer(temporary_path, layers, mapping=mapping)
        staged = load_guard(temporary_path, mapping=mapping)
        if staged.span_member_ids != layers.span_member_ids:
            raise RedactionDriftError(
                "staged span layer does not match the derivation; nothing was published.",
                code="staged_span_mismatch",
            )
        original_span_exists = span_path.exists()
        if original_span_exists:
            backup_descriptor, backup_name = tempfile.mkstemp(
                prefix=f".{span_path.stem}.jaenys-backup-",
                suffix=".db",
                dir=span_path.parent,
            )
            os.close(backup_descriptor)
            backup_path = Path(backup_name)
            try:
                with (
                    closing(
                        sqlite3.connect(f"{span_path.as_uri()}?mode=ro", uri=True)
                    ) as source_conn,
                    closing(sqlite3.connect(backup_path)) as backup_conn,
                ):
                    source_conn.backup(backup_conn)
            except sqlite3.DatabaseError:
                shutil.copyfile(span_path, backup_path)
            _copy_posix_file_metadata(span_path, backup_path)
            _copy_posix_file_metadata(span_path, temporary_path)
            _clear_empty_wal(span_path)
        _assert_no_span_journal_sidecars(span_path)
        try:
            _replace_database_file(temporary_path, span_path)
        except BaseException:
            try:
                if backup_path is not None:
                    _replace_database_file(backup_path, span_path)
                    backup_path = None
                elif not original_span_exists and span_path.exists():
                    span_path.unlink()
                    _flush_parent_directory(span_path.parent)
            except OSError:
                raise RedactionDriftError(
                    "the staged span store could not be made durable or rolled back; "
                    "normal output remains fail-closed.",
                    code="span_publish_failed",
                ) from None
            raise
        try:
            _assert_no_span_journal_sidecars(span_path)
            write_flags(primary_path, layers, mapping=mapping)
        except BaseException:
            if _published_pair_matches_layers(
                primary_path,
                span_path,
                layers,
                mapping=mapping,
            ):
                raise
            try:
                if backup_path is not None:
                    _replace_database_file(backup_path, span_path)
                    backup_path = None
                elif not original_span_exists and span_path.exists():
                    span_path.unlink()
                    _flush_parent_directory(span_path.parent)
            except OSError:
                raise RedactionDriftError(
                    "the primary write failed and the previous span store could not be "
                    "restored; normal output remains fail-closed.",
                    code="span_publish_failed",
                ) from None
            raise
        report = status(primary_path, span_path, mapping=mapping)
        if report.get("layers_in_sync") is not True:
            raise RedactionDriftError(
                "layer rebuild completed but final verification refused normal output.",
                code=report.get("refusal_code", "rebuild_verification_failed"),
            )
        final_guard = load_guard(span_path, mapping=mapping)
        with closing(open_readonly(primary_path)) as final_primary:
            final_records, final_flags = _guard.assert_guard_current(
                final_primary,
                final_guard,
                mapping=mapping,
                dialect=SQLITE,
            )
        if (
            final_records != layers.source_record_ids
            or final_flags != layers.flagged_ids
            or final_guard.span_member_ids != layers.span_member_ids
        ):
            raise RedactionDriftError(
                "a different layer generation replaced this rebuild before verification.",
                code="rebuild_generation_changed",
            )
        return RebuildReport(
            flagged_records=len(layers.flagged_ids),
            span_members=len(layers.span_member_ids),
            sessions=len(layers.sessions),
            layers_in_sync=True,
        )
    except (OverflowError, sqlite3.DatabaseError, OSError):
        raise RedactionDriftError(
            "could not publish the staged span layer; normal output remains fail-closed.",
            code="span_publish_failed",
        ) from None
    finally:
        with suppress(OSError):
            temporary_path.unlink()
        if backup_path is not None:
            with suppress(OSError):
                backup_path.unlink()


def _published_pair_matches_layers(
    primary_path: Path,
    span_path: Path,
    layers: DerivedLayers,
    *,
    mapping: SchemaMapping,
) -> bool:
    """Return whether an interrupted publish already committed both layers."""

    try:
        current_guard = load_guard(span_path, mapping=mapping)
        with closing(open_readonly(primary_path)) as conn:
            record_ids, flagged_ids = _guard.assert_guard_current(
                conn,
                current_guard,
                mapping=mapping,
                dialect=SQLITE,
            )
    except Exception:
        return False
    return (
        record_ids == layers.source_record_ids
        and flagged_ids == layers.flagged_ids
        and current_guard.span_member_ids == layers.span_member_ids
    )


def status(
    primary_db_path: Path | str,
    span_db_path: Path | str,
    *,
    mapping: SchemaMapping = DEFAULT_MAPPING,
) -> dict[str, Any]:
    """Counts-only readiness report for a SQLite store pair.

    Writes nothing and emits no record content. A span store that cannot be
    loaded is reported through the refusal fields, like primary corruption,
    so the report still prints.
    """

    try:
        primary_path = Path(primary_db_path).resolve()
        span_path = Path(span_db_path).resolve()
        primary_exists = primary_path.exists()
        span_exists = span_path.exists()
        span_size = span_path.stat().st_size if span_exists else 0
    except Exception:
        raise RedactionDriftError(
            "database status paths are inaccessible; refusing normal output."
        ) from None
    try:
        guard = load_guard(span_path, mapping=mapping)
    except RedactionDriftError as exc:
        refused: dict[str, Any] = {
            "primary_db": {"path": str(primary_path), "exists": primary_exists},
            "span_db": {
                "path": str(span_path),
                "exists": span_exists,
                "size_bytes": span_size,
                "ready": False,
                "span_sources": [],
                "unique_span_member_ids": 0,
            },
            "guard": None,
            "layers_in_sync": False,
            "refusal": str(exc),
        }
        refused.update({f"refusal_{key}": value for key, value in refusal_details(exc).items()})
        if not primary_exists:
            refused["primary_db"]["error"] = "primary database not found"
        return refused
    report: dict[str, Any] = {
        "primary_db": {"path": str(primary_path), "exists": primary_exists},
        "span_db": {
            "path": str(span_path),
            "exists": span_exists,
            "size_bytes": span_size,
            "ready": guard.span_layer_ready,
            "span_sources": list(guard.span_sources),
            "unique_span_member_ids": len(guard.span_member_ids),
        },
        "guard": None,
    }
    if not primary_exists:
        report["primary_db"]["error"] = "primary database not found"
        return report
    with closing(open_readonly(primary_path)) as conn:
        try:
            with _guard.sql_read_snapshot(conn, dialect=SQLITE) as snapshot:
                if not _guard.table_exists(conn, mapping.record_table, dialect=SQLITE):
                    report["primary_db"]["error"] = f"{mapping.record_table} table not found"
                    return report
                report["guard"] = _guard.status(
                    conn,
                    guard,
                    mapping=mapping,
                    dialect=SQLITE,
                    snapshot=snapshot,
                )
                report["primary_db"]["records"] = report["guard"].pop("records")
                report["primary_db"]["flagged"] = report["guard"].pop("flagged")
                try:
                    _guard.assert_guard_current(
                        conn,
                        guard,
                        mapping=mapping,
                        dialect=SQLITE,
                        snapshot=snapshot,
                    )
                    report["layers_in_sync"] = True
                except RedactionDriftError as exc:
                    report["layers_in_sync"] = False
                    report["refusal"] = str(exc)
                    report.update(
                        {f"refusal_{key}": value for key, value in refusal_details(exc).items()}
                    )
        except RedactionDriftError:
            raise
        except sqlite3.DatabaseError:
            raise RedactionDriftError(
                f"primary store {primary_path} is unreadable; refusing normal output."
            ) from None
    return report


def inspect(
    primary_db_path: Path | str,
    span_db_path: Path | str,
    *,
    mapping: SchemaMapping = DEFAULT_MAPPING,
) -> dict[str, Any]:
    """Inspect a SQLite integration without exposing record content.

    Unlike a status-only call, this includes the applied mapping and reports
    missing required primary fields before a deeper guard check would refuse.
    """

    try:
        primary_path = Path(primary_db_path).resolve()
        primary_exists = primary_path.exists()
    except Exception:
        raise RedactionDriftError(
            "primary database path is inaccessible; refusing normal output."
        ) from None
    required = (mapping.record_id_column, mapping.flag_column)
    inspection: dict[str, Any] = {
        "mapping": asdict(mapping),
        "inspection": {
            "required_primary_fields": list(required),
            "missing_primary_fields": [],
        },
    }
    if not primary_exists:
        inspection.update(status(primary_db_path, span_db_path, mapping=mapping))
        return inspection
    try:
        with closing(open_readonly(primary_path)) as conn:
            if not _guard.table_exists(conn, mapping.record_table, dialect=SQLITE):
                inspection.update(status(primary_db_path, span_db_path, mapping=mapping))
                return inspection
            columns = _guard.table_columns(conn, mapping.record_table, dialect=SQLITE)
    except RedactionDriftError:
        raise
    except sqlite3.DatabaseError:
        raise RedactionDriftError(
            f"primary store {primary_path} is unreadable; refusing normal output."
        ) from None
    # table_columns lower-cases its result, so the mapped spellings must be
    # folded the same way; SQLite treats RecordId and recordid as one column.
    missing = [column for column in required if column.lower() not in columns]
    inspection["inspection"]["primary_table_found"] = True
    inspection["inspection"]["missing_primary_fields"] = missing
    if missing:
        inspection["primary_db"] = {"path": str(primary_path), "exists": True}
        inspection["layers_in_sync"] = False
        inspection["refusal_code"] = "primary_schema_missing"
        inspection["refusal_remediation"] = (
            "Create the required primary fields or correct the mapping."
        )
        return inspection
    inspection.update(status(primary_db_path, span_db_path, mapping=mapping))
    return inspection
