"""SQL backend of the Jaenys visibility engine.

Serve-path queries on the primary store should pass through this module.  It
excludes both sensitivity layers from normal display/search/export surfaces:

* records whose live flag is set (``flag_column = 1``) in the primary store
* any record id present in the derived span layer

Typical usage with one connection that can reach both layers (span tables
under ``mapping.span_namespace``)::

    with sql_read_snapshot(conn, dialect=POSTGRESQL) as snapshot:
        guard = guard_for_connection(
            conn, mapping=mapping, dialect=POSTGRESQL, snapshot=snapshot
        )
        predicate = guard.predicate("r")
        rows = predicate.fetchall(
            "SELECT r.* FROM {primary} r WHERE {predicate}"
        )

For two physically separate stores, use the operation-scoped helper::

    visible_ids = materialized_filter_visible_ids(
        primary_conn,
        span_conn,
        candidate_ids,
        primary_dialect=POSTGRESQL,
        span_dialect=SQLITE,
        origin="span.db",
    )

This module is read-only: it never writes to either store.

Verification and serving use one stable transaction through
:func:`sql_read_snapshot`. Materialized ID filtering also rechecks both stores
before returning and discards the result if either verified snapshot changed.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import count
from os.path import normcase, realpath
import re
from string import ascii_lowercase, ascii_uppercase
from typing import Any, Callable, Iterable, Iterator, NoReturn, Sequence

from ..core import (
    DEFAULT_MAPPING,
    SchemaMapping,
    Guard,
    LayerReceipt,
    RedactionDriftError,
    _coerce_int,
    _verify_guard_layers_current,
    coerce_flag,
    coerce_record_id,
    verify_drift_witness,
    refusal_details,
    span_member_digest,
    span_version_member_digest,
    validate_name,
)
from .dialects import (
    INTROSPECTION_ORACLE,
    INTROSPECTION_SQLITE,
    SQLITE,
    Dialect,
    _qmark_parts,
    dialect_for,
)

__all__ = [
    "SqlPredicate",
    "SqlReadSnapshot",
    "sql_read_snapshot",
    "combine_predicates",
    "AttachedGuard",
    "flag_predicate",
    "not_in_span_predicate",
    "normal_record_predicate",
    "table_exists",
    "table_columns",
    "span_sources",
    "load_guard",
    "guard_for_connection",
    "assert_guard_current",
    "materialized_filter_visible_ids",
    "filter_visible_ids",
    "is_record_visible",
    "status",
]


_SNAPSHOT_ISSUER = object()
_SNAPSHOT_SEQUENCE = count()
_MATERIALIZED_BINDING_ATTRIBUTE = "_jaenys_materialized_snapshot_binding"


def _sqlite_transaction_marker_active(row: object) -> bool:
    try:
        return len(row) == 1 and type(row[0]) is int and row[0] == 1  # type: ignore[arg-type,index]
    except Exception:
        return False


@dataclass
class SqlReadSnapshot:
    """Active stable SQL snapshot owned by :func:`sql_read_snapshot`."""

    connection: Any = field(repr=False)
    dialect: Dialect
    active: bool = True
    _issuer: object | None = field(default=None, repr=False)
    _assume_transaction_active: bool = field(default=False, repr=False)
    _savepoint: str | None = field(default=None, repr=False)
    _sqlite_transaction_marker: bool = field(default=False, repr=False)
    _transaction_identity: int | None = field(default=None, repr=False)
    _sequence: int = field(default=-1, repr=False)
    _materialized_bound: bool = field(default=False, repr=False)

    def assert_active(self, conn: Any, *, dialect: Dialect | None = None) -> None:
        if (
            not self.active
            or self._issuer is not _SNAPSHOT_ISSUER
            or conn is not self.connection
            or (dialect is not None and self.dialect != dialect)
        ):
            raise RedactionDriftError(
                "the verified SQL snapshot is inactive or belongs to another connection; "
                "start a new guarded read.",
                code="sql_snapshot_missing",
            )
        active = _transaction_active(conn)
        if active is False:
            raise RedactionDriftError(
                "the verified SQL snapshot no longer has an active transaction; "
                "start a new guarded read.",
                code="sql_snapshot_missing",
            )
        if active is None and not self._assume_transaction_active:
            raise RedactionDriftError(
                "the SQL connection cannot prove the guarded transaction is still active; "
                "start a new guarded read with an appropriate driver.",
                code="sql_snapshot_missing",
            )
        if self._sqlite_transaction_marker:
            try:
                marker = _fetchone(conn, self.dialect, "PRAGMA defer_foreign_keys")
            except Exception:
                marker = None
            if not _sqlite_transaction_marker_active(marker):
                self.active = False
                raise RedactionDriftError(
                    "the verified SQL transaction ended or was replaced; start a new guarded read.",
                    code="sql_snapshot_missing",
                )
        elif self._savepoint is not None:
            quoted = self.dialect.quote_identifier(self._savepoint)
            try:
                _execute_control(conn, f"RELEASE SAVEPOINT {quoted}")
                _execute_control(conn, f"SAVEPOINT {quoted}")
            except Exception:
                self.active = False
                raise RedactionDriftError(
                    "the verified SQL transaction ended or was replaced; start a new guarded read.",
                    code="sql_snapshot_missing",
                ) from None
        if self._transaction_identity is not None:
            identity = _mssql_transaction_identity(conn)
            if identity != self._transaction_identity:
                self.active = False
                raise RedactionDriftError(
                    "the verified SQL transaction ended or was replaced; start a new guarded read.",
                    code="sql_snapshot_missing",
                )


@dataclass
class _MaterializedSnapshotBinding:
    primary_snapshot: SqlReadSnapshot
    span_snapshot: SqlReadSnapshot
    used: bool = False

    def _assert_active(
        self,
        primary_conn: Any,
        *,
        primary_dialect: Dialect,
    ) -> None:
        self.primary_snapshot.assert_active(primary_conn, dialect=primary_dialect)
        self.span_snapshot.assert_active(
            self.span_snapshot.connection,
            dialect=self.span_snapshot.dialect,
        )

    def begin(
        self,
        primary_conn: Any,
        snapshot: SqlReadSnapshot | None,
        *,
        primary_dialect: Dialect,
    ) -> None:
        if self.used:
            raise RedactionDriftError(
                "this connection-based materialized guard was already used; "
                "open fresh primary and span snapshots and load a new guard.",
                code="materialized_guard_reused",
            )
        self.used = True
        if snapshot is not self.primary_snapshot:
            raise RedactionDriftError(
                "this materialized guard requires the active primary snapshot "
                "that was bound when it was loaded.",
                code="sql_snapshot_missing",
            )
        self._assert_active(primary_conn, primary_dialect=primary_dialect)

    def finish(
        self,
        primary_conn: Any,
        *,
        primary_dialect: Dialect,
    ) -> None:
        self._assert_active(primary_conn, primary_dialect=primary_dialect)


def _materialized_binding(guard: Guard) -> _MaterializedSnapshotBinding | None:
    binding = getattr(guard, _MATERIALIZED_BINDING_ATTRIBUTE, None)
    if binding is None:
        return None
    if not isinstance(binding, _MaterializedSnapshotBinding):
        raise RedactionDriftError(
            "the materialized guard snapshot binding is invalid; load a new guard.",
            code="sql_snapshot_missing",
        )
    return binding


@contextmanager
def _materialized_operation(
    conn: Any,
    guard: Guard,
    snapshot: SqlReadSnapshot | None,
    *,
    dialect: Dialect,
) -> Iterator[None]:
    binding = _materialized_binding(guard)
    if binding is not None:
        binding.begin(conn, snapshot, primary_dialect=dialect)
    elif snapshot is not None:
        snapshot.assert_active(conn, dialect=dialect)
    try:
        yield
    except BaseException:
        raise
    else:
        if binding is not None:
            binding.finish(conn, primary_dialect=dialect)
        elif snapshot is not None:
            snapshot.assert_active(conn, dialect=dialect)


def _execute_control(conn: Any, sql: str) -> None:
    if hasattr(conn, "cursor"):
        cursor = conn.cursor()
        try:
            cursor.execute(sql)
        finally:
            cursor.close()
        return
    result = conn.execute(sql)
    close = getattr(result, "close", None)
    if close is not None:
        close()


def _transaction_active(conn: Any) -> bool | None:
    for attribute in ("in_transaction", "transaction_in_progress"):
        try:
            state = getattr(conn, attribute, None)
        except Exception:
            return None
        if isinstance(state, bool):
            return state
        if callable(state):
            try:
                value = state()
            except Exception:
                return None
            if isinstance(value, bool):
                return value
    try:
        getter = getattr(conn, "get_transaction_status", None)
    except Exception:
        return None
    if callable(getter):
        try:
            return int(getter()) != 0
        except Exception:
            return None
    try:
        info = getattr(conn, "info", None)
        status = getattr(info, "transaction_status", None)
    except Exception:
        return None
    if status is not None:
        name = getattr(status, "name", None)
        if isinstance(name, str):
            return name.upper() != "IDLE"
        try:
            return int(status) != 0
        except (TypeError, ValueError):
            return None
    return None


_MSSQL_ISOLATION_LEVELS = {
    1: "READ UNCOMMITTED",
    2: "READ COMMITTED",
    3: "REPEATABLE READ",
    4: "SERIALIZABLE",
    5: "SNAPSHOT",
}


def _mssql_isolation_level(conn: Any) -> str:
    """Read the session isolation level so a guarded read can restore it."""

    sql = "SELECT transaction_isolation_level FROM sys.dm_exec_sessions WHERE session_id = @@SPID"
    try:
        if hasattr(conn, "cursor"):
            cursor = conn.cursor()
            try:
                cursor.execute(sql)
                row = cursor.fetchone()
            finally:
                cursor.close()
        else:
            cursor = conn.execute(sql)
            try:
                row = cursor.fetchone()
            finally:
                close = getattr(cursor, "close", None)
                if close is not None:
                    close()
        level = int(row[0]) if row is not None else None
    except Exception:
        raise RedactionDriftError(
            "the SQL Server connection cannot report its isolation level; "
            "refusing to alter the caller session.",
            code="sql_snapshot_missing",
        ) from None
    if level not in _MSSQL_ISOLATION_LEVELS:
        raise RedactionDriftError(
            "the SQL Server connection reported an unknown isolation level; "
            "refusing to alter the caller session.",
            code="sql_snapshot_missing",
        )
    return _MSSQL_ISOLATION_LEVELS[level]


def _mssql_transaction_identity(conn: Any) -> int:
    """Return the current SQL Server transaction identifier."""

    # CURRENT_TRANSACTION_ID() exposes the current session's transaction id
    # without requiring the server-state permissions needed by the backing
    # dynamic management view.
    sql = "SELECT CURRENT_TRANSACTION_ID()"
    try:
        if hasattr(conn, "cursor"):
            cursor = conn.cursor()
            try:
                cursor.execute(sql)
                row = cursor.fetchone()
            finally:
                cursor.close()
        else:
            cursor = conn.execute(sql)
            try:
                row = cursor.fetchone()
            finally:
                close = getattr(cursor, "close", None)
                if close is not None:
                    close()
        return int(row[0])
    except Exception:
        raise RedactionDriftError(
            "the SQL Server connection cannot identify its guarded transaction; "
            "refusing normal output.",
            code="sql_snapshot_missing",
        ) from None


def _rollback_owned_transaction(conn: Any) -> None:
    """Roll back a transaction this module started, even in autocommit mode.

    Some drivers make ``rollback()`` a no-op while the connection is in
    autocommit mode (sqlite3 opened with ``autocommit=True``, psycopg2 with
    ``autocommit = True``). The read transaction was started with an
    explicit statement, so it would stay open, hold its locks, and block
    every later guarded read. When the driver still reports an open
    transaction, send ROLLBACK directly and check again.
    """

    conn.rollback()
    if _transaction_active(conn) is True:
        _execute_control(conn, "ROLLBACK")
        if _transaction_active(conn) is True:
            raise RuntimeError("the read transaction is still open after ROLLBACK")


def _sqlite_strict_autocommit_refusal(conn: Any) -> RedactionDriftError | None:
    """Explain the sqlite3 mode that keeps a transaction open at all times."""

    try:
        strict = getattr(conn, "autocommit", None) is False
    except Exception:
        return None
    if not strict:
        return None
    return RedactionDriftError(
        "this sqlite3 connection was opened with autocommit=False, which always keeps "
        "a transaction open; open it with the default transaction control or "
        "autocommit=True for guarded reads.",
        code="sql_snapshot_conflict",
    )


def _best_effort_snapshot_cleanup(
    conn: Any,
    *,
    previous_mssql_isolation: str | None,
) -> BaseException | None:
    """Undo partial snapshot setup without replacing the active exception."""

    cleanup_interrupt: BaseException | None = None
    try:
        _rollback_owned_transaction(conn)
    except Exception:
        pass
    except BaseException as exc:
        cleanup_interrupt = exc
    if previous_mssql_isolation is not None:
        try:
            _execute_control(
                conn,
                f"SET TRANSACTION ISOLATION LEVEL {previous_mssql_isolation}",
            )
        except Exception:
            pass
        except BaseException as exc:
            if cleanup_interrupt is None:
                cleanup_interrupt = exc
    return cleanup_interrupt


@contextmanager
def sql_read_snapshot(
    conn: Any,
    *,
    dialect: Dialect | str | None = None,
    begin_sql: str | None = None,
    assume_no_transaction: bool = False,
    assume_transaction_active: bool = False,
) -> Iterator[SqlReadSnapshot]:
    """Own one stable read transaction for verification and serving.

    ``begin_sql`` is required for an unknown ANSI driver because the library
    cannot infer that engine's stable-snapshot syntax. A driver that cannot
    report transaction state also needs ``assume_transaction_active=True``
    after the caller has supplied that statement. A transaction-local marker
    detects a commit followed by a replacement transaction. SQL Server uses
    its current transaction identifier.
    """

    resolved = dialect_for(dialect) if dialect is not None else dialect_for(conn)
    if resolved.name in {"oracle", "redshift", "tidb", "vitess"}:
        raise RedactionDriftError(
            f"{resolved.name} does not have a verified guarded snapshot implementation; "
            "refusing normal output.",
            code="sql_snapshot_unsupported",
        )
    if not isinstance(assume_no_transaction, bool):
        raise RedactionDriftError("assume_no_transaction must be a boolean")
    if not isinstance(assume_transaction_active, bool):
        raise RedactionDriftError("assume_transaction_active must be a boolean")
    try:
        active = _transaction_active(conn)
    except Exception:
        raise RedactionDriftError(
            "the SQL connection is unreadable; refusing normal output.",
            code="sql_snapshot_missing",
        ) from None
    if active is True:
        if resolved.name == "sqlite":
            strict_refusal = _sqlite_strict_autocommit_refusal(conn)
            if strict_refusal is not None:
                raise strict_refusal
        raise RedactionDriftError(
            "sql_read_snapshot requires a connection with no active transaction.",
            code="sql_snapshot_conflict",
        )
    if active is None and not assume_no_transaction:
        if resolved.name == "sqlite":
            raise RedactionDriftError(
                "the SQLite connection is closed or unreadable; refusing normal output.",
                code="sql_snapshot_missing",
            )
        raise RedactionDriftError(
            "the SQL connection cannot report its transaction state; pass "
            "assume_no_transaction=True only for a fresh connection.",
            code="sql_snapshot_missing",
        )
    previous_mssql_isolation: str | None = None
    statements: tuple[str, ...]
    if begin_sql is not None:
        if not isinstance(begin_sql, str) or not begin_sql.strip():
            raise RedactionDriftError("begin_sql must be a non-empty SQL statement")
        statements = (begin_sql,)
    elif resolved.name == "sqlite":
        statements = ("BEGIN",)
    elif resolved.name == "postgresql":
        # Psycopg starts an implicit transaction before the first command on
        # a non-autocommit connection.  Sending BEGIN as that command starts
        # the driver's default transaction first, then PostgreSQL ignores the
        # nested BEGIN and its REPEATABLE READ options.  SET TRANSACTION
        # configures the implicit transaction correctly.  An autocommit
        # connection has no implicit BEGIN, so it needs the explicit form.
        autocommit = getattr(conn, "autocommit", None)
        if autocommit is False:
            statements = ("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY",)
        elif autocommit is True:
            statements = ("BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY",)
        else:
            raise RedactionDriftError(
                "the PostgreSQL connection cannot report its autocommit state; pass "
                "begin_sql with the transaction statement required by that driver.",
                code="sql_snapshot_missing",
            )
    elif resolved.name == "mysql":
        # MySQL honors WITH CONSISTENT SNAPSHOT only at REPEATABLE READ and
        # silently ignores it at other session isolation levels, so a READ
        # COMMITTED session default would quietly lose the stable snapshot.
        # SET TRANSACTION scopes the level to the next transaction only, so
        # the session default is untouched.
        statements = (
            "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ",
            "START TRANSACTION WITH CONSISTENT SNAPSHOT, READ ONLY",
        )
    elif resolved.name == "mssql":
        previous_mssql_isolation = _mssql_isolation_level(conn)
        statements = ("SET TRANSACTION ISOLATION LEVEL SERIALIZABLE", "BEGIN TRANSACTION")
    else:
        raise RedactionDriftError(
            "a stable snapshot statement is required for this SQL dialect; pass begin_sql.",
            code="sql_snapshot_missing",
        )
    token = SqlReadSnapshot(
        connection=conn,
        dialect=resolved,
        _issuer=_SNAPSHOT_ISSUER,
        _assume_transaction_active=assume_transaction_active,
    )
    try:
        for statement in statements:
            _execute_control(conn, statement)
    except BaseException as exc:
        token.active = False
        cleanup_interrupt = _best_effort_snapshot_cleanup(
            conn,
            previous_mssql_isolation=previous_mssql_isolation,
        )
        if not isinstance(exc, Exception):
            raise
        if cleanup_interrupt is not None:
            raise cleanup_interrupt
        raise RedactionDriftError(
            "the SQL connection is unreadable or could not start a stable read snapshot; "
            "refusing normal output.",
            code="sql_snapshot_missing",
        ) from None
    try:
        started = _transaction_active(conn)
    except BaseException as exc:
        token.active = False
        cleanup_interrupt = _best_effort_snapshot_cleanup(
            conn,
            previous_mssql_isolation=previous_mssql_isolation,
        )
        if not isinstance(exc, Exception):
            raise
        if cleanup_interrupt is not None:
            raise cleanup_interrupt
        raise RedactionDriftError(
            "the SQL connection cannot confirm its guarded transaction; refusing normal output.",
            code="sql_snapshot_missing",
        ) from None
    if started is not True and not assume_transaction_active:
        token.active = False
        cleanup_interrupt = _best_effort_snapshot_cleanup(
            conn,
            previous_mssql_isolation=previous_mssql_isolation,
        )
        if cleanup_interrupt is not None:
            raise cleanup_interrupt
        raise RedactionDriftError(
            "the SQL connection did not prove that a guarded read transaction started; "
            "use a stable transaction statement or an appropriate driver.",
            code="sql_snapshot_missing",
        )
    if resolved.name == "mssql":
        try:
            token._transaction_identity = _mssql_transaction_identity(conn)
        except BaseException as exc:
            token.active = False
            cleanup_interrupt = _best_effort_snapshot_cleanup(
                conn,
                previous_mssql_isolation=previous_mssql_isolation,
            )
            if not isinstance(exc, Exception):
                raise
            if cleanup_interrupt is not None:
                raise cleanup_interrupt
            if isinstance(exc, RedactionDriftError):
                raise
            raise RedactionDriftError(
                "the SQL Server connection cannot identify its guarded transaction; "
                "refusing normal output.",
                code="sql_snapshot_missing",
            ) from None
    elif resolved.name == "sqlite":
        try:
            _execute_control(conn, "PRAGMA defer_foreign_keys = ON")
            marker = _fetchone(conn, resolved, "PRAGMA defer_foreign_keys")
            if not _sqlite_transaction_marker_active(marker):
                raise RuntimeError
            token._sqlite_transaction_marker = True
        except BaseException as exc:
            token.active = False
            cleanup_interrupt = _best_effort_snapshot_cleanup(
                conn,
                previous_mssql_isolation=previous_mssql_isolation,
            )
            if not isinstance(exc, Exception):
                raise
            if cleanup_interrupt is not None:
                raise cleanup_interrupt
            raise RedactionDriftError(
                "the SQL connection cannot mark the guarded transaction; refusing normal output.",
                code="sql_snapshot_missing",
            ) from None
    else:
        token._savepoint = f"jaenys_snapshot_{id(token):x}"
        try:
            _execute_control(
                conn,
                f"SAVEPOINT {resolved.quote_identifier(token._savepoint)}",
            )
        except BaseException as exc:
            token.active = False
            cleanup_interrupt = _best_effort_snapshot_cleanup(
                conn,
                previous_mssql_isolation=previous_mssql_isolation,
            )
            if not isinstance(exc, Exception):
                raise
            if cleanup_interrupt is not None:
                raise cleanup_interrupt
            raise RedactionDriftError(
                "the SQL connection cannot mark the guarded transaction; refusing normal output.",
                code="sql_snapshot_missing",
            ) from None
    token._sequence = next(_SNAPSHOT_SEQUENCE)
    body_failed = False
    try:
        yield token
    except BaseException:
        body_failed = True
        raise
    finally:
        token.active = False
        close_error: Exception | None = None
        cleanup_interrupt: BaseException | None = None
        try:
            _rollback_owned_transaction(conn)
        except Exception as exc:
            close_error = exc
        except BaseException as exc:
            cleanup_interrupt = exc
        isolation_error: Exception | None = None
        if previous_mssql_isolation is not None:
            try:
                _execute_control(
                    conn,
                    f"SET TRANSACTION ISOLATION LEVEL {previous_mssql_isolation}",
                )
            except Exception as exc:
                isolation_error = exc
            except BaseException as exc:
                if cleanup_interrupt is None:
                    cleanup_interrupt = exc
        if not body_failed:
            if cleanup_interrupt is not None:
                raise cleanup_interrupt
            if isolation_error is not None:
                raise RedactionDriftError(
                    "the SQL Server read snapshot could not restore the caller isolation level; "
                    "discard the connection."
                ) from None
            if close_error is not None:
                raise RedactionDriftError(
                    "the SQL read snapshot could not be closed cleanly; discard the connection."
                ) from None


# Span-source names detected in a span store.
SOURCE_MEMBERS = "span_members"
SOURCE_MEMBERS_VERSIONED = "span_members.versioned"
SOURCE_MIRROR_SPAN = "mirror.span"

# Fixed layout of the drift-witness table (``mapping.meta_table``) in the
# primary store.  The table is wholly toolkit-owned (created by the writers),
# so unlike the record/span tables its column names are not mapped.
META_LAYER_SPAN = "span"
META_LAYER_VERSIONED = "span_versioned"
META_LAYER_COLUMN = "layer"
META_COUNT_COLUMN = "member_count"
META_DIGEST_COLUMN = "member_digest"
META_DERIVED_AT_COLUMN = "derived_at"

# Match-all predicate sentinel: no ids to exclude, so every row qualifies.
_MATCH_ALL_SQL = "1 = 1"
_PRIMARY_SLOT = "{primary}"
_PREDICATE_SLOT = "{predicate}"
_RELATION_PREFIXES = frozenset(
    {
        # SQL Server's APPLY takes any table source, so "CROSS APPLY records"
        # reads the relation the way a join does.
        "APPLY",
        "COPY",
        # SQL Server lets DELETE and MERGE name their target without FROM or
        # INTO, and an OUTPUT clause then returns the rows they touch.
        "DELETE",
        "FROM",
        # MySQL's HANDLER statement reads rows from a table named directly.
        "HANDLER",
        "INSERT",
        "INTO",
        "JOIN",
        "MERGE",
        "REPLACE",
        # MySQL's STRAIGHT_JOIN is one word, so it does not end in JOIN.
        "STRAIGHT_JOIN",
        "TABLE",
        "TABLES",
        "UPDATE",
        "USING",
    }
)
_RELATION_MODIFIERS = frozenset({"LATERAL", "ONLY"})
# DELETE opens a target list in MySQL's multi-table form ("DELETE a, b FROM").
_RELATION_LIST_STARTS = frozenset({"DELETE", "FROM", "UPDATE", "USING"})
# Only words that every engine reserves may end a relation list. ON is absent
# because a join condition sits inside the FROM clause, so "JOIN q ON a = b,
# records x" still lists records as a relation. OFFSET, LIMIT, SET, FETCH,
# WINDOW, and VALUES are absent because some engine accepts each as a plain
# table alias ("FROM a offset, records x").
_RELATION_LIST_ENDS = frozenset({"GROUP", "HAVING", "ORDER", "SELECT", "UNION", "WHERE"})
# These engines always need parentheses after IN. SQLite also accepts a bare
# table name there, and an unknown engine might.
_PARENTHESIZED_IN_ENGINES = frozenset(
    {"mssql", "mysql", "oracle", "postgresql", "redshift", "tidb", "vitess"}
)
_ASCII_LOWER = str.maketrans(ascii_uppercase, ascii_lowercase)
_ASCII_UPPER = str.maketrans(ascii_lowercase, ascii_uppercase)


def _primary_namespace(dialect: Dialect, mapping: SchemaMapping) -> str:
    """Return the verified primary namespace."""

    if dialect.name == "sqlite":
        if mapping.primary_namespace is not None and mapping.primary_namespace.casefold() != "main":
            raise RedactionDriftError(
                "SQLite primary_namespace must be main.",
                code="primary_namespace_invalid",
            )
        return "main"
    if mapping.primary_namespace is not None:
        return _checked_namespace(
            dialect,
            mapping.primary_namespace,
            kind="primary_namespace",
        )
    raise RedactionDriftError(
        "primary_namespace is required for non-SQLite SQL stores so verification "
        "cannot follow a mutable search path.",
        code="primary_namespace_required",
    )


def _primary_relation(
    dialect: Dialect,
    mapping: SchemaMapping,
    table_name: str,
) -> str:
    """Quote a primary relation without search-path shadowing."""

    return (
        f"{dialect.namespace_prefix(_primary_namespace(dialect, mapping))}"
        f"{dialect.quote_identifier(table_name)}"
    )


def _namespace_prefix(dialect: Dialect, namespace: str | None) -> str:
    """Qualify SQLite's default database so TEMP tables cannot shadow it."""

    if dialect.name == "sqlite" and not namespace:
        namespace = "main"
    return dialect.namespace_prefix(namespace)


def _checked_namespace(dialect: Dialect, namespace: str, *, kind: str) -> str:
    """Apply dialect-specific namespace shape rules."""

    try:
        parts = dialect.namespace_parts(namespace)
    except RedactionDriftError:
        raise RedactionDriftError(
            f"{kind} is not valid for {dialect.name}.",
            code=f"{kind}_invalid",
        ) from None
    if not parts:
        raise RedactionDriftError(
            f"{kind} must not be empty.",
            code=f"{kind}_invalid",
        )
    return namespace


def _span_namespace(
    dialect: Dialect,
    mapping: SchemaMapping,
    override: str | None = None,
) -> str | None:
    """Return a fixed span namespace for a SQL reader."""

    namespace = override if override is not None else mapping.span_namespace
    if namespace is not None:
        return _checked_namespace(dialect, namespace, kind="span_namespace")
    if dialect.name == "sqlite":
        return namespace
    raise RedactionDriftError(
        "span_namespace is required for non-SQLite SQL stores so verification "
        "cannot follow a mutable search path.",
        code="span_namespace_required",
    )


def _coerce_sql_integer(value: Any, *, what: str, origin: str) -> int:
    """Coerce an integer while rejecting text that SQL compares differently."""

    canonical = _coerce_int(value, what=what, origin=origin)
    if isinstance(value, str) and value != str(canonical):
        raise RedactionDriftError(
            f"{what} uses a non-canonical SQL integer representation at {origin or 'SQL store'}",
            code="sql_integer_noncanonical",
        )
    return canonical


def _coerce_sql_record_id(value: Any, *, origin: str) -> int:
    canonical = coerce_record_id(value, origin=origin)
    if isinstance(value, str) and value != str(canonical):
        raise RedactionDriftError(
            f"record id uses a non-canonical SQL integer representation at {origin or 'SQL store'}",
            code="sql_integer_noncanonical",
        )
    return canonical


def _coerce_sql_flag(value: Any, *, origin: str) -> int:
    canonical = coerce_flag(value, origin=origin)
    if isinstance(value, str) and value != str(canonical):
        raise RedactionDriftError(
            f"flag uses a non-canonical SQL integer representation at {origin or 'SQL store'}",
            code="sql_integer_noncanonical",
        )
    return canonical


def _qmark_count(sql: str, dialect: Dialect) -> int:
    parts = _qmark_parts(
        sql,
        bracket_identifiers=dialect.quote_open == "[",
        postgres_dollar_quotes=dialect.name in {"postgresql", "redshift"},
        mysql_dash_comments=dialect.name in {"mysql", "tidb", "vitess"},
        mysql_hash_comments=dialect.name in {"mysql", "tidb", "vitess"},
        backslash_escapes=dialect.name in {"mysql", "tidb", "vitess"},
        nested_block_comments=dialect.name in {"postgresql", "redshift", "mssql"},
        postgres_question_operators=dialect.name in {"postgresql", "redshift"},
        oracle_alternative_quotes=dialect.name == "oracle",
    )
    return len(parts) - 1


def _slot_is_sql_code(query: str, slot: str, dialect: Dialect) -> bool:
    baseline = _qmark_count(query, dialect)
    replaced = query.replace(slot, "?", 1)
    return _qmark_count(replaced, dialect) == baseline + 1


def _identifier_comparison_key(
    query: str,
    token: tuple[str, str, int, int],
    dialect: Dialect,
) -> str:
    """Return a conservative identity for CTE shadow checks.

    Only ASCII letters fold. Full Unicode folding would equate a CTE named
    with a long s or a Kelvin sign with the mapped table, which the engine
    treats as two names, and the CTE would then hide a raw table reference.
    """

    _kind, value, start, end = token
    raw = query[start:end]
    if dialect.name == "postgresql":
        return value if raw.startswith('"') else value.translate(_ASCII_LOWER)
    if dialect.name == "oracle":
        return value if raw.startswith('"') else value.translate(_ASCII_UPPER)
    if dialect.name == "generic_ansi":
        return value if raw.startswith('"') else value.translate(_ASCII_UPPER)
    if dialect.name == "sqlite":
        return value.translate(_ASCII_LOWER)
    return value


@dataclass(frozen=True)
class _LexRules:
    """One reading of SQL text for the direct-table check.

    Engines, and some server settings, disagree about where a literal or a
    comment ends: whether a backslash escapes a quote, whether a carriage
    return ends a line comment, which brackets quote an identifier. The check
    reads a query once under every reading that fits its dialect and refuses
    when any reading reaches the mapped primary table, so a quote that one
    reading pairs differently from the engine cannot hide a reference.
    """

    bracket_quotes: bool = False
    bracket_doubling: bool = False
    backtick_quotes: bool = False
    single_quote_backslash: bool = False
    double_quote_backslash: bool = False
    postgres_strings: bool = False
    nested_comments: bool = False
    hash_comments: bool = False
    mysql_dash_comments: bool = False
    carriage_return_ends_comment: bool = False
    oracle_quotes: bool = False
    # "comment" skips /*! ... */, "code" reads its body as SQL, "refuse" raises.
    executable_comments: str = "comment"
    tsql_sigils: bool = False


_ANSI_LEX = _LexRules()
# SQLite also accepts [name] and `name` as quoted identifiers.
_SQLITE_LEX = _LexRules(bracket_quotes=True, backtick_quotes=True)
_POSTGRES_LEX = _LexRules(postgres_strings=True, nested_comments=True)
# standard_conforming_strings = off makes a backslash escape in every string.
_POSTGRES_LEGACY_LEX = replace(_POSTGRES_LEX, single_quote_backslash=True)
_MYSQL_LEX = _LexRules(
    backtick_quotes=True,
    single_quote_backslash=True,
    double_quote_backslash=True,
    hash_comments=True,
    mysql_dash_comments=True,
    executable_comments="refuse",
)
# ANSI_QUOTES makes double quotes identifiers, which take no backslash escape.
_MYSQL_ANSI_QUOTES_LEX = replace(_MYSQL_LEX, double_quote_backslash=False)
# NO_BACKSLASH_ESCAPES removes the escape from strings as well.
_MYSQL_NO_BACKSLASH_LEX = replace(_MYSQL_ANSI_QUOTES_LEX, single_quote_backslash=False)
_MSSQL_LEX = _LexRules(
    bracket_quotes=True,
    bracket_doubling=True,
    nested_comments=True,
    tsql_sigils=True,
)
_ORACLE_LEX = _LexRules(oracle_quotes=True)

_WORD_RE = re.compile(r"[^\W\d][\w$]*")
_TSQL_WORD_RE = re.compile(r"(?:[^\W\d]|[@#])[\w$@#]*")
# Characters that never start a token, a literal, or a comment.
_INERT_RUN_RE = re.compile(r"[\s+*<>=!%^&|~:?}\]]+")
# Some engines end a number, or MySQL's \N, where a keyword starts, so
# "1e0FROM records" reads the table. The dot stays a token of its own unless
# an exponent follows it.
_NUMBER_RE = re.compile(r"0[xX][0-9a-fA-F]*|[0-9][0-9_]*(?:\.?[eE][+-]?[0-9]*)?")
# PostgreSQL dollar-quote tags start with a letter, an underscore, or any
# non-ASCII character and continue with those or digits.
_DOLLAR_TAG_RE = re.compile(r"\$(?:[A-Za-z_\u0080-\U0010ffff][A-Za-z0-9_\u0080-\U0010ffff]*)?\$")


@lru_cache(maxsize=32)
def _dialect_lex_rules(dialect: Dialect) -> tuple[_LexRules, ...]:
    """Return every reading of SQL text the direct-table check applies."""

    name = dialect.name
    if name == "sqlite":
        readings: tuple[_LexRules, ...] = (_SQLITE_LEX,)
    elif name in {"postgresql", "redshift"}:
        readings = (_POSTGRES_LEX, _POSTGRES_LEGACY_LEX)
    elif name in {"mysql", "tidb", "vitess"}:
        readings = (_MYSQL_LEX, _MYSQL_ANSI_QUOTES_LEX, _MYSQL_NO_BACKSLASH_LEX)
    elif name == "mssql":
        readings = (_MSSQL_LEX,)
    elif name == "oracle":
        readings = (_ORACLE_LEX,)
    else:
        # An unknown engine may follow any of these readings. Its executable
        # comments are read as SQL rather than refused.
        readings = (
            _ANSI_LEX,
            _SQLITE_LEX,
            _POSTGRES_LEX,
            _POSTGRES_LEGACY_LEX,
            replace(_MYSQL_LEX, executable_comments="code"),
            replace(_MYSQL_ANSI_QUOTES_LEX, executable_comments="code"),
            replace(_MYSQL_NO_BACKSLASH_LEX, executable_comments="code"),
            _MSSQL_LEX,
            _ORACLE_LEX,
        )
    # Some engines end a line comment only at a line feed, others also at a
    # carriage return. Reading both ways keeps a lone carriage return from
    # hiding code from the check.
    return tuple(
        replace(rules, carriage_return_ends_comment=ending)
        for rules in readings
        for ending in (False, True)
    )


def _is_identifier_character(character: str) -> bool:
    return character.isalnum() or character in "_$"


def _line_comment_end(sql: str, start: int, rules: _LexRules) -> int:
    end = sql.find("\n", start)
    if rules.carriage_return_ends_comment:
        carriage = sql.find("\r", start)
        if carriage >= 0 and (end < 0 or carriage < end):
            end = carriage
    return len(sql) if end < 0 else end


def _block_comment_end(sql: str, index: int, rules: _LexRules) -> int:
    if rules.executable_comments != "comment":
        marker = sql[index + 2 : index + 4]
        if marker[:1] == "!" or marker in {"M!", "m!"}:
            if rules.executable_comments == "refuse":
                raise RedactionDriftError(
                    "guarded MySQL-family queries do not accept executable comments; "
                    "write the statement as ordinary SQL.",
                    code="guarded_sql_syntax_unsupported",
                )
            # Read the body as SQL. The closing */ is two inert characters.
            return index + (3 if marker[:1] == "!" else 4)
    if not rules.nested_comments:
        end = sql.find("*/", index + 2)
        return len(sql) if end < 0 else end + 2
    depth = 1
    position = index + 2
    while position < len(sql) and depth:
        if sql.startswith("/*", position):
            depth += 1
            position += 2
        elif sql.startswith("*/", position):
            depth -= 1
            position += 2
        else:
            position += 1
    return position


def _quoted_region(
    sql: str,
    index: int,
    closer: str,
    *,
    backslash: bool,
    doubling: bool,
) -> tuple[int, str]:
    """Return the end of one quoted region and its unquoted value."""

    position = index + 1
    length = len(sql)
    while position < length:
        character = sql[position]
        if backslash and character == "\\" and position + 1 < length:
            position += 2
            continue
        if character == closer:
            if doubling and position + 1 < length and sql[position + 1] == closer:
                position += 2
                continue
            value = sql[index + 1 : position]
            return position + 1, value.replace(closer * 2, closer) if doubling else value
        position += 1
    value = sql[index + 1 :]
    return length, value.replace(closer * 2, closer) if doubling else value


def _oracle_quote_end(sql: str, index: int) -> int | None:
    """Return the end of an Oracle q'...' literal starting at ``index``."""

    if index > 0 and (sql[index - 1].isalnum() or sql[index - 1] == "_"):
        return None
    opener_index = -1
    if sql[index] in "qQ" and sql.startswith("'", index + 1):
        opener_index = index + 2
    elif sql[index] in "nN" and sql[index + 1 : index + 2] in {"q", "Q"}:
        if sql.startswith("'", index + 2):
            opener_index = index + 3
    if opener_index < 0 or opener_index >= len(sql) or sql[opener_index].isspace():
        return None
    opener = sql[opener_index]
    closer = {"[": "]", "{": "}", "(": ")", "<": ">"}.get(opener, opener)
    end = sql.find(closer + "'", opener_index + 1)
    return len(sql) if end < 0 else end + 2


def _read_code_tokens(sql: str, rules: _LexRules) -> list[tuple[str, str, int, int]]:
    """Return the identifiers and punctuation that one reading treats as code.

    Comments and dollar-quoted or q-quoted literals yield nothing. A quoted
    identifier or a single-quoted string yields one identifier token holding
    its unquoted value, because SQLite accepts a single-quoted relation name.
    """

    tokens: list[tuple[str, str, int, int]] = []
    word_re = _TSQL_WORD_RE if rules.tsql_sigils else _WORD_RE
    length = len(sql)
    index = 0
    while index < length:
        inert = _INERT_RUN_RE.match(sql, index)
        if inert is not None:
            index = inert.end()
            continue
        character = sql[index]
        if character == "-" and sql.startswith("--", index):
            follower = sql[index + 2 : index + 3]
            if (
                rules.mysql_dash_comments
                and follower
                and not (follower.isspace() or ord(follower) < 32 or ord(follower) == 127)
            ):
                index += 2
                continue
            index = _line_comment_end(sql, index + 2, rules)
            continue
        if character == "#" and rules.hash_comments:
            index = _line_comment_end(sql, index + 1, rules)
            continue
        if character == "/" and sql.startswith("/*", index):
            index = _block_comment_end(sql, index, rules)
            continue
        if character == "'" or character == '"' or (character == "`" and rules.backtick_quotes):
            if character == "'":
                previous = tokens[-1] if tokens else None
                escape_string = (
                    rules.postgres_strings
                    and previous is not None
                    and previous[3] == index
                    and sql[previous[2] : index] in {"e", "E"}
                )
                backslash = rules.single_quote_backslash or escape_string
            elif character == '"':
                if rules.postgres_strings and index >= 2 and sql[index - 2 : index] in {"U&", "u&"}:
                    raise RedactionDriftError(
                        "guarded PostgreSQL queries do not accept Unicode-escaped identifiers; "
                        "use the ordinary quoted identifier spelling.",
                        code="guarded_sql_syntax_unsupported",
                    )
                backslash = rules.double_quote_backslash
            else:
                backslash = False
            end, value = _quoted_region(sql, index, character, backslash=backslash, doubling=True)
            tokens.append(("identifier", value, index, end))
            index = end
            continue
        if character == "[" and rules.bracket_quotes:
            end, value = _quoted_region(
                sql, index, "]", backslash=False, doubling=rules.bracket_doubling
            )
            tokens.append(("identifier", value, index, end))
            index = end
            continue
        if character == "$" and rules.postgres_strings:
            tag = _DOLLAR_TAG_RE.match(sql, index)
            if tag is not None:
                closing = sql.find(tag.group(0), tag.end())
                index = length if closing < 0 else closing + len(tag.group(0))
                continue
            index += 1
            continue
        if character in ".,();{":
            tokens.append((character, character, index, index + 1))
            index += 1
            continue
        if character == "\\":
            index += 2 if sql.startswith("N", index + 1) else 1
            continue
        number = _NUMBER_RE.match(sql, index)
        if number is not None:
            index = number.end()
            continue
        if rules.oracle_quotes and character in "qQnN":
            end = _oracle_quote_end(sql, index)
            if end is not None:
                index = end
                continue
        word = word_re.match(sql, index)
        if word is not None:
            tokens.append(("identifier", word.group(0), index, word.end()))
            index = word.end()
            continue
        index += 1
    return tokens


def _keyword(token: tuple[str, str, int, int]) -> str:
    return token[1].upper() if token[0] == "identifier" else ""


def _is_quoted(token: tuple[str, str, int, int]) -> bool:
    """Return whether an identifier token was written inside quotes."""

    return token[3] - token[2] != len(token[1])


def _parenthesis_pairs(
    tokens: Sequence[tuple[str, str, int, int]],
) -> tuple[dict[int, int], dict[int, int]]:
    """Map each matched opening parenthesis to its close, and back."""

    closes: dict[int, int] = {}
    opens: dict[int, int] = {}
    stack: list[int] = []
    for index, token in enumerate(tokens):
        if token[0] == "(":
            stack.append(index)
        elif token[0] == ")" and stack:
            opening = stack.pop()
            closes[opening] = index
            opens[index] = opening
    return closes, opens


def _relation_list_commas(tokens: Sequence[tuple[str, str, int, int]]) -> set[int]:
    """Return the commas that separate relations in a FROM-like list.

    One forward pass keeps, per parenthesis level, the latest clause keyword
    seen at that level. A comma belongs to a relation list when the nearest
    such keyword, looking outward through grouping parentheses, opens one.
    A parenthesis that follows an ordinary name is a call or an IN list,
    which ends the search.

    A quoted word is a name, never a keyword. A word that would end the list
    must also not be a qualified column ("a.order") or part of a MySQL index
    hint ("USE INDEX FOR ORDER BY (i)"), which sits inside the FROM clause.
    """

    commas: set[int] = set()
    frames: list[list[Any]] = [[None, False]]
    relation_words = _RELATION_PREFIXES | _RELATION_MODIFIERS
    for index, token in enumerate(tokens):
        kind = token[0]
        if kind == "(":
            before = tokens[index - 1] if index else None
            call = (
                before is not None
                and before[0] == "identifier"
                and before[1].upper() not in relation_words
                and not (index >= 2 and tokens[index - 2][0] == "{")
            )
            frames.append([None, call])
        elif kind == ")":
            if len(frames) > 1:
                frames.pop()
        elif kind == "identifier" and not _is_quoted(token):
            keyword = token[1].upper()
            if keyword in _RELATION_LIST_ENDS:
                before = tokens[index - 1] if index else None
                if before is None or (before[0] != "." and _keyword(before) != "FOR"):
                    frames[-1][0] = False
            elif keyword in _RELATION_LIST_STARTS:
                frames[-1][0] = True
        elif kind == ",":
            for state, call in reversed(frames):
                if state is not None:
                    if state:
                        commas.add(index)
                    break
                if call:
                    break
    return commas


def _cte_scopes(
    query: str,
    tokens: Sequence[tuple[str, str, int, int]],
    dialect: Dialect,
    closes: Mapping[int, int],
) -> dict[str, list[tuple[int, int]]]:
    """Return where each common table expression name shadows a table.

    A WITH clause at the start of the statement, after any leading
    semicolons, or at the start of a parenthesized query block is read. A
    name is visible after its body ends, or from its body on when the clause
    is recursive, until the end of the statement or of the enclosing block.
    """

    scopes: dict[str, list[tuple[int, int]]] = {}

    def read_with(with_index: int, limit: int, default_end: int) -> None:
        index = with_index + 1
        recursive = index < limit and _keyword(tokens[index]) == "RECURSIVE"
        if recursive:
            index += 1
        visible: dict[str, int] = {}
        while index < limit and tokens[index][0] == "identifier":
            key = _identifier_comparison_key(query, tokens[index], dialect)
            index += 1
            if index < limit and tokens[index][0] == "(":
                column_list_end = closes.get(index)
                if column_list_end is None or column_list_end >= limit:
                    return
                index = column_list_end + 1
            if index >= limit or _keyword(tokens[index]) != "AS":
                return
            index += 1
            if index < limit and _keyword(tokens[index]) == "NOT":
                index += 1
                if index >= limit or _keyword(tokens[index]) != "MATERIALIZED":
                    return
                index += 1
            elif index < limit and _keyword(tokens[index]) == "MATERIALIZED":
                index += 1
            if index >= limit or tokens[index][0] != "(":
                return
            body_end = closes.get(index)
            if body_end is None or body_end >= limit:
                return
            visible.setdefault(key, tokens[index][3] if recursive else tokens[body_end][3])
            index = body_end + 1
            if index >= limit or tokens[index][0] != ",":
                break
            index += 1
        scope_end = default_end
        depth = 0
        for kind, _value, start, _end in tokens[index:limit]:
            if kind == "(":
                depth += 1
            elif kind == ")":
                depth = max(0, depth - 1)
            elif kind == ";" and depth == 0:
                scope_end = start
                break
        for key, visible_from in visible.items():
            scopes.setdefault(key, []).append((visible_from, scope_end))

    first = 0
    while first < len(tokens) and tokens[first][0] == ";":
        first += 1
    if first < len(tokens) and _keyword(tokens[first]) == "WITH":
        read_with(first, len(tokens), len(query))
    for index, token in enumerate(tokens):
        if token[0] != "(" or index + 1 >= len(tokens) or _keyword(tokens[index + 1]) != "WITH":
            continue
        close = closes.get(index)
        if close is not None:
            read_with(index + 1, close, tokens[close][2])
    return scopes


def _skip_relation_decorations(
    tokens: Sequence[tuple[str, str, int, int]],
    previous: int,
    opens: Mapping[int, int],
) -> int:
    """Step back over what may sit between a relation keyword and a name."""

    while previous >= 0:
        token = tokens[previous]
        if token[0] == "(" or _keyword(token) in _RELATION_MODIFIERS:
            previous -= 1
        elif token[0] == "identifier" and previous and tokens[previous - 1][0] == "{":
            # The ODBC outer join escape: "FROM {OJ records r LEFT JOIN ...}".
            previous -= 2
        else:
            break
    # SQL Server accepts TOP (n) [PERCENT] between DELETE, UPDATE, INSERT, or
    # MERGE and the target table.
    candidate = previous
    if candidate >= 0 and _keyword(tokens[candidate]) == "PERCENT":
        candidate -= 1
    if candidate >= 0 and tokens[candidate][0] == ")":
        opening = opens.get(candidate)
        if opening is not None and opening > 0 and _keyword(tokens[opening - 1]) == "TOP":
            previous = opening - 2
    return previous


def _relation_referenced(
    query: str,
    tokens: Sequence[tuple[str, str, int, int]],
    identifier: str,
    dialect: Dialect,
) -> bool:
    """Return whether one reading names ``identifier`` as a relation."""

    catalog_name = _catalog_identifier(dialect, identifier)
    folded_name = catalog_name.casefold()
    exact_case = dialect.name in {"postgresql", "oracle"}
    closes, opens = _parenthesis_pairs(tokens)
    scopes: dict[str, list[tuple[int, int]]] | None = None
    relation_commas: set[int] | None = None
    for index, token in enumerate(tokens):
        if token[0] != "identifier":
            continue
        if exact_case:
            if _identifier_comparison_key(query, token, dialect) != catalog_name:
                continue
        elif token[1].casefold() != folded_name:
            continue
        previous = index - 1
        if scopes is None:
            scopes = _cte_scopes(query, tokens, dialect, closes)
        key = _identifier_comparison_key(query, token, dialect)
        in_cte_scope = any(start <= token[2] < end for start, end in scopes.get(key, ()))
        if in_cte_scope and not (previous >= 0 and tokens[previous][0] == "."):
            continue
        following = index + 1
        if (
            following + 1 < len(tokens)
            and tokens[following][0] == "."
            and tokens[following + 1][0] == "identifier"
            # A number or an operator in between ("records + 1.5 AS a") means
            # the dot does not qualify a column of this name.
            and not query[token[3] : tokens[following][2]].strip()
            and not query[tokens[following][3] : tokens[following + 1][2]].strip()
        ):
            continue
        # A qualifier may be empty ("archive..records", ".records"), and then
        # the word before the dot can be the relation keyword itself.
        while previous >= 0 and tokens[previous][0] == ".":
            previous -= 1
            if (
                previous >= 0
                and tokens[previous][0] == "identifier"
                and (
                    _is_quoted(tokens[previous])
                    or _keyword(tokens[previous]) not in _RELATION_PREFIXES
                )
            ):
                previous -= 1
        if (
            previous >= 0
            and _keyword(tokens[previous]) == "IN"
            and dialect.name not in _PARENTHESIZED_IN_ENGINES
        ):
            return True
        previous = _skip_relation_decorations(tokens, previous, opens)
        if previous < 0:
            continue
        before = tokens[previous]
        if _keyword(before) in _RELATION_PREFIXES:
            return True
        if before[0] == ",":
            if relation_commas is None:
                relation_commas = _relation_list_commas(tokens)
            if previous in relation_commas:
                return True
    return False


def _statement_count(tokens: Sequence[tuple[str, str, int, int]]) -> int:
    """Count statements separated by top-level semicolons."""

    statements = 0
    depth = 0
    open_statement = False
    for kind, _value, _start, _end in tokens:
        if kind == ";" and depth == 0:
            if open_statement:
                statements += 1
                open_statement = False
            continue
        if kind == "(":
            depth += 1
        elif kind == ")":
            depth = max(0, depth - 1)
        open_statement = True
    return statements + (1 if open_statement else 0)


def _slot_word_in_code(
    query: str,
    tokens: Sequence[tuple[str, str, int, int]],
    slot_offset: int,
    word: str,
) -> bool:
    """Return whether one reading sees a {slot} word as SQL code."""

    start = slot_offset + 1
    end = start + len(word)
    return (
        any(token[0] == "identifier" and token[2] == start and token[3] == end for token in tokens)
        and query[start:end] == word
    )


def _relation_is_in_sql_code(query: str, identifier: str, dialect: Dialect) -> bool:
    """Return whether any reading of ``query`` names ``identifier`` as a relation."""

    return any(
        _relation_referenced(query, _read_code_tokens(query, rules), identifier, dialect)
        for rules in _dialect_lex_rules(dialect)
    )


def _assert_guarded_query_text(
    query: str,
    scan_query: str,
    *,
    primary_offset: int,
    predicate_offset: int,
    primary_table: str,
    dialect: Dialect,
) -> None:
    """Refuse guarded query text that could reach the primary table directly.

    ``query`` is the caller's text with its slots. ``scan_query`` has the
    slots replaced by a placeholder relation and the caller's predicate
    fragments, so a raw reference inside a combined fragment is found too.
    Every reading must see both slots as code, none may name the primary
    table as a relation, and none may see a second statement.
    """

    readings = _dialect_lex_rules(dialect)
    for rules in readings:
        tokens = _read_code_tokens(query, rules)
        if not _slot_word_in_code(query, tokens, primary_offset, "primary") or not (
            _slot_word_in_code(query, tokens, predicate_offset, "predicate")
        ):
            raise RedactionDriftError(
                "guarded query slots must appear in SQL code, not in a literal or comment."
            )
    scan_tokens = [_read_code_tokens(scan_query, rules) for rules in readings]
    for tokens in scan_tokens:
        if _relation_referenced(scan_query, tokens, primary_table, dialect):
            raise RedactionDriftError(
                "a guarded query must access the mapped primary table only through {primary}."
            )
    for tokens in scan_tokens:
        if _statement_count(tokens) > 1:
            raise RedactionDriftError(
                "a guarded query must be one SQL statement; send each statement separately.",
                code="guarded_sql_multiple_statements",
            )


@contextmanager
def _fail_closed(label: str) -> Iterator[None]:
    """Convert a raw driver error on a serve-path entry point into a refusal.

    :class:`RedactionDriftError` (already a refusal) passes through; a closed
    connection, corrupt file, or any other driver error becomes the standard
    refusal so callers' ``except RedactionDriftError`` handlers still catch it.
    """

    try:
        yield
    except RedactionDriftError:
        raise
    except Exception:
        # A driver error can also mean the mapping names a column the store
        # does not have or cannot compare, such as a PostgreSQL BOOLEAN flag.
        raise RedactionDriftError(
            f"{label} is unreachable, unreadable, or does not match the configured "
            "mapping; refusing normal output."
        ) from None


@dataclass(frozen=True, init=False)
class SqlPredicate:
    """Parameterized SQL fragment (qmark form) intended for a WHERE clause.

    Low-level unbound predicates expose ``sql`` and ``params`` for query
    composition. A predicate returned by :class:`AttachedGuard` is bound to
    its verified snapshot and must execute through :meth:`fetchall`.
    """

    _sql: str
    _params: tuple[Any, ...] = ()
    _access_check: Callable[[], None] | None = field(default=None, compare=False, repr=False)
    _bound_connection: Any = field(default=None, compare=False, repr=False)
    _bound_dialect: Dialect | None = field(default=None, compare=False, repr=False)
    _primary_relation_sql: str | None = field(default=None, compare=False, repr=False)
    _primary_table_name: str | None = field(default=None, compare=False, repr=False)
    _guarded_primary_sql: str | None = field(default=None, compare=False, repr=False)
    _guarded_primary_params: tuple[Any, ...] = field(default=(), compare=False, repr=False)
    # The text the direct-table check reads in place of this fragment: the
    # caller's own SQL, with guard-built clauses reduced to a constant.
    _scan_sql: str = field(default="", compare=False, repr=False)
    # A cheap proof that the bound snapshot is still open, used before
    # execution; fetchall() still runs the full recheck.
    _active_check: Callable[[], None] | None = field(default=None, compare=False, repr=False)

    def __init__(
        self,
        sql: str,
        params: tuple[Any, ...] = (),
        *,
        _access_check: Callable[[], None] | None = None,
        _bound_connection: Any = None,
        _bound_dialect: Dialect | None = None,
        _primary_relation_sql: str | None = None,
        _primary_table_name: str | None = None,
        _guarded_primary_sql: str | None = None,
        _guarded_primary_params: tuple[Any, ...] = (),
        _scan_sql: str | None = None,
        _active_check: Callable[[], None] | None = None,
    ) -> None:
        if type(sql) is not str or not sql.strip():
            raise RedactionDriftError("a SQL predicate must be a non-empty string")
        if isinstance(params, (str, bytes, bytearray, Mapping)):
            raise RedactionDriftError(
                "SQL predicate parameters must be a finite positional collection"
            )
        try:
            stable_params = tuple(params)
        except Exception:
            raise RedactionDriftError(
                "SQL predicate parameters must be a finite collection"
            ) from None
        if _scan_sql is not None and (type(_scan_sql) is not str or not _scan_sql.strip()):
            raise RedactionDriftError("a SQL predicate scan text must be a non-empty string")
        object.__setattr__(self, "_sql", sql)
        object.__setattr__(self, "_params", stable_params)
        object.__setattr__(self, "_access_check", _access_check)
        object.__setattr__(self, "_bound_connection", _bound_connection)
        object.__setattr__(self, "_bound_dialect", _bound_dialect)
        object.__setattr__(self, "_primary_relation_sql", _primary_relation_sql)
        object.__setattr__(self, "_primary_table_name", _primary_table_name)
        object.__setattr__(self, "_guarded_primary_sql", _guarded_primary_sql)
        object.__setattr__(self, "_guarded_primary_params", tuple(_guarded_primary_params))
        object.__setattr__(self, "_scan_sql", sql if _scan_sql is None else _scan_sql)
        object.__setattr__(self, "_active_check", _active_check)

    def _assert_access(self) -> None:
        if self._access_check is not None:
            self._access_check()

    def _assert_active(self) -> None:
        """Refuse early when the bound snapshot has ended."""

        check = self._active_check if self._active_check is not None else self._access_check
        if check is not None:
            check()

    def _assert_raw_access(self) -> None:
        if self._access_check is not None:
            raise RedactionDriftError(
                "a snapshot-bound SQL predicate must be executed with fetchall(); "
                "raw fragments cannot prove the snapshot at execution time.",
                code="sql_snapshot_execution_required",
            )
        self._assert_access()

    @property
    def sql(self) -> str:
        self._assert_raw_access()
        return self._sql

    @property
    def params(self) -> tuple[Any, ...]:
        self._assert_raw_access()
        return self._params

    def render(self, dialect: Dialect | str) -> tuple[str, Any]:
        self._assert_raw_access()
        return dialect_for(dialect).render(self._sql, self._params)

    def fetchall(
        self,
        query: str,
        *,
        params_before: Sequence[Any] = (),
        params_after: Sequence[Any] = (),
    ) -> list[tuple]:
        """Execute and finish one snapshot-bound query.

        ``query`` must contain one ``{primary}`` slot and one ``{predicate}``
        slot. The primary slot is replaced with a guarded subquery over the
        same qualified relation used during verification. Applying the guard
        inside that relation prevents an outer condition from restoring an
        excluded row. Parameters before and after the predicate slot are
        supplied separately so their order stays explicit. The complete
        result is fetched before the snapshot is checked again.
        """

        if self._access_check is None or self._bound_connection is None:
            raise RedactionDriftError(
                "fetchall() requires a predicate from an attached SQL guard.",
                code="sql_snapshot_execution_required",
            )
        if self._bound_dialect is None:
            raise RedactionDriftError(
                "the attached SQL predicate has no bound dialect.",
                code="sql_snapshot_execution_required",
            )
        if (
            self._primary_relation_sql is None
            or self._primary_table_name is None
            or self._guarded_primary_sql is None
        ):
            raise RedactionDriftError(
                "the attached SQL predicate has no bound primary relation.",
                code="sql_snapshot_execution_required",
            )
        if (
            type(query) is not str
            or query.count(_PRIMARY_SLOT) != 1
            or query.count(_PREDICATE_SLOT) != 1
        ):
            raise RedactionDriftError(
                "a guarded query must contain exactly one {primary} slot and one {predicate} slot."
            )
        primary_index = query.index(_PRIMARY_SLOT)
        predicate_index = query.index(_PREDICATE_SLOT)
        if primary_index > predicate_index:
            raise RedactionDriftError(
                "the {primary} slot must appear before the {predicate} slot in a guarded query."
            )
        if not _slot_is_sql_code(
            query, _PRIMARY_SLOT, self._bound_dialect
        ) or not _slot_is_sql_code(
            query,
            _PREDICATE_SLOT,
            self._bound_dialect,
        ):
            raise RedactionDriftError(
                "guarded query slots must appear in SQL code, not in a literal or comment."
            )
        slot_relation = "jaenys_guarded_relation"
        if slot_relation.casefold() == self._primary_table_name.casefold():
            slot_relation += "_slot"
        # The check reads the statement as it will run: caller fragments
        # combined into the predicate are scanned in place, and only the
        # guard's own clauses are reduced to a constant.
        scan_query = query.replace(_PRIMARY_SLOT, slot_relation).replace(
            _PREDICATE_SLOT, f" ({self._scan_sql}) "
        )
        _assert_guarded_query_text(
            query,
            scan_query,
            primary_offset=primary_index,
            predicate_offset=predicate_index,
            primary_table=self._primary_table_name,
            dialect=self._bound_dialect,
        )
        if isinstance(params_before, (str, bytes, bytearray, Mapping)) or isinstance(
            params_after, (str, bytes, bytearray, Mapping)
        ):
            raise RedactionDriftError("guarded query parameters must be positional collections")
        try:
            leading = tuple(params_before)
            trailing = tuple(params_after)
        except Exception:
            raise RedactionDriftError(
                "guarded query parameters must be finite collections"
            ) from None
        before_primary = query[:primary_index]
        between_slots = query[primary_index + len(_PRIMARY_SLOT) : predicate_index]
        before_primary_count = _qmark_count(before_primary, self._bound_dialect)
        between_count = _qmark_count(between_slots, self._bound_dialect)
        if len(leading) != before_primary_count + between_count:
            raise RedactionDriftError(
                "params_before must match the query placeholders before {predicate}."
            )
        guarded_alias = self._bound_dialect.quote_identifier("jaenys_primary")
        guarded_relation = (
            f"(SELECT {guarded_alias}.* FROM {self._primary_relation_sql} {guarded_alias} "
            f"WHERE {self._guarded_primary_sql})"
        )
        before_primary_params = leading[:before_primary_count]
        between_params = leading[before_primary_count:]
        self._assert_access()
        sql = query.replace(_PRIMARY_SLOT, guarded_relation).replace(
            _PREDICATE_SLOT,
            self._sql,
        )
        try:
            rows = _fetchall(
                self._bound_connection,
                self._bound_dialect,
                sql,
                before_primary_params
                + self._guarded_primary_params
                + between_params
                + self._params
                + trailing,
            )
        except RedactionDriftError:
            raise
        except Exception:
            raise RedactionDriftError(
                "the guarded SQL query failed; refusing normal output."
            ) from None
        self._assert_access()
        return rows

    def and_(self, *others: "SqlPredicate") -> "SqlPredicate":
        """Combine this predicate with other parameterized WHERE fragments."""

        return combine_predicates(self, *others)


def combine_predicates(*predicates: SqlPredicate) -> SqlPredicate:
    """Join one or more :class:`SqlPredicate` objects with ``AND``.

    This is intentionally not a query builder.  It only preserves the SQL
    fragments and parameter order supplied by the caller, while wrapping each
    fragment so a guard predicate cannot be weakened by operator precedence.

    Caller fragments should bind values through placeholders rather than
    embed values in string literals. For a non-qmark driver, a literal
    question mark outside a quoted region is written as ``??``. This escape
    supports engine operators whose spelling is otherwise indistinguishable
    from a bind. PostgreSQL ``?|`` and ``?&`` operators are recognized
    directly; its bare ``?`` operator still uses ``??``. A qmark driver
    cannot distinguish that bare operator from a bind and refuses it.

    When the combined predicate runs through :meth:`SqlPredicate.fetchall`,
    each caller fragment is checked like the query text around it, so a
    fragment that reads the mapped primary table directly refuses.
    """

    if not predicates:
        raise RedactionDriftError("combine_predicates needs at least one predicate")
    checked: list[SqlPredicate] = []
    for predicate in predicates:
        if not isinstance(predicate, SqlPredicate):
            raise RedactionDriftError("combine_predicates accepts SqlPredicate objects only")
        predicate._assert_active()
        if not predicate._sql.strip():
            raise RedactionDriftError("a SQL predicate must not be empty")
        checked.append(predicate)
    access_checks = tuple(
        predicate._access_check for predicate in checked if predicate._access_check is not None
    )
    active_checks = tuple(
        predicate._active_check if predicate._active_check is not None else predicate._access_check
        for predicate in checked
        if predicate._active_check is not None or predicate._access_check is not None
    )
    bound_predicates = [
        predicate for predicate in checked if predicate._bound_connection is not None
    ]
    if bound_predicates:
        bound_connection = bound_predicates[0]._bound_connection
        bound_dialect = bound_predicates[0]._bound_dialect
        primary_relation_sql = bound_predicates[0]._primary_relation_sql
        primary_table_name = bound_predicates[0]._primary_table_name
        guarded_primary_sql = bound_predicates[0]._guarded_primary_sql
        guarded_primary_params = bound_predicates[0]._guarded_primary_params
        if any(
            predicate._bound_connection is not bound_connection
            or predicate._bound_dialect != bound_dialect
            or predicate._primary_relation_sql != primary_relation_sql
            or predicate._primary_table_name != primary_table_name
            or predicate._guarded_primary_sql != guarded_primary_sql
            or predicate._guarded_primary_params != guarded_primary_params
            for predicate in bound_predicates[1:]
        ):
            raise RedactionDriftError(
                "snapshot-bound predicates from different connections cannot be combined."
            )
    else:
        bound_connection = None
        bound_dialect = None
        primary_relation_sql = None
        primary_table_name = None
        guarded_primary_sql = None
        guarded_primary_params = ()

    def _check_all() -> None:
        for check in access_checks:
            check()

    def _check_active() -> None:
        for check in active_checks:
            check()

    return SqlPredicate(
        sql=" AND ".join(f"({predicate._sql})" for predicate in checked),
        params=tuple(value for predicate in checked for value in predicate._params),
        _access_check=_check_all if access_checks else None,
        _bound_connection=bound_connection,
        _bound_dialect=bound_dialect,
        _primary_relation_sql=primary_relation_sql,
        _primary_table_name=primary_table_name,
        _guarded_primary_sql=guarded_primary_sql,
        _guarded_primary_params=guarded_primary_params,
        _scan_sql=" AND ".join(f"({predicate._scan_sql})" for predicate in checked),
        _active_check=_check_active if active_checks else None,
    )


def _fetchall(conn: Any, dialect: Dialect, sql: str, params: Sequence[Any] = ()) -> list[tuple]:
    """Render and execute one statement, returning every row.

    PEP 249 drivers (pyodbc, psycopg, ...) get an explicit cursor that is
    closed afterward so open cursors don't hold locks (notably on MSSQL);
    sqlite3-style connections that execute directly reuse the connection's
    own result object and need no separate close.
    """

    rendered_sql, rendered_params = dialect.render(sql, params)
    if hasattr(conn, "cursor"):
        cursor = conn.cursor()
        try:
            cursor.execute(rendered_sql, rendered_params)
            return list(cursor.fetchall())
        finally:
            cursor.close()
    cursor = conn.execute(rendered_sql, rendered_params)
    try:
        return list(cursor.fetchall())
    finally:
        close = getattr(cursor, "close", None)
        if close is not None:
            close()


def _fetchone(conn: Any, dialect: Dialect, sql: str, params: Sequence[Any] = ()) -> tuple | None:
    """Render and execute one statement, returning the first row (or None)."""

    rendered_sql, rendered_params = dialect.render(sql, params)
    if hasattr(conn, "cursor"):
        cursor = conn.cursor()
        try:
            cursor.execute(rendered_sql, rendered_params)
            return cursor.fetchone()
        finally:
            cursor.close()
    cursor = conn.execute(rendered_sql, rendered_params)
    try:
        return cursor.fetchone()
    finally:
        close = getattr(cursor, "close", None)
        if close is not None:
            close()


def _iter_rows(
    conn: Any,
    dialect: Dialect,
    sql: str,
    params: Sequence[Any] = (),
    *,
    batch_size: int = 1000,
) -> Iterator[tuple]:
    """Stream statement rows without materializing a primary store in memory."""

    rendered_sql, rendered_params = dialect.render(sql, params)
    if hasattr(conn, "cursor"):
        cursor = conn.cursor()
        try:
            cursor.execute(rendered_sql, rendered_params)
            while rows := cursor.fetchmany(batch_size):
                yield from rows
        finally:
            with suppress(Exception):
                cursor.close()
        return
    cursor = conn.execute(rendered_sql, rendered_params)
    try:
        while rows := cursor.fetchmany(batch_size):
            yield from rows
    finally:
        with suppress(Exception):
            close = getattr(cursor, "close", None)
            if close is not None:
                close()


# ---------------------------------------------------------------------------
# Introspection
# ---------------------------------------------------------------------------


def _information_schema_relation(
    dialect: Dialect, namespace: str | None, relation: str
) -> tuple[str, str | None]:
    """Return an information-schema relation and the schema filter to use."""

    parts = dialect.namespace_parts(namespace)
    if dialect.name == "mssql" and len(parts) == 2:
        database, schema = parts
        return f"{dialect.quote_identifier(database)}.information_schema.{relation}", schema
    return f"information_schema.{relation}", namespace


def _catalog_identifier(dialect: Dialect, name: str) -> str:
    """Return the spelling used by quoted SQL generated for this dialect."""

    dialect.quote_identifier(name)
    if dialect.identifier_case == "upper":
        return name.upper()
    if dialect.identifier_case == "lower":
        return name.lower()
    return name


def _column_key(dialect: Dialect, name: str) -> str:
    """Normalize only on engines whose column lookup is case-insensitive."""

    if dialect.name in {"sqlite", "mysql", "tidb", "mssql"}:
        return name.lower()
    return _catalog_identifier(dialect, name)


def _assert_mapping_roles_distinct(mapping: SchemaMapping, dialect: Dialect) -> None:
    """Refuse role aliases that resolve to one SQL identifier."""

    if _column_key(dialect, mapping.record_id_column) == _column_key(dialect, mapping.flag_column):
        raise RedactionDriftError("record_id_column and flag_column must differ")
    if _column_key(dialect, mapping.span_member_id_column) == _column_key(
        dialect, mapping.span_group_id_column
    ):
        raise RedactionDriftError("span_member_id_column and span_group_id_column must differ")
    if mapping.span_group_version_column is not None and _column_key(
        dialect, mapping.span_group_version_column
    ) == _column_key(dialect, mapping.span_group_id_column):
        raise RedactionDriftError("span_group_version_column and span_group_id_column must differ")
    if _column_key(dialect, "position") in {
        _column_key(dialect, mapping.span_member_id_column),
        _column_key(dialect, mapping.span_group_id_column),
    }:
        raise RedactionDriftError("span member columns must not use the reserved position column")
    mirror_columns = {
        _column_key(dialect, mapping.mirror_id_column),
        _column_key(dialect, mapping.mirror_reason_column),
        _column_key(dialect, mapping.mirror_flag_column),
    }
    if len(mirror_columns) != 3:
        raise RedactionDriftError(
            "mirror_id_column, mirror_reason_column, and mirror_flag_column must differ"
        )
    span_tables = {
        _column_key(dialect, mapping.span_member_table),
        _column_key(dialect, mapping.mirror_table),
    }
    expected_span_tables = 2
    if mapping.span_group_table is not None:
        span_tables.add(_column_key(dialect, mapping.span_group_table))
        expected_span_tables += 1
    if len(span_tables) != expected_span_tables:
        raise RedactionDriftError("span member, mirror, and group tables must differ")
    if mapping.meta_table is not None and _column_key(dialect, mapping.meta_table) == _column_key(
        dialect, mapping.record_table
    ):
        raise RedactionDriftError("meta_table and record_table must differ")


def _assert_mysql_innodb_tables(
    conn: Any,
    relations: Iterable[tuple[str | None, str]],
    *,
    dialect: Dialect,
) -> None:
    """Require transactional storage for every MySQL table used by a guard."""

    if dialect.name != "mysql":
        return
    for namespace, table_name in relations:
        catalog_table = _catalog_identifier(dialect, table_name)
        if namespace:
            sql = (
                "SELECT engine FROM information_schema.tables "
                "WHERE table_schema = ? AND table_name = ?"
            )
            params: tuple[Any, ...] = (
                _catalog_identifier(dialect, namespace),
                catalog_table,
            )
        else:
            sql = (
                "SELECT engine FROM information_schema.tables "
                "WHERE table_schema = DATABASE() AND table_name = ?"
            )
            params = (catalog_table,)
        row = _fetchone(conn, dialect, sql, params)
        if row is None or not isinstance(row[0], str) or row[0].upper() != "INNODB":
            location = f"{namespace}.{table_name}" if namespace else table_name
            raise RedactionDriftError(
                f"MySQL table {location} must use InnoDB for a stable guarded snapshot.",
                code="sql_snapshot_missing",
            )


def _assert_single_namespace_roles_distinct(mapping: SchemaMapping, dialect: Dialect) -> None:
    """Refuse mappings that assign primary and span roles to one relation."""

    primary_relations = [mapping.record_table]
    if mapping.meta_table is not None:
        primary_relations.append(mapping.meta_table)
    span_relations = [mapping.span_member_table, mapping.mirror_table]
    if mapping.span_group_table is not None:
        span_relations.append(mapping.span_group_table)
    primary_keys = {_column_key(dialect, name) for name in primary_relations}
    span_keys = {_column_key(dialect, name) for name in span_relations}
    if primary_keys.intersection(span_keys):
        raise RedactionDriftError(
            "primary and span table roles must use distinct relation names when they "
            "share one SQL namespace."
        )


def _namespaces_match(
    dialect: Dialect,
    primary_namespace: str,
    span_namespace: str | None,
) -> bool:
    """Return whether two explicit namespaces name the same SQL scope."""

    primary_parts = dialect.namespace_parts(primary_namespace)
    span_parts = dialect.namespace_parts(span_namespace)
    if dialect.name == "sqlite" and not span_parts:
        span_parts = ("main",)
    if len(primary_parts) != len(span_parts):
        return False
    if dialect.name in {"sqlite", "mysql", "tidb", "mssql"}:
        return tuple(part.casefold() for part in primary_parts) == tuple(
            part.casefold() for part in span_parts
        )
    if dialect.identifier_case == "upper":
        return tuple(part.upper() for part in primary_parts) == tuple(
            part.upper() for part in span_parts
        )
    if dialect.identifier_case == "lower":
        return tuple(part.lower() for part in primary_parts) == tuple(
            part.lower() for part in span_parts
        )
    return primary_parts == span_parts


def table_exists(
    conn: Any,
    table_name: str,
    *,
    dialect: Dialect | str = SQLITE,
    namespace: str | None = None,
) -> bool:
    dialect = dialect_for(dialect)
    if dialect.introspection == INTROSPECTION_SQLITE:
        prefix = dialect.namespace_prefix(namespace or "main")
        # sqlite_master keeps the creation-time spelling, but SQLite resolves
        # identifiers case-insensitively, so existence must be checked the
        # same way: a span table created as SPAN_MEMBERS is the same table
        # the queries will reach, and missing it here would drop the span
        # exclusion instead of applying it.
        row = _fetchone(
            conn,
            dialect,
            f"SELECT name FROM {prefix}sqlite_master "
            "WHERE type = 'table' AND lower(name) = lower(?)",
            (table_name,),
        )
        return row is not None
    if dialect.introspection == INTROSPECTION_ORACLE:
        sql = "SELECT table_name FROM all_tables WHERE table_name = ?"
        params: tuple[Any, ...] = (_catalog_identifier(dialect, table_name),)
        if namespace:
            sql += " AND owner = ?"
            params += (_catalog_identifier(dialect, namespace),)
        else:
            sql += " AND owner = SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA')"
        return _fetchone(conn, dialect, sql, params) is not None
    information_schema_tables, schema_namespace = _information_schema_relation(
        dialect, namespace, "tables"
    )
    table_match = "BINARY table_name = BINARY ?" if dialect.name == "tidb" else "table_name = ?"
    sql = f"SELECT table_name FROM {information_schema_tables} WHERE {table_match}"
    params = (_catalog_identifier(dialect, table_name),)
    if schema_namespace:
        schema_match = (
            "BINARY table_schema = BINARY ?" if dialect.name == "tidb" else "table_schema = ?"
        )
        sql += f" AND {schema_match}"
        params += (_catalog_identifier(dialect, schema_namespace),)
    elif dialect.current_schema_expr:
        # Unqualified lookups must not false-positive on a same-named table in
        # another schema.  The expression is a trusted dialect constant, not
        # user input, so it is interpolated rather than bound.
        if dialect.name == "tidb":
            sql += f" AND BINARY table_schema = BINARY {dialect.current_schema_expr}"
        else:
            sql += f" AND table_schema = {dialect.current_schema_expr}"
    return _fetchone(conn, dialect, sql, params) is not None


def table_columns(
    conn: Any,
    table_name: str,
    *,
    dialect: Dialect | str = SQLITE,
    namespace: str | None = None,
) -> set[str]:
    """Return column names in the form used by generated quoted SQL."""

    dialect = dialect_for(dialect)
    if dialect.introspection == INTROSPECTION_SQLITE:
        prefix = dialect.namespace_prefix(namespace or "main")
        table_sql = dialect.quote_identifier(table_name)
        # table_info leaves out generated columns, which queries can read like
        # any other. SQLite before 3.26 has no table_xinfo and returns nothing.
        rows = _fetchall(conn, dialect, f"PRAGMA {prefix}table_xinfo({table_sql})")
        if not rows:
            rows = _fetchall(conn, dialect, f"PRAGMA {prefix}table_info({table_sql})")
        return {_column_key(dialect, str(row[1])) for row in rows}
    if dialect.introspection == INTROSPECTION_ORACLE:
        sql = "SELECT column_name FROM all_tab_columns WHERE table_name = ?"
        params: tuple[Any, ...] = (_catalog_identifier(dialect, table_name),)
        if namespace:
            sql += " AND owner = ?"
            params += (_catalog_identifier(dialect, namespace),)
        else:
            sql += " AND owner = SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA')"
        return {_column_key(dialect, str(row[0])) for row in _fetchall(conn, dialect, sql, params)}
    information_schema_columns, schema_namespace = _information_schema_relation(
        dialect, namespace, "columns"
    )
    table_match = "BINARY table_name = BINARY ?" if dialect.name == "tidb" else "table_name = ?"
    sql = f"SELECT column_name FROM {information_schema_columns} WHERE {table_match}"
    params = (_catalog_identifier(dialect, table_name),)
    if schema_namespace:
        schema_match = (
            "BINARY table_schema = BINARY ?" if dialect.name == "tidb" else "table_schema = ?"
        )
        sql += f" AND {schema_match}"
        params += (_catalog_identifier(dialect, schema_namespace),)
    elif dialect.current_schema_expr:
        # Same-named tables in other schemas would otherwise union their
        # columns into this result.  Trusted dialect constant, not user input.
        if dialect.name == "tidb":
            sql += f" AND BINARY table_schema = BINARY {dialect.current_schema_expr}"
        else:
            sql += f" AND table_schema = {dialect.current_schema_expr}"
    return {_column_key(dialect, str(row[0])) for row in _fetchall(conn, dialect, sql, params)}


def span_sources(
    conn: Any,
    *,
    mapping: SchemaMapping = DEFAULT_MAPPING,
    dialect: Dialect | str = SQLITE,
    namespace: str | None = None,
) -> tuple[str, ...]:
    """Detect supported span sources reachable on this connection.

    Both the member-table shape and the single-mirror-table shape are
    accepted as long as they expose the record id.
    """

    dialect = dialect_for(dialect)
    _assert_mapping_roles_distinct(mapping, dialect)
    sources: list[str] = []
    if table_exists(conn, mapping.span_member_table, dialect=dialect, namespace=namespace):
        columns = table_columns(
            conn, mapping.span_member_table, dialect=dialect, namespace=namespace
        )
        if _column_key(dialect, mapping.span_member_id_column) in columns:
            sources.append(SOURCE_MEMBERS)
            if (
                mapping.span_group_table is not None
                and mapping.span_group_version_column is not None
                and _column_key(dialect, mapping.span_group_id_column) in columns
                and table_exists(
                    conn, mapping.span_group_table, dialect=dialect, namespace=namespace
                )
            ):
                group_columns = table_columns(
                    conn, mapping.span_group_table, dialect=dialect, namespace=namespace
                )
                if {
                    _column_key(dialect, mapping.span_group_id_column),
                    _column_key(dialect, mapping.span_group_version_column),
                } <= group_columns:
                    sources.append(SOURCE_MEMBERS_VERSIONED)
    if table_exists(conn, mapping.mirror_table, dialect=dialect, namespace=namespace):
        columns = table_columns(conn, mapping.mirror_table, dialect=dialect, namespace=namespace)
        if {
            _column_key(dialect, mapping.mirror_id_column),
            _column_key(dialect, mapping.mirror_reason_column),
        } <= columns:
            sources.append(SOURCE_MIRROR_SPAN)
    return tuple(sources)


# ---------------------------------------------------------------------------
# Predicates (id-based form; no namespace required)
# ---------------------------------------------------------------------------


def flag_predicate(
    alias: str = "r",
    *,
    mapping: SchemaMapping = DEFAULT_MAPPING,
    dialect: Dialect | str = SQLITE,
) -> str:
    """Predicate for the primary store's live per-record flag."""

    dialect = dialect_for(dialect)
    _assert_mapping_roles_distinct(mapping, dialect)
    return f"{dialect.qualified_column(alias, mapping.flag_column)} = 0"


def _blur_flag_predicate(
    alias: str,
    *,
    mapping: SchemaMapping,
    dialect: Dialect,
) -> str:
    """Flag clause for blur surfaces: only well-formed flags (0 or 1) match.

    ``include_blur`` must not simply drop the flag clause.  The clause
    matters for the standalone predicate builders
    (:func:`normal_record_predicate` can be used without a prior
    verification pass), where a NULL or corrupt flag would otherwise serve
    clear on the blur surface.  The guard paths refuse malformed flags
    during verification, so there the clause stays as defense in depth.
    """

    return f"{dialect.qualified_column(alias, mapping.flag_column)} IN (0, 1)"


def _clean_ids(record_ids: Iterable[int], *, origin: str = "") -> tuple[int, ...]:
    if isinstance(record_ids, (str, bytes, bytearray, Mapping)):
        raise RedactionDriftError(f"{origin or 'record ids'} must be a collection of record ids")
    try:
        return tuple(
            sorted({coerce_record_id(record_id, origin=origin) for record_id in record_ids})
        )
    except RedactionDriftError:
        raise
    except Exception:
        raise RedactionDriftError(
            f"{origin or 'record ids'} must be a finite collection of record ids"
        ) from None


def _chunks(values: Sequence[int], size: int) -> Iterator[tuple[int, ...]]:
    for index in range(0, len(values), size):
        yield tuple(values[index : index + size])


def not_in_span_predicate(
    alias: str = "r",
    span_member_ids: Iterable[int] | None = None,
    *,
    mapping: SchemaMapping = DEFAULT_MAPPING,
    dialect: Dialect | str = SQLITE,
) -> SqlPredicate:
    """Predicate excluding in-span rows only -- no flag screening at all.

    This is the span-only building block: it carries no flag clause, so rows
    with NULL or corrupt flag values also match it.  Serve paths should use
    :func:`normal_record_predicate` (or a guard predicate), whose
    ``include_blur`` form still screens the flag for well-formedness.

    The chunked ``NOT IN`` clauses are ANDed into ONE statement, so the whole
    cleaned id set counts against the dialect's per-statement parameter
    budget.  Exceeding it refuses up front (instead of surfacing later as an
    opaque driver error) and steers to :func:`guard_for_connection`, whose
    anti-join predicate binds no ids at all.
    """

    dialect = dialect_for(dialect)
    clauses: list[str] = []
    params: list[int] = []
    record_id = dialect.qualified_column(alias, mapping.record_id_column)
    cleaned = _clean_ids(
        span_member_ids if span_member_ids is not None else (),
        origin="span member ids",
    )
    if len(cleaned) > dialect.max_statement_params:
        raise RedactionDriftError(
            f"{len(cleaned)} span-member ids exceed the {dialect.name} per-statement "
            f"parameter budget of {dialect.max_statement_params}; use "
            "guard_for_connection's anti-join predicate for span layers this large."
        )
    for chunk in _chunks(cleaned, dialect.max_in_params):
        placeholders = ", ".join("?" for _ in chunk)
        clauses.append(f"{record_id} NOT IN ({placeholders})")
        params.extend(chunk)
    if not clauses:
        # No span ids: nothing to exclude, so this matches every row.
        return SqlPredicate(_MATCH_ALL_SQL, ())
    return SqlPredicate(" AND ".join(clauses), tuple(params))


def normal_record_predicate(
    alias: str = "r",
    span_member_ids: Iterable[int] | None = None,
    *,
    include_blur: bool = False,
    mapping: SchemaMapping = DEFAULT_MAPPING,
    dialect: Dialect | str = SQLITE,
) -> SqlPredicate:
    """Refuse an unchecked serve predicate.

    A raw id list cannot prove that the primary flag layer, span layer, and
    drift witness were read from one stable snapshot. Use
    :func:`guard_for_connection` or :func:`filter_visible_ids`.
    """

    raise RedactionDriftError(
        "normal_record_predicate cannot prove layer freshness; use "
        "guard_for_connection or filter_visible_ids.",
        code="unchecked_sql_predicate",
    )


# ---------------------------------------------------------------------------
# Span-store reads
# ---------------------------------------------------------------------------


def _read_span_ids(
    conn: Any,
    *,
    sources: tuple[str, ...],
    mapping: SchemaMapping,
    dialect: Dialect,
    namespace: str | None = None,
) -> set[int]:
    prefix = _namespace_prefix(dialect, namespace)
    ids: set[int] = set()
    # Every stored id is part of the exclusion evidence. Missing and malformed
    # values therefore refuse instead of disappearing from the set.
    if SOURCE_MEMBERS in sources:
        rows = _iter_rows(
            conn,
            dialect,
            f"SELECT DISTINCT {dialect.quote_identifier(mapping.span_member_id_column)} "
            f"FROM {prefix}{dialect.quote_identifier(mapping.span_member_table)}",
        )
        ids.update(_coerce_sql_record_id(row[0], origin=mapping.span_member_table) for row in rows)
    if SOURCE_MIRROR_SPAN in sources:
        rows = _iter_rows(
            conn,
            dialect,
            f"SELECT DISTINCT {dialect.quote_identifier(mapping.mirror_id_column)} "
            f"FROM {prefix}{dialect.quote_identifier(mapping.mirror_table)} "
            f"WHERE {dialect.quote_identifier(mapping.mirror_reason_column)} = ?",
            (mapping.reason_span,),
        )
        ids.update(_coerce_sql_record_id(row[0], origin=mapping.mirror_table) for row in rows)
    return ids


def _assert_versioned_span_integrity(
    conn: Any,
    *,
    sources: tuple[str, ...],
    mapping: SchemaMapping,
    dialect: Dialect,
    namespace: str | None = None,
) -> dict[int, int] | None:
    """Validate version metadata and member-to-group references."""

    if (
        SOURCE_MEMBERS_VERSIONED not in sources
        or mapping.span_group_table is None
        or mapping.span_group_version_column is None
    ):
        return None
    prefix = _namespace_prefix(dialect, namespace)
    group_id = dialect.quote_identifier(mapping.span_group_id_column)
    version = dialect.quote_identifier(mapping.span_group_version_column)
    group_table = dialect.quote_identifier(mapping.span_group_table)
    groups: dict[int, int] = {}
    rows = _iter_rows(
        conn,
        dialect,
        f"SELECT {group_id}, {version} FROM {prefix}{group_table}",
    )
    for raw_group_id, raw_version in rows:
        canonical_group_id = _coerce_sql_integer(
            raw_group_id, what="span group id", origin=mapping.span_group_table
        )
        canonical_version = _coerce_sql_integer(
            raw_version, what="span group version", origin=mapping.span_group_table
        )
        if canonical_group_id in groups:
            raise RedactionDriftError(
                f"span group ids in {mapping.span_group_table} are not unique; "
                "rebuild the span derivation layer before serving."
            )
        groups[canonical_group_id] = canonical_version

    member_group = dialect.quote_identifier(mapping.span_group_id_column)
    member_table = dialect.quote_identifier(mapping.span_member_table)
    member_rows = _iter_rows(
        conn,
        dialect,
        f"SELECT DISTINCT {member_group} FROM {prefix}{member_table}",
    )
    member_groups: set[int] = set()
    for (raw_group_id,) in member_rows:
        canonical_group_id = _coerce_sql_integer(
            raw_group_id, what="span member group id", origin=mapping.span_member_table
        )
        if canonical_group_id not in groups:
            raise RedactionDriftError(
                f"a span member in {mapping.span_member_table} has no matching group; "
                "rebuild the span derivation layer before serving."
            )
        member_groups.add(canonical_group_id)
    empty_groups = set(groups).difference(member_groups)
    if empty_groups:
        raise RedactionDriftError(
            f"a span group in {mapping.span_group_table} has no members; rebuild the "
            "span derivation layer before serving."
        )
    sql_orphan = _fetchone(
        conn,
        dialect,
        f"SELECT 1{dialect.dummy_from} WHERE EXISTS ("
        f"SELECT 1 FROM {prefix}{member_table} sg_member WHERE NOT EXISTS ("
        f"SELECT 1 FROM {prefix}{group_table} sg_group "
        f"WHERE sg_group.{group_id} = sg_member.{member_group}))",
    )
    if sql_orphan is not None:
        raise RedactionDriftError(
            f"a span member in {mapping.span_member_table} cannot join to its group; "
            "rebuild the span derivation layer before serving."
        )
    # A version-scoped anti-join binds the requested version as an integer
    # and compares it in SQL. A version stored as text in a column without a
    # type never equals that integer on SQLite, so the anti-join would drop
    # the whole version. ``version + 0`` is the stored value as a plain
    # number with no column affinity, which is how a bound integer compares,
    # so one query finds any group whose version would miss the anti-join.
    # Every version was already proved a canonical integer above.
    mismatch = _fetchone(
        conn,
        dialect,
        f"SELECT 1{dialect.dummy_from} WHERE EXISTS ("
        f"SELECT 1 FROM {prefix}{group_table} WHERE NOT ({version} = {version} + 0))",
    )
    if mismatch is not None:
        raise RedactionDriftError(
            f"span group versions in {mapping.span_group_table} do not match their "
            "integer value when compared in SQL; store versions as integers.",
            code="sql_integer_noncanonical",
        )
    return groups


def _span_group_versions(
    conn: Any,
    *,
    sources: tuple[str, ...],
    mapping: SchemaMapping,
    dialect: Dialect,
    namespace: str | None = None,
) -> frozenset[int] | None:
    """Distinct source versions the retained span-group snapshots record.

    None unless the store carries a versioned span source, so callers can tell
    "no versioned layer here" from "versioned layer with an empty version set".
    Missing and malformed versions refuse because they would drop exclusions
    from a version-scoped anti-join.
    """

    if (
        SOURCE_MEMBERS_VERSIONED not in sources
        or mapping.span_group_table is None
        or mapping.span_group_version_column is None
    ):
        return None
    groups = _assert_versioned_span_integrity(
        conn,
        sources=sources,
        mapping=mapping,
        dialect=dialect,
        namespace=namespace,
    )
    return frozenset(groups.values()) if groups is not None else None


def _version_member_pairs(
    conn: Any,
    *,
    sources: tuple[str, ...],
    mapping: SchemaMapping,
    dialect: Dialect,
    namespace: str | None = None,
) -> frozenset[tuple[int, int]] | None:
    """Return the exclusion pairs used by version-scoped predicates."""

    if (
        SOURCE_MEMBERS_VERSIONED not in sources
        or mapping.span_group_table is None
        or mapping.span_group_version_column is None
    ):
        return None
    _assert_versioned_span_integrity(
        conn,
        sources=sources,
        mapping=mapping,
        dialect=dialect,
        namespace=namespace,
    )
    prefix = _namespace_prefix(dialect, namespace)
    member_table = dialect.quote_identifier(mapping.span_member_table)
    group_table = dialect.quote_identifier(mapping.span_group_table)
    member_id = dialect.quote_identifier(mapping.span_member_id_column)
    group_id = dialect.quote_identifier(mapping.span_group_id_column)
    version = dialect.quote_identifier(mapping.span_group_version_column)
    rows = _iter_rows(
        conn,
        dialect,
        f"SELECT sg_group.{version}, sg_member.{member_id} "
        f"FROM {prefix}{member_table} sg_member "
        f"JOIN {prefix}{group_table} sg_group "
        f"ON sg_group.{group_id} = sg_member.{group_id}",
    )
    return frozenset(
        (
            _coerce_sql_integer(
                raw_version,
                what="span group version",
                origin=mapping.span_group_table,
            ),
            _coerce_sql_record_id(raw_member_id, origin=mapping.span_member_table),
        )
        for raw_version, raw_member_id in rows
    )


def _mirror_flagged_ids(
    conn: Any,
    *,
    mapping: SchemaMapping,
    dialect: Dialect,
    namespace: str | None = None,
) -> frozenset[int] | None:
    """The mirror's claim of flagged ids, or None when the mirror can't say."""

    if not table_exists(conn, mapping.mirror_table, dialect=dialect, namespace=namespace):
        return None
    columns = table_columns(conn, mapping.mirror_table, dialect=dialect, namespace=namespace)
    required = {
        _column_key(dialect, mapping.mirror_id_column),
        _column_key(dialect, mapping.mirror_reason_column),
        _column_key(dialect, mapping.mirror_flag_column),
    }
    if not required <= columns:
        return None
    prefix = _namespace_prefix(dialect, namespace)
    rows = _iter_rows(
        conn,
        dialect,
        f"SELECT {dialect.quote_identifier(mapping.mirror_id_column)}, "
        f"{dialect.quote_identifier(mapping.mirror_reason_column)}, "
        f"{dialect.quote_identifier(mapping.mirror_flag_column)} "
        f"FROM {prefix}{dialect.quote_identifier(mapping.mirror_table)}",
    )
    ids: set[int] = set()
    for raw_id, reason, raw_flag in rows:
        record_id = _coerce_sql_record_id(raw_id, origin=mapping.mirror_table)
        flag = _coerce_sql_flag(raw_flag, origin=mapping.mirror_table)
        if reason != mapping.reason_flagged:
            continue
        if flag != 1:
            raise RedactionDriftError(
                "a flagged mirror row has a source flag other than 1; rebuild the span layer."
            )
        if record_id in ids:
            raise RedactionDriftError(
                "flagged mirror record ids are not canonically unique; rebuild the span layer."
            )
        ids.add(record_id)
    return frozenset(ids)


def load_guard(
    span_conn: Any,
    *,
    mapping: SchemaMapping = DEFAULT_MAPPING,
    dialect: Dialect | str | None = None,
    origin: str = "",
    primary_snapshot: SqlReadSnapshot | None = None,
    snapshot: SqlReadSnapshot | None = None,
) -> Guard:
    """Low-level constructor for one paired materialized read.

    Open the primary snapshot first, then the span snapshot, and pass both
    active tokens. A missing, replaced, reordered, or reused snapshot pair
    refuses.

    Applications should call :func:`materialized_filter_visible_ids`. It
    creates and consumes this guard without exposing it between operations.
    A guard returned directly here intentionally refuses the reusable row,
    status, and filtering APIs.

    Each freshness re-verification re-reads the full member set alongside the
    mirror (same order of work as the mirror read) so that a span
    re-derivation with unchanged flags is still caught as membership drift.
    """

    resolved = dialect_for(dialect) if dialect is not None else dialect_for(span_conn)
    if primary_snapshot is None or snapshot is None:
        raise RedactionDriftError(
            "load_guard requires active primary and span sql_read_snapshot tokens.",
            code="sql_snapshot_missing",
        )
    if primary_snapshot.connection is span_conn:
        raise RedactionDriftError(
            "the materialized path requires distinct primary and span connections; "
            "use guard_for_connection when one connection can reach both layers.",
            code="materialized_connection_overlap",
        )
    primary_snapshot.assert_active(
        primary_snapshot.connection,
        dialect=primary_snapshot.dialect,
    )
    snapshot.assert_active(span_conn, dialect=resolved)
    span_namespace = _span_namespace(resolved, mapping)
    if primary_snapshot._sequence >= snapshot._sequence:
        raise RedactionDriftError(
            "start the primary SQL snapshot before the span-store snapshot.",
            code="sql_snapshot_order",
        )
    if primary_snapshot._materialized_bound or snapshot._materialized_bound:
        raise RedactionDriftError(
            "these SQL snapshots are already bound to a materialized guard; "
            "open a fresh pair for each serve operation.",
            code="sql_snapshot_reused",
        )
    primary_snapshot._materialized_bound = True
    snapshot._materialized_bound = True
    binding = _MaterializedSnapshotBinding(
        primary_snapshot=primary_snapshot,
        span_snapshot=snapshot,
    )

    def _read() -> tuple[bool, tuple[str, ...], frozenset[int] | None, frozenset[int] | None]:
        try:
            binding._assert_active(
                primary_snapshot.connection,
                primary_dialect=primary_snapshot.dialect,
            )
            sources = span_sources(
                span_conn,
                mapping=mapping,
                dialect=resolved,
                namespace=span_namespace,
            )
            relations: list[tuple[str | None, str]] = []
            if SOURCE_MEMBERS in sources:
                relations.append((span_namespace, mapping.span_member_table))
            if SOURCE_MEMBERS_VERSIONED in sources and mapping.span_group_table is not None:
                relations.append((span_namespace, mapping.span_group_table))
            if SOURCE_MIRROR_SPAN in sources:
                relations.append((span_namespace, mapping.mirror_table))
            _assert_mysql_innodb_tables(span_conn, relations, dialect=resolved)
            mirror = _mirror_flagged_ids(
                span_conn,
                mapping=mapping,
                dialect=resolved,
                namespace=span_namespace,
            )
            _span_group_versions(
                span_conn,
                sources=sources,
                mapping=mapping,
                dialect=resolved,
                namespace=span_namespace,
            )
            members = frozenset(
                _read_span_ids(
                    span_conn,
                    sources=sources,
                    mapping=mapping,
                    dialect=resolved,
                    namespace=span_namespace,
                )
            )
            binding._assert_active(
                primary_snapshot.connection,
                primary_dialect=primary_snapshot.dialect,
            )
            if mirror is None:
                raise RedactionDriftError(
                    f"span store {origin or ''} has no complete flagged-record mirror; "
                    "rebuild the span derivation layer before serving."
                )
        except RedactionDriftError:
            raise
        except Exception:  # driver-specific errors: fail closed
            raise RedactionDriftError(
                f"span store {origin or ''} is unreadable; refusing normal output."
            ) from None
        return True, sources, mirror, members

    ready, sources, _, members = _read()
    guard = Guard(
        span_member_ids=members if members is not None else frozenset(),
        span_layer_ready=ready,
        span_sources=sources,
        origin=origin,
        mapping=mapping,
        _refresh=_read,
        _sql_connection_scoped=True,
    )
    object.__setattr__(guard, _MATERIALIZED_BINDING_ATTRIBUTE, binding)
    return guard


# ---------------------------------------------------------------------------
# Primary-store reads and freshness verification
# ---------------------------------------------------------------------------


def _flagged_ids(conn: Any, *, mapping: SchemaMapping, dialect: Dialect) -> set[int]:
    rows = _iter_rows(
        conn,
        dialect,
        f"SELECT {dialect.quote_identifier(mapping.record_id_column)} "
        f"FROM {_primary_relation(dialect, mapping, mapping.record_table)} "
        f"WHERE {dialect.quote_identifier(mapping.flag_column)} = 1",
    )
    return {_coerce_sql_record_id(row[0], origin=mapping.record_table) for row in rows}


def _record_ids(conn: Any, *, mapping: SchemaMapping, dialect: Dialect) -> frozenset[int]:
    rows = _iter_rows(
        conn,
        dialect,
        f"SELECT {dialect.quote_identifier(mapping.record_id_column)} "
        f"FROM {_primary_relation(dialect, mapping, mapping.record_table)}",
    )
    return frozenset(_coerce_sql_record_id(row[0], origin=mapping.record_table) for row in rows)


def _has_flagged(conn: Any, *, mapping: SchemaMapping, dialect: Dialect) -> bool:
    row = _fetchone(
        conn,
        dialect,
        f"SELECT 1{dialect.dummy_from} WHERE EXISTS ("
        f"SELECT 1 FROM {_primary_relation(dialect, mapping, mapping.record_table)} "
        f"WHERE {dialect.quote_identifier(mapping.flag_column)} = 1)",
    )
    return row is not None


def _assert_primary_columns_present(conn: Any, *, mapping: SchemaMapping, dialect: Dialect) -> None:
    """Refuse unless the mapped primary table has its id and flag columns.

    Without this check a missing column surfaces as something else: SQLite
    reads an unknown double-quoted name as a string literal, so every flag
    looks malformed, and other engines raise a driver error that reads as an
    unreachable store.
    """

    columns = table_columns(
        conn,
        mapping.record_table,
        dialect=dialect,
        namespace=_primary_namespace(dialect, mapping),
    )
    if not columns:
        raise RedactionDriftError(
            f"the primary table {mapping.record_table} was not found; create it or "
            "correct the mapping.",
            code="primary_schema_missing",
        )
    missing = [
        name
        for name in (mapping.record_id_column, mapping.flag_column)
        if _column_key(dialect, name) not in columns
    ]
    if missing:
        raise RedactionDriftError(
            f"the primary table {mapping.record_table} has no {' or '.join(missing)} "
            "column; create the mapped fields or correct the mapping.",
            code="primary_schema_missing",
        )


def _assert_primary_ids_well_formed(conn: Any, *, mapping: SchemaMapping, dialect: Dialect) -> None:
    """Refuse before serving unless the primary record ids are well formed.

    See :func:`_scan_primary_rows`, which runs the same checks without
    reading flags.
    """

    _scan_primary_rows(conn, mapping=mapping, dialect=dialect, check_flags=False)


def _scan_primary_rows(
    conn: Any,
    *,
    mapping: SchemaMapping,
    dialect: Dialect,
    check_flags: bool = True,
) -> frozenset[int]:
    """Validate primary ids, and optionally flags, in one pass; return the ids.

    A missing, duplicate, or non-integer id breaks the ability to address a
    flag or a span exclusion to one record, so any of them refuses.  The NULL
    and raw-duplicate checks run in SQL.  After that, every row streams through
    Python in bounded batches, because two distinct raw values (such as ``"1"``
    and ``"01"``) can coerce to the same integer, which SQL cannot see.  With
    ``check_flags`` the same pass also validates each flag, and an id problem
    is reported before a flag problem, as when the checks ran separately.  One
    stream of the primary table per verification is the accepted price; the id
    set it returns is reused by the membership checks instead of reading the
    ids again.
    """

    _assert_mapping_roles_distinct(mapping, dialect)
    _assert_primary_columns_present(conn, mapping=mapping, dialect=dialect)
    table = _primary_relation(dialect, mapping, mapping.record_table)
    id_column = dialect.quote_identifier(mapping.record_id_column)
    flag_column = dialect.quote_identifier(mapping.flag_column)
    null_id = _fetchone(
        conn,
        dialect,
        f"SELECT 1{dialect.dummy_from} WHERE EXISTS "
        f"(SELECT 1 FROM {table} WHERE {id_column} IS NULL)",
    )
    if null_id is not None:
        raise RedactionDriftError(
            f"a row in {mapping.record_table} has no record id; "
            "give every row a record id before serving.",
            code="primary_ids_malformed",
        )
    counts = _fetchone(conn, dialect, f"SELECT COUNT(*), COUNT(DISTINCT {id_column}) FROM {table}")
    if counts is not None and counts[0] != counts[1]:
        raise RedactionDriftError(
            f"record id values in {mapping.record_table} are not unique; "
            "give every row a distinct record id before serving.",
            code="primary_ids_malformed",
        )
    seen: set[int] = set()
    noncanonical = False
    malformed_flag = False
    columns = f"{id_column}, {flag_column}" if check_flags else id_column
    for row in _iter_rows(conn, dialect, f"SELECT {columns} FROM {table}"):
        raw_id = row[0]
        # A plain int (never a bool, whose type differs) is already the
        # canonical id, so only other values go through the full coercion.
        if type(raw_id) is int:
            canonical_id = raw_id
        else:
            try:
                canonical_id = coerce_record_id(raw_id, origin=mapping.record_table)
            except RedactionDriftError:
                raise RedactionDriftError(
                    f"a record id in {mapping.record_table} is not a supported integer; "
                    "correct it before serving.",
                    code="primary_ids_malformed",
                ) from None
            if isinstance(raw_id, str) and raw_id != str(canonical_id):
                noncanonical = True
        if canonical_id in seen:
            raise RedactionDriftError(
                f"record id values in {mapping.record_table} are not unique after "
                "integer conversion; give every row a distinct record id before serving.",
                code="primary_ids_malformed",
            )
        seen.add(canonical_id)
        if check_flags and not malformed_flag:
            raw_flag = row[1]
            if not (type(raw_flag) is int and (raw_flag == 0 or raw_flag == 1)):
                try:
                    _coerce_sql_flag(raw_flag, origin=mapping.record_table)
                except RedactionDriftError:
                    malformed_flag = True
    if noncanonical:
        raise RedactionDriftError(
            f"a record id in {mapping.record_table} is not stored as a canonical integer; "
            "correct it before serving.",
            code="primary_ids_malformed",
        )
    if check_flags:
        if malformed_flag:
            raise RedactionDriftError(
                f"a record in {mapping.record_table} has a flag that is not 0 or 1; "
                "correct it before serving.",
                code="primary_flags_malformed",
            )
        _assert_sql_flags_binary(conn, mapping=mapping, dialect=dialect)
    return frozenset(seen)


def _assert_primary_flags_well_formed(
    conn: Any, *, mapping: SchemaMapping, dialect: Dialect
) -> None:
    """Refuse if any primary flag is missing or outside ``{0, 1}``.

    The check is shared by every SQL serve path and the status report. It
    streams rows in bounded batches so a malformed flag refuses the operation
    without materializing the primary store in memory.
    """

    table = _primary_relation(dialect, mapping, mapping.record_table)
    id_column = dialect.quote_identifier(mapping.record_id_column)
    flag_column = dialect.quote_identifier(mapping.flag_column)
    for _raw_id, raw_flag in _iter_rows(
        conn, dialect, f"SELECT {id_column}, {flag_column} FROM {table}"
    ):
        try:
            _coerce_sql_flag(raw_flag, origin=mapping.record_table)
        except RedactionDriftError:
            raise RedactionDriftError(
                f"a record in {mapping.record_table} has a flag that is not 0 or 1; "
                "correct it before serving.",
                code="primary_flags_malformed",
            ) from None
    _assert_sql_flags_binary(conn, mapping=mapping, dialect=dialect)


def _assert_sql_flags_binary(conn: Any, *, mapping: SchemaMapping, dialect: Dialect) -> None:
    """Refuse unless every primary flag also equals 0 or 1 when SQL compares it.

    The predicates and the live flag read compare flags in SQL. A text '1' in
    a SQLite column without a type passes the Python check but equals neither
    0 nor 1 in SQL, so the SQL and Python views of the flag layer would
    disagree. Refuse that storage outright.
    """

    table = _primary_relation(dialect, mapping, mapping.record_table)
    flag_column = dialect.quote_identifier(mapping.flag_column)
    mismatch = _fetchone(
        conn,
        dialect,
        f"SELECT 1{dialect.dummy_from} WHERE EXISTS "
        f"(SELECT 1 FROM {table} WHERE NOT ({flag_column} IN (0, 1)))",
    )
    if mismatch is not None:
        raise RedactionDriftError(
            f"a flag in {mapping.record_table} does not equal 0 or 1 when compared in SQL; "
            "store flags as integers.",
            code="primary_flags_malformed",
        )


def _drift_witness(
    conn: Any,
    *,
    mapping: SchemaMapping,
    dialect: Dialect,
    layer: str = META_LAYER_SPAN,
) -> tuple[int, str] | None:
    """Read the mandatory primary-store drift witness."""

    if mapping.meta_table is None:
        raise RedactionDriftError(
            "the SQL mapping has no drift witness table; refusing normal output.",
            code="witness_unavailable",
        )
    primary_namespace = _primary_namespace(dialect, mapping)
    if not table_exists(
        conn,
        mapping.meta_table,
        dialect=dialect,
        namespace=primary_namespace,
    ):
        raise RedactionDriftError(
            "the primary store has no drift witness table; rebuild the span layer.",
            code="witness_unavailable",
        )
    columns = table_columns(
        conn,
        mapping.meta_table,
        dialect=dialect,
        namespace=primary_namespace,
    )
    required = {
        _column_key(dialect, META_LAYER_COLUMN),
        _column_key(dialect, META_COUNT_COLUMN),
        _column_key(dialect, META_DIGEST_COLUMN),
    }
    if not required <= columns:
        raise RedactionDriftError(
            "the primary store drift witness table is incomplete; rebuild the span layer.",
            code="witness_unavailable",
        )
    rows = _fetchall(
        conn,
        dialect,
        f"SELECT {dialect.quote_identifier(META_COUNT_COLUMN)}, "
        f"{dialect.quote_identifier(META_DIGEST_COLUMN)} "
        f"FROM {_primary_relation(dialect, mapping, mapping.meta_table)} "
        f"WHERE {dialect.quote_identifier(META_LAYER_COLUMN)} = ?",
        (layer,),
    )
    if not rows:
        raise RedactionDriftError(
            f"the primary store has no {layer} drift witness; rebuild the span layer.",
            code="witness_unavailable",
        )
    if len(rows) != 1:
        raise RedactionDriftError(
            f"the primary store has duplicate {layer} drift witnesses; rebuild the layer.",
            code="invalid_receipt",
        )
    row = rows[0]
    count = _coerce_sql_integer(
        row[0],
        what="span member count",
        origin=mapping.meta_table,
    )
    if count < 0:
        raise RedactionDriftError(f"span member count is negative at {mapping.meta_table}: {count}")
    digest = row[1]
    if not isinstance(digest, str) or not digest:
        raise RedactionDriftError(f"span member digest is malformed at {mapping.meta_table}")
    if count == 0:
        empty_digest = (
            span_version_member_digest(())
            if layer == META_LAYER_VERSIONED
            else span_member_digest(())
        )
        if digest != empty_digest:
            raise RedactionDriftError(
                f"the empty {layer} drift witness has the wrong digest; rebuild the layer.",
                code="invalid_receipt",
            )
    return count, digest


def _assert_drift_witness_satisfied(
    conn: Any,
    *,
    mapping: SchemaMapping,
    dialect: Dialect,
    namespace: str | None,
    sources: tuple[str, ...],
    origin: str = "",
    record_ids: frozenset[int] | None = None,
) -> None:
    """Namespace-path witness verification against the recorded member digest.

    ``record_ids`` is the primary id set a caller already read in the same
    snapshot; without it the ids are read again.
    """

    witness = _drift_witness(conn, mapping=mapping, dialect=dialect)
    if not sources:
        verify_drift_witness(witness, span_layer_ready=False, origin=origin)
        return
    members = _read_span_ids(
        conn, sources=sources, mapping=mapping, dialect=dialect, namespace=namespace
    )
    if record_ids is None:
        record_ids = _record_ids(conn, mapping=mapping, dialect=dialect)
    if not members <= record_ids:
        raise RedactionDriftError(
            "the span layer contains members absent from the primary store; rebuild it.",
            code="orphan_span_members",
        )
    _assert_span_ids_join_primary(
        conn, mapping=mapping, dialect=dialect, namespace=namespace, sources=sources
    )
    verify_drift_witness(witness, span_layer_ready=True, span_member_ids=members, origin=origin)


def _refuse_unavailable_span_layer(
    conn: Any,
    *,
    mapping: SchemaMapping,
    dialect: Dialect,
    origin: str,
) -> NoReturn:
    """Refuse a guarded read that has no span layer to anti-join.

    An absent layer cannot prove that no group-derived exclusions are
    missing, even when nothing is flagged, so every path here raises. The
    flag and witness checks only choose the most specific refusal.
    """

    if _has_flagged(conn, mapping=mapping, dialect=dialect):
        raise RedactionDriftError(
            "redaction drift risk: span isolation is unavailable while the "
            "primary store has flagged records; rebuild the span derivation "
            "layer before serving."
        )
    # A recorded derivation contradicts "the span layer does not exist yet",
    # and a missing one cannot tell a fresh store from lost metadata.
    _assert_drift_witness_satisfied(
        conn,
        mapping=mapping,
        dialect=dialect,
        namespace=None,
        sources=(),
        origin=origin,
    )
    raise RedactionDriftError(
        "the span layer is unavailable; rebuild the span derivation layer before serving.",
        code="span_layer_unavailable",
    )


def _assert_span_ids_join_primary(
    conn: Any,
    *,
    mapping: SchemaMapping,
    dialect: Dialect,
    namespace: str | None,
    sources: tuple[str, ...],
) -> None:
    """Refuse unless every span id matches its primary row in SQL itself.

    Verification compares ids after converting them to integers in Python,
    but the anti-join compares the stored values in SQL. The two can
    disagree: SQLite does not convert between text and integer values in
    columns declared without a type, so a text ``'5'`` never equals ``5``
    there. The Python check has already proved every member is a live
    record, so a member with no SQL match means the anti-join would miss it
    and serve an in-span row.
    """

    prefix = _namespace_prefix(dialect, namespace)
    records = _primary_relation(dialect, mapping, mapping.record_table)
    record_id = dialect.quote_identifier(mapping.record_id_column)
    checks: list[tuple[str, tuple[Any, ...]]] = []
    if SOURCE_MEMBERS in sources:
        member_table = dialect.quote_identifier(mapping.span_member_table)
        member_id = dialect.quote_identifier(mapping.span_member_id_column)
        checks.append(
            (
                f"SELECT 1{dialect.dummy_from} WHERE EXISTS ("
                f"SELECT 1 FROM {prefix}{member_table} sg_member WHERE NOT EXISTS ("
                f"SELECT 1 FROM {records} r WHERE r.{record_id} = sg_member.{member_id}))",
                (),
            )
        )
    if SOURCE_MIRROR_SPAN in sources:
        mirror_table = dialect.quote_identifier(mapping.mirror_table)
        mirror_id = dialect.quote_identifier(mapping.mirror_id_column)
        reason = dialect.quote_identifier(mapping.mirror_reason_column)
        checks.append(
            (
                f"SELECT 1{dialect.dummy_from} WHERE EXISTS ("
                f"SELECT 1 FROM {prefix}{mirror_table} sg_mirror "
                f"WHERE sg_mirror.{reason} = ? AND NOT EXISTS ("
                f"SELECT 1 FROM {records} r WHERE r.{record_id} = sg_mirror.{mirror_id}))",
                (mapping.reason_span,),
            )
        )
    for sql, params in checks:
        if _fetchone(conn, dialect, sql, params) is not None:
            raise RedactionDriftError(
                "a span member does not match its primary record when compared in SQL, "
                "so the anti-join cannot exclude it; store record ids with one "
                "consistent integer type in both stores.",
                code="sql_integer_noncanonical",
            )


def _assert_versioned_witness_satisfied(
    conn: Any,
    *,
    mapping: SchemaMapping,
    dialect: Dialect,
    namespace: str | None,
    sources: tuple[str, ...],
    origin: str = "",
) -> bool:
    """Verify the version-to-member mapping used by scoped predicates."""

    pairs = _version_member_pairs(
        conn,
        sources=sources,
        mapping=mapping,
        dialect=dialect,
        namespace=namespace,
    )
    if pairs is None:
        return False
    raw_receipt = _drift_witness(
        conn,
        mapping=mapping,
        dialect=dialect,
        layer=META_LAYER_VERSIONED,
    )
    expected = LayerReceipt(member_count=raw_receipt[0], member_digest=raw_receipt[1])
    actual = LayerReceipt(
        member_count=len(pairs),
        member_digest=span_version_member_digest(pairs),
    )
    if actual != expected:
        raise RedactionDriftError(
            f"redaction drift at {origin or 'span store'}: version-scoped span membership "
            "does not match the primary-store receipt; rebuild the span layer.",
            code="witness_mismatch",
        )
    return True


def _primary_store_identity(conn: Any, dialect: Dialect) -> tuple[str, Any]:
    if dialect.name == "sqlite":
        rows = _fetchall(conn, dialect, "PRAGMA database_list")
        main_path = next((str(row[2]) for row in rows if row[1] == "main" and row[2]), "")
        if main_path:
            return "sqlite", normcase(realpath(main_path))
    info = getattr(conn, "info", None)
    for owner, attribute in (
        (info, "dsn"),
        (conn, "dsn"),
        (conn, "connection_string"),
    ):
        value = getattr(owner, attribute, None) if owner is not None else None
        if isinstance(value, str) and value:
            return dialect.name, value
    # Holding the object means a recycled id() can never alias a different
    # connection, and the bound guard already keeps the connection alive
    # through its freshness closure, so this adds no new lifetime.
    return "connection", conn


def _assert_bound_guard_current(
    conn: Any,
    guard: Guard,
    *,
    mapping: SchemaMapping,
    dialect: Dialect,
) -> tuple[frozenset[int], frozenset[int]]:
    """Verify a bound guard through a fresh transaction owned here."""

    try:
        active = _transaction_active(conn)
    except Exception:
        raise RedactionDriftError(
            "the primary connection bound to this guard is unreadable; refusing normal output."
        ) from None
    if active is True:
        raise RedactionDriftError(
            "the primary connection bound to this guard has an active caller transaction; "
            "finish it before filtering rows.",
            code="guard_primary_transaction_active",
        )
    if active is None:
        raise RedactionDriftError(
            "the primary connection bound to this guard cannot prove that it is outside "
            "a caller transaction; use a snapshot-scoped SQL serve path instead.",
            code="guard_primary_transaction_unknown",
        )
    with sql_read_snapshot(conn, dialect=dialect) as snapshot:
        return assert_guard_current(
            conn,
            guard,
            mapping=mapping,
            dialect=dialect,
            snapshot=snapshot,
        )


def _assert_guard_current_impl(
    conn: Any,
    guard: Guard,
    *,
    mapping: SchemaMapping,
    dialect: Dialect,
) -> tuple[frozenset[int], frozenset[int]]:
    with _fail_closed(guard.origin or "primary store"):
        if mapping != guard.mapping:
            raise RedactionDriftError(
                "the primary mapping differs from the mapping used to load this guard; "
                "reload the guard with the intended mapping.",
                code="guard_mapping_mismatch",
            )
        identity = _primary_store_identity(conn, dialect)
        if guard._primary_identity is not None and guard._primary_identity != identity:
            raise RedactionDriftError(
                "this guard is already bound to a different primary store; reload it.",
                code="guard_primary_mismatch",
            )
        primary_namespace = _primary_namespace(dialect, mapping)
        primary_relations = [(primary_namespace, mapping.record_table)]
        if mapping.meta_table is not None:
            primary_relations.append((primary_namespace, mapping.meta_table))
        _assert_mysql_innodb_tables(conn, primary_relations, dialect=dialect)
        record_ids = _scan_primary_rows(conn, mapping=mapping, dialect=dialect)
        if not guard.span_member_ids <= record_ids:
            raise RedactionDriftError(
                "the span layer contains members absent from the primary store; rebuild it.",
                code="orphan_span_members",
            )
        live = frozenset(_flagged_ids(conn, mapping=mapping, dialect=dialect))
        ready, current_members = _verify_guard_layers_current(live, guard)
        witness = _drift_witness(conn, mapping=mapping, dialect=dialect)
        verify_drift_witness(
            witness,
            span_layer_ready=ready,
            span_member_ids=current_members,
            origin=guard.origin,
        )
        if not guard._sql_connection_scoped:
            object.__setattr__(
                guard,
                "_assert_current",
                lambda: _assert_bound_guard_current(
                    conn,
                    guard,
                    mapping=mapping,
                    dialect=dialect,
                ),
            )
            object.__setattr__(guard, "_primary_identity", identity)
        return record_ids, live


def assert_guard_current(
    conn: Any,
    guard: Guard,
    *,
    mapping: SchemaMapping = DEFAULT_MAPPING,
    dialect: Dialect | str | None = None,
    snapshot: SqlReadSnapshot | None = None,
    snapshot_begin_sql: str | None = None,
    snapshot_assume_no_transaction: bool = False,
    snapshot_assume_transaction_active: bool = False,
) -> tuple[frozenset[int], frozenset[int]]:
    """Fail closed if a reusable loaded guard cannot represent live flags.

    A flag edit changes the primary store immediately, while the required
    span-derivation rebuild updates the mirrored flag layer and contiguous
    spans.  Until that rebuild happens, serving normal rows is unsafe: a
    newly recognized span can contain neutral records that no stale member
    table knows to hide.

    When the primary store carries a drift witness, the guard's span
    membership is also verified against it (by digest), so a span store that
    went missing or was emptied refuses even with zero flagged records.

    A successful call binds the guard's Python row helpers to ``conn``. Those
    helpers own a fresh read snapshot for each verification and refuse while
    the bound connection is inside a caller-managed transaction. Keep the
    connection open and idle between helper calls. SQL queries that already
    run inside a transaction should use :func:`filter_visible_ids` or
    :func:`guard_for_connection` with an explicit snapshot instead.

    Connection-based materialized guards are operation-scoped and refuse
    here. Serve those through :func:`materialized_filter_visible_ids`, which
    owns the required primary-first snapshot pair.
    """

    if guard._sql_connection_scoped:
        raise RedactionDriftError(
            "connection-based materialized guards must be served through "
            "materialized_filter_visible_ids.",
            code="materialized_guard_operation_required",
        )
    resolved = dialect_for(dialect) if dialect is not None else dialect_for(conn)
    if snapshot is None:
        with sql_read_snapshot(
            conn,
            dialect=resolved,
            begin_sql=snapshot_begin_sql,
            assume_no_transaction=snapshot_assume_no_transaction,
            assume_transaction_active=snapshot_assume_transaction_active,
        ) as owned_snapshot:
            return assert_guard_current(
                conn,
                guard,
                mapping=mapping,
                dialect=resolved,
                snapshot=owned_snapshot,
            )
    snapshot.assert_active(conn, dialect=resolved)
    result = _assert_guard_current_impl(
        conn,
        guard,
        mapping=mapping,
        dialect=resolved,
    )
    snapshot.assert_active(conn, dialect=resolved)
    return result


# ---------------------------------------------------------------------------
# Single-connection (namespace) chokepoint
# ---------------------------------------------------------------------------


# Fixed inner aliases AttachedGuard.predicate() uses for its anti-join
# subqueries. A caller-supplied outer alias equal to one of these (compared
# case-insensitively, since SQLite/MySQL/SQL Server resolve unquoted
# identifiers that way) would make the correlated column reference resolve
# against the wrong table and the subquery would match every row instead of
# none, so predicate() refuses before building the fragment.
_RESERVED_SPAN_ALIASES = frozenset({"sg_member", "sg_mirror", "sg_group"})


@dataclass(frozen=True)
class AttachedGuard:
    """Predicate builder for a connection that can reach both layers.

    ``namespace`` is the schema/database qualifier under which the span
    tables are addressable (or None when the span layer is absent).
    """

    namespace: str | None
    span_sources: tuple[str, ...]
    span_layer_ready: bool
    mapping: SchemaMapping = DEFAULT_MAPPING
    dialect: Dialect = SQLITE
    # Distinct source versions the retained span-group snapshots record, or
    # None when the store has no versioned span source.  A version_id request
    # is checked against this so a snapshot the layer never derived refuses
    # instead of anti-joining nothing and serving every span member clear.
    span_versions: frozenset[int] | None = None
    version_receipt_verified: bool = False
    _snapshot_check: Callable[[], None] | None = field(default=None, compare=False, repr=False)
    _connection: Any = field(default=None, compare=False, repr=False)
    # Proves only that the verified snapshot is still open. predicate() uses
    # it because a bound predicate can run only through fetchall(), which
    # repeats the full verification before and after the query.
    _active_check: Callable[[], None] | None = field(default=None, compare=False, repr=False)

    def predicate(
        self,
        alias: str = "r",
        *,
        include_blur: bool = False,
        version_id: int | None = None,
    ) -> SqlPredicate:
        """WHERE fragment anti-joining the span tables when present.

        Default is strict ``flag = 0 AND not-in-span``.  With
        ``include_blur=True`` the flag clause relaxes to ``flag IN (0, 1)``,
        so the predicate keeps standalone-flagged (BLUR) rows while still
        excluding every in-span row via the span tables -- and a NULL or
        corrupt flag stays excluded instead of serving clear.

        A ``version_id`` scopes the span anti-join to one retained snapshot.
        It must name a version the span layer actually derived; a phantom id
        would make the anti-join match nothing and serve every span member
        clear, so an unrecognized (or unversioned) request refuses.

        ``alias`` is required and must not collide with the fixed inner
        aliases the anti-join subqueries use (``sg_member``, ``sg_mirror``,
        ``sg_group``). An empty alias leaves the record id column unqualified
        inside the subqueries, where it resolves against the inner span table
        first, and a colliding alias shadows the outer table the same way;
        either would make the subquery match every row.
        """

        if not isinstance(include_blur, bool):
            raise RedactionDriftError("include_blur must be a boolean")
        if self._snapshot_check is None:
            raise RedactionDriftError(
                "an attached SQL guard requires an active verified read snapshot.",
                code="sql_snapshot_missing",
            )
        if self._active_check is not None:
            self._active_check()
        else:
            self._snapshot_check()
        if type(alias) is not str:
            raise RedactionDriftError("the outer table alias must be a plain string")
        if not alias:
            raise RedactionDriftError(
                "an attached guard predicate needs a table alias; without one the "
                "record id column inside the anti-join subqueries is unqualified "
                "and resolves against the wrong table.",
                code="alias_required",
            )
        validate_name(alias, kind="outer table alias")
        if alias.lower() in _RESERVED_SPAN_ALIASES:
            raise RedactionDriftError(
                f"alias {alias!r} collides with a reserved span anti-join alias; "
                "pick a different outer alias.",
                code="reserved_alias",
            )
        mapping = self.mapping
        if version_id is not None:
            version_id = _coerce_int(version_id, what="version id", origin="")
            versioned = (
                self.span_layer_ready
                and SOURCE_MEMBERS_VERSIONED in self.span_sources
                and mapping.span_group_table is not None
                and mapping.span_group_version_column is not None
            )
            if not versioned:
                raise RedactionDriftError(
                    f"version_id {version_id} was requested but this span store has no "
                    "versioned span layer; serving with it would drop every span "
                    "exclusion; rebuild the span derivation layer before serving."
                )
            if self.span_versions is None or version_id not in self.span_versions:
                raise RedactionDriftError(
                    f"the span store records no derivation for version {version_id}; "
                    "serving with it would drop every span exclusion; rebuild the span "
                    "derivation layer before serving."
                )
            if not self.version_receipt_verified:
                raise RedactionDriftError(
                    "the version-scoped span membership has no verified receipt; "
                    "rebuild the span derivation layer before serving.",
                    code="witness_unavailable",
                )
        sql, params = self._clauses(alias, include_blur=include_blur, version_id=version_id)
        # The inner guarded relation gets its own clauses built for its own
        # alias. Rewriting the outer text would also rewrite a namespace
        # prefix that happens to share the alias spelling.
        guarded_sql, guarded_params = self._clauses(
            "jaenys_primary", include_blur=include_blur, version_id=version_id
        )
        return SqlPredicate(
            sql,
            params,
            _access_check=self._snapshot_check,
            _bound_connection=self._connection,
            _bound_dialect=self.dialect,
            _primary_relation_sql=_primary_relation(
                self.dialect,
                self.mapping,
                self.mapping.record_table,
            ),
            _primary_table_name=self.mapping.record_table,
            _guarded_primary_sql=guarded_sql,
            _guarded_primary_params=guarded_params,
            # The guard's own clauses name only span tables and the outer
            # alias, so the direct-table check skips them.
            _scan_sql=_MATCH_ALL_SQL,
            _active_check=self._active_check,
        )

    def _clauses(
        self,
        alias: str,
        *,
        include_blur: bool,
        version_id: int | None,
    ) -> tuple[str, tuple[Any, ...]]:
        """Build the flag and anti-join clauses against one table alias."""

        mapping = self.mapping
        dialect = self.dialect
        clauses: list[str] = []
        params: list[Any] = []
        if include_blur:
            clauses.append(_blur_flag_predicate(alias, mapping=mapping, dialect=dialect))
        else:
            clauses.append(flag_predicate(alias, mapping=mapping, dialect=dialect))
        record_id = dialect.qualified_column(alias, mapping.record_id_column)
        prefix = _namespace_prefix(dialect, self.namespace)

        if self.span_layer_ready and SOURCE_MEMBERS in self.span_sources:
            member_table = f"{prefix}{dialect.quote_identifier(mapping.span_member_table)}"
            member_id = dialect.quote_identifier(mapping.span_member_id_column)
            span_scope = f"WHERE sg_member.{member_id} = {record_id}"
            if (
                version_id is not None
                and SOURCE_MEMBERS_VERSIONED in self.span_sources
                and mapping.span_group_table is not None
                and mapping.span_group_version_column is not None
            ):
                group_table = f"{prefix}{dialect.quote_identifier(mapping.span_group_table)}"
                group_id = dialect.quote_identifier(mapping.span_group_id_column)
                version_column = dialect.quote_identifier(mapping.span_group_version_column)
                span_scope = (
                    f"JOIN {group_table} sg_group "
                    f"ON sg_group.{group_id} = sg_member.{group_id} "
                    f"WHERE sg_member.{member_id} = {record_id} "
                    f"AND sg_group.{version_column} = ?"
                )
                params.append(version_id)
            clauses.append(f"NOT EXISTS (SELECT 1 FROM {member_table} sg_member {span_scope})")
        # The mirror's span rows are a union across snapshots.  When a
        # version_id scopes the request, the members+group join above is
        # authoritative, and applying the mirror rows as a second anti-join
        # would over-hide rows that entered a span only in a later version --
        # so the mirror anti-join is skipped for versioned requests.  For an
        # unversioned request the mirror-span set must still be excluded even
        # when a members table is present: the materialized guard unions both
        # sources (see _read_span_ids), so a store whose mirror-span rows are a
        # superset of its members table -- an inconsistent or externally built
        # span store -- would otherwise leak here on the anti-join path while
        # the materialized path hides them.  Both serve paths must exclude the
        # same set.
        if (
            self.span_layer_ready
            and SOURCE_MIRROR_SPAN in self.span_sources
            and (SOURCE_MEMBERS not in self.span_sources or version_id is None)
        ):
            mirror_table = f"{prefix}{dialect.quote_identifier(mapping.mirror_table)}"
            mirror_id = dialect.quote_identifier(mapping.mirror_id_column)
            reason = dialect.quote_identifier(mapping.mirror_reason_column)
            clauses.append(
                f"NOT EXISTS (SELECT 1 FROM {mirror_table} sg_mirror "
                f"WHERE sg_mirror.{mirror_id} = {record_id} "
                f"AND sg_mirror.{reason} = ?)"
            )
            params.append(mapping.reason_span)
        return " AND ".join(clauses), tuple(params)


def _assert_attached_flag_layer_current(
    conn: Any,
    *,
    mapping: SchemaMapping,
    dialect: Dialect,
    namespace: str | None,
    sources: tuple[str, ...],
) -> None:
    """Namespace equivalent of :func:`assert_guard_current`.

    Uses anti-joins instead of materializing every id, which keeps broad
    display/search/export routes safe and scalable on a full dataset.
    """

    if not table_exists(conn, mapping.mirror_table, dialect=dialect, namespace=namespace):
        raise RedactionDriftError(
            "redaction drift risk: the flagged-record mirror is unavailable; "
            "rebuild the span derivation layer before serving."
        )
    mirror_columns = table_columns(conn, mapping.mirror_table, dialect=dialect, namespace=namespace)
    required = {
        _column_key(dialect, mapping.mirror_id_column),
        _column_key(dialect, mapping.mirror_reason_column),
        _column_key(dialect, mapping.mirror_flag_column),
    }
    if not required <= mirror_columns:
        raise RedactionDriftError(
            "redaction drift risk: the flagged-record mirror is incomplete; "
            "rebuild the span derivation layer before serving."
        )
    # Validate every flagged-reason row before the scalable anti-join check.
    # Filtering only source_flag = 1 would silently discard corrupt rows.
    _mirror_flagged_ids(conn, mapping=mapping, dialect=dialect, namespace=namespace)
    if not sources:
        raise RedactionDriftError(
            "redaction drift risk: the span-layer tables are unavailable; rebuild "
            "the span derivation layer before serving."
        )
    prefix = _namespace_prefix(dialect, namespace)
    if SOURCE_MEMBERS in sources:
        member_id = dialect.quote_identifier(mapping.span_member_id_column)
        member_table = dialect.quote_identifier(mapping.span_member_table)
        missing_member_id = _fetchone(
            conn,
            dialect,
            f"SELECT 1{dialect.dummy_from} WHERE EXISTS (SELECT 1 FROM "
            f"{prefix}{member_table} WHERE {member_id} IS NULL)",
        )
        if missing_member_id is not None:
            raise RedactionDriftError(
                f"a span member in {mapping.span_member_table} has no record id; "
                "rebuild the span derivation layer before serving."
            )
    if SOURCE_MIRROR_SPAN in sources:
        mirror_table = dialect.quote_identifier(mapping.mirror_table)
        mirror_id = dialect.quote_identifier(mapping.mirror_id_column)
        reason_column = dialect.quote_identifier(mapping.mirror_reason_column)
        missing_mirror_id = _fetchone(
            conn,
            dialect,
            f"SELECT 1{dialect.dummy_from} WHERE EXISTS (SELECT 1 FROM "
            f"{prefix}{mirror_table} WHERE {reason_column} = ? AND {mirror_id} IS NULL)",
            (mapping.reason_span,),
        )
        if missing_mirror_id is not None:
            raise RedactionDriftError(
                f"a span row in {mapping.mirror_table} has no record id; "
                "rebuild the span derivation layer before serving."
            )
    records = _primary_relation(dialect, mapping, mapping.record_table)
    record_id = dialect.quote_identifier(mapping.record_id_column)
    flag = dialect.quote_identifier(mapping.flag_column)
    mirror = f"{prefix}{dialect.quote_identifier(mapping.mirror_table)}"
    mirror_id = dialect.quote_identifier(mapping.mirror_id_column)
    reason = dialect.quote_identifier(mapping.mirror_reason_column)
    mirror_flag = dialect.quote_identifier(mapping.mirror_flag_column)
    mismatch = _fetchone(
        conn,
        dialect,
        f"SELECT 1{dialect.dummy_from} "
        "WHERE EXISTS ("
        f"  SELECT 1 FROM {records} r WHERE r.{flag} = 1 "
        f"  AND NOT EXISTS (SELECT 1 FROM {mirror} sg_mirror "
        f"                  WHERE sg_mirror.{mirror_id} = r.{record_id} "
        f"                    AND sg_mirror.{reason} = ? AND sg_mirror.{mirror_flag} = 1)"
        ") OR EXISTS ("
        f"  SELECT 1 FROM {mirror} sg_mirror "
        f"  WHERE sg_mirror.{reason} = ? AND (sg_mirror.{mirror_flag} <> 1 OR NOT EXISTS ("
        f"    SELECT 1 FROM {records} r WHERE r.{record_id} = sg_mirror.{mirror_id} "
        f"    AND r.{flag} = 1"
        "  ))"
        ")",
        (mapping.reason_flagged, mapping.reason_flagged),
    )
    if mismatch is not None:
        raise RedactionDriftError(
            "redaction drift: span isolation is stale relative to the live flag "
            "layer; rebuild the span derivation layer before serving."
        )


def guard_for_connection(
    conn: Any,
    *,
    mapping: SchemaMapping = DEFAULT_MAPPING,
    dialect: Dialect | str | None = None,
    namespace: str | None = None,
    span_layer_ready: bool = True,
    snapshot: SqlReadSnapshot | None = None,
) -> AttachedGuard:
    """Build the anti-join guard for a connection reaching both layers.

    ``namespace`` defaults to ``mapping.span_namespace``.  Freshness of the
    mirrored flag layer is verified here, before any predicate is handed
    out; drift raises :class:`RedactionDriftError` instead of serving.  If the
    primary store carries a drift witness, the span layer's member digest
    is verified against it too, so a swapped, emptied, or missing span layer
    refuses even with zero flagged records.

    Passing ``span_layer_ready=False`` refuses with the most specific reason
    available. An absent layer cannot prove that no group-derived exclusions
    are missing, even when the primary store currently has no flags.

    The call must run inside :func:`sql_read_snapshot` and receive its active
    token. The same context must remain open through predicate execution.
    """

    with _fail_closed("this connection"):
        resolved = dialect_for(dialect) if dialect is not None else dialect_for(conn)
        if snapshot is None:
            raise RedactionDriftError(
                "guard_for_connection requires an active sql_read_snapshot context.",
                code="sql_snapshot_missing",
            )
        snapshot.assert_active(conn, dialect=resolved)
        primary_namespace = _primary_namespace(resolved, mapping)
        resolved_namespace = _span_namespace(resolved, mapping, namespace)
        if _namespaces_match(resolved, primary_namespace, resolved_namespace):
            _assert_single_namespace_roles_distinct(mapping, resolved)
        primary_relations = [(primary_namespace, mapping.record_table)]
        if mapping.meta_table is not None:
            primary_relations.append((primary_namespace, mapping.meta_table))
        _assert_mysql_innodb_tables(conn, primary_relations, dialect=resolved)
        record_ids = _scan_primary_rows(conn, mapping=mapping, dialect=resolved)
        if not span_layer_ready:
            _refuse_unavailable_span_layer(
                conn, mapping=mapping, dialect=resolved, origin="this connection"
            )
        sources = span_sources(
            conn, mapping=mapping, dialect=resolved, namespace=resolved_namespace
        )
        span_relations: list[tuple[str | None, str]] = []
        if SOURCE_MEMBERS in sources:
            span_relations.append((resolved_namespace, mapping.span_member_table))
        if SOURCE_MEMBERS_VERSIONED in sources and mapping.span_group_table is not None:
            span_relations.append((resolved_namespace, mapping.span_group_table))
        if SOURCE_MIRROR_SPAN in sources:
            span_relations.append((resolved_namespace, mapping.mirror_table))
        _assert_mysql_innodb_tables(conn, span_relations, dialect=resolved)
        _assert_attached_flag_layer_current(
            conn, mapping=mapping, dialect=resolved, namespace=resolved_namespace, sources=sources
        )
        _assert_drift_witness_satisfied(
            conn,
            mapping=mapping,
            dialect=resolved,
            namespace=resolved_namespace,
            sources=sources,
            origin="this connection",
            record_ids=record_ids,
        )
        span_versions = _span_group_versions(
            conn,
            sources=sources,
            mapping=mapping,
            dialect=resolved,
            namespace=resolved_namespace,
        )
        version_receipt_verified = _assert_versioned_witness_satisfied(
            conn,
            mapping=mapping,
            dialect=resolved,
            namespace=resolved_namespace,
            sources=sources,
            origin="this connection",
        )

        def assert_snapshot_still_active() -> None:
            with _fail_closed("this connection"):
                snapshot.assert_active(conn, dialect=resolved)

        def assert_attached_layer_current() -> None:
            with _fail_closed("this connection"):
                snapshot.assert_active(conn, dialect=resolved)
                current_records = _scan_primary_rows(conn, mapping=mapping, dialect=resolved)
                current_sources = span_sources(
                    conn,
                    mapping=mapping,
                    dialect=resolved,
                    namespace=resolved_namespace,
                )
                if current_sources != sources:
                    raise RedactionDriftError(
                        "the span layer shape changed after verification; "
                        "start a new guarded read.",
                        code="sql_snapshot_changed",
                    )
                _assert_attached_flag_layer_current(
                    conn,
                    mapping=mapping,
                    dialect=resolved,
                    namespace=resolved_namespace,
                    sources=current_sources,
                )
                _assert_drift_witness_satisfied(
                    conn,
                    mapping=mapping,
                    dialect=resolved,
                    namespace=resolved_namespace,
                    sources=current_sources,
                    origin="this connection",
                    record_ids=current_records,
                )
                current_versions = _span_group_versions(
                    conn,
                    sources=current_sources,
                    mapping=mapping,
                    dialect=resolved,
                    namespace=resolved_namespace,
                )
                if current_versions != span_versions:
                    raise RedactionDriftError(
                        "the span layer versions changed after verification; "
                        "start a new guarded read.",
                        code="sql_snapshot_changed",
                    )
                current_version_receipt = _assert_versioned_witness_satisfied(
                    conn,
                    mapping=mapping,
                    dialect=resolved,
                    namespace=resolved_namespace,
                    sources=current_sources,
                    origin="this connection",
                )
                if current_version_receipt != version_receipt_verified:
                    raise RedactionDriftError(
                        "the span layer receipt changed after verification; "
                        "start a new guarded read.",
                        code="sql_snapshot_changed",
                    )

        return AttachedGuard(
            namespace=resolved_namespace,
            span_sources=sources,
            span_layer_ready=True,
            mapping=mapping,
            dialect=resolved,
            span_versions=span_versions,
            version_receipt_verified=version_receipt_verified,
            _snapshot_check=assert_attached_layer_current,
            _connection=conn,
            _active_check=assert_snapshot_still_active,
        )


# ---------------------------------------------------------------------------
# ID and row filtering
# ---------------------------------------------------------------------------


def _filter_visible_ids_impl(
    conn: Any,
    record_ids: Sequence[int],
    *,
    guard: Guard,
    mapping: SchemaMapping,
    dialect: Dialect,
) -> list[int]:
    if isinstance(record_ids, (str, bytes, bytearray, Mapping)):
        raise RedactionDriftError("record_ids must be a collection of record ids")
    with _fail_closed(guard.origin or "primary store"):
        before = _assert_guard_current_impl(
            conn,
            guard,
            mapping=mapping,
            dialect=dialect,
        )
        cleaned = [
            coerce_record_id(record_id, origin="record_ids argument") for record_id in record_ids
        ]
        if not cleaned:
            after = _assert_guard_current_impl(
                conn,
                guard,
                mapping=mapping,
                dialect=dialect,
            )
            if after != before:
                raise RedactionDriftError(
                    "the guarded stores changed during the read; retry in a new snapshot.",
                    code="sql_snapshot_changed",
                )
            return []
        unique_ids = list(dict.fromkeys(cleaned))
        visible: set[int] = set()
        record_id_sql = dialect.qualified_column("r", mapping.record_id_column)
        flag_sql = dialect.qualified_column("r", mapping.flag_column)
        table_sql = _primary_relation(dialect, mapping, mapping.record_table)
        for chunk in _chunks(unique_ids, dialect.max_in_params):
            placeholders = ", ".join("?" for _ in chunk)
            rows = _fetchall(
                conn,
                dialect,
                f"SELECT {record_id_sql}, {flag_sql} FROM {table_sql} r "
                f"WHERE {record_id_sql} IN ({placeholders})",
                chunk,
            )
            for record_id, flag in rows:
                record_id = _coerce_sql_record_id(record_id, origin=mapping.record_table)
                if (
                    _coerce_sql_flag(flag, origin=mapping.record_table) == 0
                    and record_id not in guard.span_member_ids
                ):
                    visible.add(record_id)
        result = [record_id for record_id in cleaned if record_id in visible]
        after = _assert_guard_current_impl(
            conn,
            guard,
            mapping=mapping,
            dialect=dialect,
        )
        if after != before:
            raise RedactionDriftError(
                "the guarded stores changed during the read; retry in a new snapshot.",
                code="sql_snapshot_changed",
            )
        return result


def _pin_primary_read_view(
    conn: Any,
    snapshot: SqlReadSnapshot,
    *,
    mapping: SchemaMapping,
    dialect: Dialect,
) -> None:
    """Establish the primary read view before any span-store query."""

    snapshot.assert_active(conn, dialect=dialect)
    with _fail_closed("primary store"):
        _record_ids(conn, mapping=mapping, dialect=dialect)
    snapshot.assert_active(conn, dialect=dialect)


def materialized_filter_visible_ids(
    primary_conn: Any,
    span_conn: Any,
    record_ids: Sequence[int],
    *,
    mapping: SchemaMapping = DEFAULT_MAPPING,
    primary_dialect: Dialect | str | None = None,
    span_dialect: Dialect | str | None = None,
    origin: str = "",
    primary_snapshot_begin_sql: str | None = None,
    primary_snapshot_assume_no_transaction: bool = False,
    primary_snapshot_assume_transaction_active: bool = False,
    span_snapshot_begin_sql: str | None = None,
    span_snapshot_assume_no_transaction: bool = False,
    span_snapshot_assume_transaction_active: bool = False,
) -> list[int]:
    """Return strict VISIBLE ids from one fresh two-connection read.

    Input order and duplicates are preserved. BLUR, HIDDEN, and nonexistent
    ids are omitted. Both connections must be distinct and outside any active
    caller transaction because this function owns their snapshots.

    A primary-table read pins the primary view before the span snapshot opens.
    The guard and both snapshots are scoped to this call, checked again before
    a result is returned, and then closed.
    """

    if primary_conn is span_conn:
        raise RedactionDriftError(
            "the materialized path requires distinct primary and span connections; "
            "use guard_for_connection when one connection can reach both layers.",
            code="materialized_connection_overlap",
        )
    resolved_primary = (
        dialect_for(primary_dialect) if primary_dialect is not None else dialect_for(primary_conn)
    )
    resolved_span = (
        dialect_for(span_dialect) if span_dialect is not None else dialect_for(span_conn)
    )
    with sql_read_snapshot(
        primary_conn,
        dialect=resolved_primary,
        begin_sql=primary_snapshot_begin_sql,
        assume_no_transaction=primary_snapshot_assume_no_transaction,
        assume_transaction_active=primary_snapshot_assume_transaction_active,
    ) as primary_snapshot:
        _pin_primary_read_view(
            primary_conn,
            primary_snapshot,
            mapping=mapping,
            dialect=resolved_primary,
        )
        with sql_read_snapshot(
            span_conn,
            dialect=resolved_span,
            begin_sql=span_snapshot_begin_sql,
            assume_no_transaction=span_snapshot_assume_no_transaction,
            assume_transaction_active=span_snapshot_assume_transaction_active,
        ) as span_snapshot:
            guard = load_guard(
                span_conn,
                mapping=mapping,
                dialect=resolved_span,
                origin=origin,
                primary_snapshot=primary_snapshot,
                snapshot=span_snapshot,
            )
            with _materialized_operation(
                primary_conn,
                guard,
                primary_snapshot,
                dialect=resolved_primary,
            ):
                return _filter_visible_ids_impl(
                    primary_conn,
                    record_ids,
                    guard=guard,
                    mapping=mapping,
                    dialect=resolved_primary,
                )


def filter_visible_ids(
    conn: Any,
    record_ids: Sequence[int],
    *,
    guard: Guard,
    mapping: SchemaMapping = DEFAULT_MAPPING,
    dialect: Dialect | str | None = None,
    snapshot: SqlReadSnapshot | None = None,
    snapshot_begin_sql: str | None = None,
    snapshot_assume_no_transaction: bool = False,
    snapshot_assume_transaction_active: bool = False,
) -> list[int]:
    """Return the input ids that are VISIBLE on normal surfaces.

    Input order and duplicates are preserved.  Nonexistent ids are omitted.
    Freshness is re-verified first; drift refuses the whole call.

    Each chunk statement only binds the id-chunk placeholders (never the full
    span-member id set), so this stays under the dialect's parameter limit
    regardless of how large the span layer is; visibility is classified in
    Python instead of pushing the span exclusion into the SQL predicate.

    Any missing or out-of-domain flag anywhere in the primary table refuses
    the whole call during the freshness verification, before per-row
    classification starts. An id-list caller asks a direct question about a
    bounded set, so corruption is answered by refusing, never by silently
    dropping a row from the answer. Pass only ids you are prepared to have
    refuse together, or use a predicate serve path for large scans.

    A guard loaded directly from a span connection is operation-scoped and
    refuses here. Use :func:`materialized_filter_visible_ids` for the
    two-connection path.
    """

    if guard._sql_connection_scoped:
        raise RedactionDriftError(
            "connection-based materialized guards must be served through "
            "materialized_filter_visible_ids.",
            code="materialized_guard_operation_required",
        )
    resolved = dialect_for(dialect) if dialect is not None else dialect_for(conn)
    if snapshot is None:
        with sql_read_snapshot(
            conn,
            dialect=resolved,
            begin_sql=snapshot_begin_sql,
            assume_no_transaction=snapshot_assume_no_transaction,
            assume_transaction_active=snapshot_assume_transaction_active,
        ) as owned_snapshot:
            return filter_visible_ids(
                conn,
                record_ids,
                guard=guard,
                mapping=mapping,
                dialect=resolved,
                snapshot=owned_snapshot,
            )
    snapshot.assert_active(conn, dialect=resolved)
    result = _filter_visible_ids_impl(
        conn,
        record_ids,
        guard=guard,
        mapping=mapping,
        dialect=resolved,
    )
    snapshot.assert_active(conn, dialect=resolved)
    return result


def is_record_visible(
    conn: Any,
    record_id: int,
    *,
    guard: Guard,
    mapping: SchemaMapping = DEFAULT_MAPPING,
    dialect: Dialect | str | None = None,
    snapshot: SqlReadSnapshot | None = None,
    snapshot_begin_sql: str | None = None,
    snapshot_assume_no_transaction: bool = False,
    snapshot_assume_transaction_active: bool = False,
) -> bool:
    """Strictly VISIBLE only; BLUR and HIDDEN rows, and ids that match no
    record, all return False."""

    return bool(
        filter_visible_ids(
            conn,
            [record_id],
            guard=guard,
            mapping=mapping,
            dialect=dialect,
            snapshot=snapshot,
            snapshot_begin_sql=snapshot_begin_sql,
            snapshot_assume_no_transaction=snapshot_assume_no_transaction,
            snapshot_assume_transaction_active=snapshot_assume_transaction_active,
        )
    )


def _status_primary_counts(
    conn: Any,
    *,
    span_member_ids: Iterable[int],
    mapping: SchemaMapping,
    dialect: Dialect,
) -> tuple[int, int, int, int, int, int, int]:
    """Collect counts without relying on backend-specific flag comparisons."""

    span_ids = set(_clean_ids(span_member_ids, origin="span member ids"))
    table_sql = _primary_relation(dialect, mapping, mapping.record_table)
    id_sql = dialect.quote_identifier(mapping.record_id_column)
    flag_sql = dialect.quote_identifier(mapping.flag_column)
    total = 0
    flagged = 0
    flag0_total = 0
    wellformed_total = 0
    span_in_primary = 0
    span_only_hidden = 0
    span_wellformed_hidden = 0
    for raw_id, raw_flag in _iter_rows(
        conn,
        dialect,
        f"SELECT {id_sql}, {flag_sql} FROM {table_sql}",
    ):
        total += 1
        try:
            flag = _coerce_sql_flag(raw_flag, origin=mapping.record_table)
        except RedactionDriftError:
            flag = None
        if flag is not None:
            wellformed_total += 1
            if flag == 1:
                flagged += 1
            else:
                flag0_total += 1
        try:
            record_id = _coerce_sql_record_id(raw_id, origin=mapping.record_table)
        except RedactionDriftError:
            continue
        if record_id not in span_ids:
            continue
        span_in_primary += 1
        if flag is not None:
            span_wellformed_hidden += 1
            if flag == 0:
                span_only_hidden += 1
    return (
        total,
        flagged,
        flag0_total,
        wellformed_total,
        span_in_primary,
        span_only_hidden,
        span_wellformed_hidden,
    )


def status(
    conn: Any,
    guard: Guard,
    *,
    mapping: SchemaMapping = DEFAULT_MAPPING,
    dialect: Dialect | str | None = None,
    snapshot: SqlReadSnapshot | None = None,
    snapshot_begin_sql: str | None = None,
    snapshot_assume_no_transaction: bool = False,
    snapshot_assume_transaction_active: bool = False,
) -> dict[str, Any]:
    """Counts-only readiness report.  Reads only; emits no record content.

    Every statement here binds at most one ``max_in_params``-sized id chunk,
    never the whole span-member set: the visible/blur counts are derived by
    subtracting chunked in-span counts from whole-table flag counts, so this
    stays usable at production span-layer sizes where an id-list predicate
    would exceed the dialect's per-statement parameter budget.

    Malformed primary ids or flags are reported through the refusal fields
    like any other refusal; only an unreadable store raises. When the mapped
    id or flag column is missing, the counts are null and the refusal says
    which column.
    """

    resolved = dialect_for(dialect) if dialect is not None else dialect_for(conn)
    if guard._sql_connection_scoped:
        raise RedactionDriftError(
            "connection-based materialized guards are operation-scoped and "
            "cannot be reused for status collection.",
            code="materialized_guard_operation_required",
        )
    if snapshot is None:
        with sql_read_snapshot(
            conn,
            dialect=resolved,
            begin_sql=snapshot_begin_sql,
            assume_no_transaction=snapshot_assume_no_transaction,
            assume_transaction_active=snapshot_assume_transaction_active,
        ) as owned_snapshot:
            return status(
                conn,
                guard,
                mapping=mapping,
                dialect=resolved,
                snapshot=owned_snapshot,
            )
    with _fail_closed(guard.origin or "primary store"):
        snapshot.assert_active(conn, dialect=resolved)
        initial_state: tuple[frozenset[int], frozenset[int]] | None = None
        initial_refusal: RedactionDriftError | None = None
        try:
            initial_state = _assert_guard_current_impl(
                conn,
                guard,
                mapping=mapping,
                dialect=resolved,
            )
        except RedactionDriftError as exc:
            initial_refusal = exc
        # Capture instead of raising: this readiness report is the tool an
        # operator uses to see what is wrong, so it must not die on the exact
        # condition it exists to report.  assert_guard_current above runs the
        # same checks first, so it usually captured the same refusal already.
        try:
            _assert_primary_ids_well_formed(conn, mapping=mapping, dialect=resolved)
            _assert_primary_flags_well_formed(conn, mapping=mapping, dialect=resolved)
        except RedactionDriftError as exc:
            if initial_refusal is None:
                initial_refusal = exc
        total: int | None = None
        flagged: int | None = None
        visible: int | None = None
        visible_or_blur: int | None = None
        span_in_primary: int | None = None
        span_only_hidden: int | None = None
        try:
            _assert_primary_columns_present(conn, mapping=mapping, dialect=resolved)
        except RedactionDriftError as exc:
            # Without the mapped columns there is nothing to count; the counts
            # stay null and the refusal explains why.
            if initial_refusal is None:
                initial_refusal = exc
        else:
            (
                total,
                flagged,
                flag0_total,
                wellformed_total,
                span_in_primary,
                span_only_hidden,
                span_wellformed_hidden,
            ) = _status_primary_counts(
                conn,
                span_member_ids=guard.span_member_ids,
                mapping=mapping,
                dialect=resolved,
            )
            visible = flag0_total - span_only_hidden
            visible_or_blur = wellformed_total - span_wellformed_hidden
        counted = total is not None and visible is not None and visible_or_blur is not None
        witness: tuple[int, str] | None = None
        try:
            witness = _drift_witness(conn, mapping=mapping, dialect=resolved)
        except RedactionDriftError as exc:
            if initial_refusal is None:
                initial_refusal = exc
        report = {
            "records": total,
            "flagged": flagged,
            "visible_normal_records": visible,
            # Standalone flagged = flagged AND not in-span = the BLUR state.
            "blurred_standalone": (visible_or_blur - visible) if counted else None,
            # HIDDEN = in-span (regardless of the record's own flag).
            "hidden_in_span": span_in_primary,
            "deliverable_with_blur": visible_or_blur,
            "excluded_total": (total - visible) if counted else None,
            "excluded_by_flag": flagged,
            "span_ids_present_in_primary": span_in_primary,
            "excluded_by_span_only": span_only_hidden,
            "span_layer_ready": guard.span_layer_ready,
            "span_sources": list(guard.span_sources),
            "unique_span_member_ids": len(guard.span_member_ids),
            # Counts only: the digest is withheld here; sync (including the
            # digest comparison) is reported via layers_in_sync/refusal.
            "drift_witness": ({"member_count": witness[0]} if witness is not None else None),
            "predicate": f"{mapping.flag_column} = 0 AND {mapping.record_id_column} not in spans",
            "predicate_include_blur": (
                f"{mapping.flag_column} in (0, 1) AND {mapping.record_id_column} not in spans"
            ),
        }
        try:
            final_state = _assert_guard_current_impl(
                conn,
                guard,
                mapping=mapping,
                dialect=resolved,
            )
            if initial_state is not None and final_state != initial_state:
                raise RedactionDriftError(
                    "the guarded stores changed during status collection; retry.",
                    code="sql_snapshot_changed",
                )
            if initial_refusal is not None:
                raise initial_refusal
        except RedactionDriftError as exc:
            report["layers_in_sync"] = False
            report["refusal"] = str(exc)
            report.update({f"refusal_{key}": value for key, value in refusal_details(exc).items()})
        else:
            report["layers_in_sync"] = True
        snapshot.assert_active(conn, dialect=resolved)
        return report
