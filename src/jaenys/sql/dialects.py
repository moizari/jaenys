"""SQL dialect descriptions for the span-visibility engine.

The engine builds every statement internally with ``qmark`` (``?``)
placeholders and positional parameters, then renders them into the target
dialect right before execution.  A :class:`Dialect` is a small frozen value
object -- adding support for another SQL engine usually means constructing one
of these (~10 lines), not writing code.

The library never imports database drivers; callers open their own PEP 249
connection (psycopg, PyMySQL, pyodbc, oracledb, sqlite3, ...) and pass it in.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Sequence

from ..core import RedactionDriftError, validate_name, validate_namespace

__all__ = [
    "Dialect",
    "SQLITE",
    "POSTGRESQL",
    "MYSQL",
    "TIDB",
    "MSSQL",
    "ORACLE",
    "GENERIC_ANSI",
    "DIALECTS",
    "generic_ansi",
    "dialect_for",
]

_PARAMSTYLES = {"qmark", "format", "pyformat", "numeric", "named"}
_IDENTIFIER_CASES = {"preserve", "upper", "lower"}
_QUOTE_PAIRS = {('"', '"'), ("`", "`"), ("[", "]")}
_SAFE_DUMMY_FROM = re.compile(r" FROM [A-Za-z_][A-Za-z0-9_]*\Z", re.IGNORECASE)
_SAFE_SCHEMA_EXPR = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\(\))?\Z")


def _qmark_parts(
    sql: str,
    *,
    bracket_identifiers: bool = False,
    postgres_dollar_quotes: bool = False,
    mysql_dash_comments: bool = False,
    mysql_hash_comments: bool = False,
    backslash_escapes: bool = False,
    nested_block_comments: bool = False,
    postgres_question_operators: bool = False,
    oracle_alternative_quotes: bool = False,
) -> list[str]:
    """Split on bind markers while preserving SQL literals and comments."""

    parts: list[str] = []
    current: list[str] = []
    index = 0
    length = len(sql)
    while index < length:
        character = sql[index]
        if oracle_alternative_quotes:
            quote_opener = -1
            if (
                character in {"q", "Q"}
                and index + 2 < length
                and sql[index + 1] == "'"
                and (index == 0 or not (sql[index - 1].isalnum() or sql[index - 1] == "_"))
            ):
                quote_opener = index + 2
            elif (
                character in {"n", "N"}
                and index + 3 < length
                and sql[index + 1] in {"q", "Q"}
                and sql[index + 2] == "'"
                and (index == 0 or not (sql[index - 1].isalnum() or sql[index - 1] == "_"))
            ):
                quote_opener = index + 3
            if quote_opener >= 0 and not sql[quote_opener].isspace():
                opener = sql[quote_opener]
                closer = {"[": "]", "{": "}", "(": ")", "<": ">"}.get(opener, opener)
                end = sql.find(closer + "'", quote_opener + 1)
                if end < 0:
                    current.append(sql[index:])
                    index = length
                else:
                    end += 2
                    current.append(sql[index:end])
                    index = end
                continue
        if character == "?":
            # A doubled marker escapes a literal question mark while
            # converting to a non-qmark driver style. It is needed for
            # operators whose spelling would otherwise look like a bind.
            if index + 1 < length and sql[index + 1] == "?":
                current.append("?")
                index += 2
                continue
            if postgres_question_operators and index + 1 < length and sql[index + 1] in {"|", "&"}:
                current.append(sql[index : index + 2])
                index += 2
                continue
            parts.append("".join(current))
            current.clear()
            index += 1
            continue
        if character in ("'", '"', "`"):
            delimiter = character
            postgres_escape_string = (
                postgres_dollar_quotes
                and delimiter == "'"
                and index > 0
                and sql[index - 1] in {"E", "e"}
                and (index < 2 or not (sql[index - 2].isalnum() or sql[index - 2] == "_"))
            )
            current.append(character)
            index += 1
            while index < length:
                current.append(sql[index])
                if (
                    (backslash_escapes or postgres_escape_string)
                    and sql[index] == "\\"
                    and index + 1 < length
                ):
                    current.append(sql[index + 1])
                    index += 2
                    continue
                if sql[index] == delimiter:
                    if index + 1 < length and sql[index + 1] == delimiter:
                        current.append(sql[index + 1])
                        index += 2
                        continue
                    index += 1
                    break
                index += 1
            continue
        if bracket_identifiers and character == "[":
            current.append(character)
            index += 1
            while index < length:
                current.append(sql[index])
                if sql[index] == "]":
                    if index + 1 < length and sql[index + 1] == "]":
                        current.append(sql[index + 1])
                        index += 2
                        continue
                    index += 1
                    break
                index += 1
            continue
        if (
            postgres_dollar_quotes
            and character == "$"
            and (index == 0 or not (sql[index - 1].isalnum() or sql[index - 1] in {"_", "$"}))
        ):
            delimiter_match = re.match(r"\$(?:[A-Za-z_][A-Za-z0-9_]*)?\$", sql[index:])
            if delimiter_match is not None:
                delimiter = delimiter_match.group(0)
                end = sql.find(delimiter, index + len(delimiter))
                if end < 0:
                    current.append(sql[index:])
                    index = length
                else:
                    end += len(delimiter)
                    current.append(sql[index:end])
                    index = end
                continue
        if character == "-" and index + 1 < length and sql[index + 1] == "-":
            if mysql_dash_comments and (index + 2 >= length or not sql[index + 2].isspace()):
                current.append("--")
                index += 2
                continue
            newline = sql.find("\n", index + 2)
            if newline < 0:
                current.append(sql[index:])
                index = length
            else:
                current.append(sql[index : newline + 1])
                index = newline + 1
            continue
        if mysql_hash_comments and character == "#":
            newline = sql.find("\n", index + 1)
            if newline < 0:
                current.append(sql[index:])
                index = length
            else:
                current.append(sql[index : newline + 1])
                index = newline + 1
            continue
        if character == "/" and index + 1 < length and sql[index + 1] == "*":
            if nested_block_comments:
                start = index
                depth = 1
                index += 2
                while index < length and depth:
                    if sql.startswith("/*", index):
                        depth += 1
                        index += 2
                    elif sql.startswith("*/", index):
                        depth -= 1
                        index += 2
                    else:
                        index += 1
                current.append(sql[start:index])
            else:
                end = sql.find("*/", index + 2)
                if end < 0:
                    current.append(sql[index:])
                    index = length
                else:
                    current.append(sql[index : end + 2])
                    index = end + 2
            continue
        current.append(character)
        index += 1
    parts.append("".join(current))
    return parts


# Introspection strategies (how table/column existence is discovered).
INTROSPECTION_SQLITE = "sqlite"  # sqlite_master + PRAGMA table_info
INTROSPECTION_INFORMATION_SCHEMA = "information_schema"
INTROSPECTION_ORACLE = "oracle"  # all_tables / all_tab_columns
_INTROSPECTION_STRATEGIES = {
    INTROSPECTION_SQLITE,
    INTROSPECTION_INFORMATION_SCHEMA,
    INTROSPECTION_ORACLE,
}


@dataclass(frozen=True)
class Dialect:
    """Everything engine-specific the SQL backend needs to know."""

    name: str
    paramstyle: str = "qmark"
    quote_open: str = '"'
    quote_close: str = '"'
    introspection: str = INTROSPECTION_INFORMATION_SCHEMA
    max_in_params: int = 500
    # FROM clause required for table-less SELECTs (Oracle: " FROM dual").
    dummy_from: str = ""
    # Total bound-parameter budget for ONE statement.  Chunked NOT IN clauses
    # are ANDed into a single statement, so the whole span-member set counts
    # against this; exceeding an engine's real cap (MSSQL ~2100, old SQLite
    # 999/32766) surfaces as an opaque driver error, so the engine refuses
    # first with a message that names the fix.  Conservative default for
    # hand-built dialects; built-ins override per engine.
    max_statement_params: int = 2000
    # How quoted identifiers are case-folded before quoting.  Oracle folds
    # unquoted DDL to uppercase, so a conventionally created table named
    # span_members is stored as SPAN_MEMBERS and quoted-lowercase queries
    # miss it (ORA-00942).  "preserve" leaves names exactly as mapped.
    identifier_case: str = "preserve"
    # Trusted SQL expression returning the connection's current schema, used
    # to scope information_schema introspection when no namespace is given
    # (multi-schema databases can hold same-named tables in other schemas).
    # None disables the extra filter (SQLite/Oracle branches don't use it).
    current_schema_expr: str | None = None

    def __post_init__(self) -> None:
        validate_name(self.name, kind="dialect name")
        if self.paramstyle not in _PARAMSTYLES:
            raise RedactionDriftError(
                f"unknown paramstyle {self.paramstyle!r}; expected one of {sorted(_PARAMSTYLES)}"
            )
        if isinstance(self.max_in_params, bool) or not isinstance(self.max_in_params, int):
            raise RedactionDriftError("max_in_params must be an integer")
        if self.max_in_params < 1:
            raise RedactionDriftError("max_in_params must be at least 1")
        if isinstance(self.max_statement_params, bool) or not isinstance(
            self.max_statement_params, int
        ):
            raise RedactionDriftError("max_statement_params must be an integer")
        if self.max_statement_params < 1:
            raise RedactionDriftError("max_statement_params must be at least 1")
        if self.max_in_params > self.max_statement_params:
            raise RedactionDriftError("max_in_params must not exceed max_statement_params")
        if self.identifier_case not in _IDENTIFIER_CASES:
            raise RedactionDriftError(
                f"unknown identifier_case {self.identifier_case!r}; "
                f"expected one of {sorted(_IDENTIFIER_CASES)}"
            )
        if self.introspection not in _INTROSPECTION_STRATEGIES:
            raise RedactionDriftError(f"unknown introspection strategy {self.introspection!r}")
        if (self.quote_open, self.quote_close) not in _QUOTE_PAIRS:
            raise RedactionDriftError("SQL identifier quote delimiters are not supported")
        if self.dummy_from and not _SAFE_DUMMY_FROM.fullmatch(self.dummy_from):
            raise RedactionDriftError("dummy_from must be one safe FROM clause")
        if self.current_schema_expr is not None and not _SAFE_SCHEMA_EXPR.fullmatch(
            self.current_schema_expr
        ):
            raise RedactionDriftError("current_schema_expr must be one safe SQL name or call")

    # -- identifiers --------------------------------------------------------

    def quote_identifier(self, identifier: str) -> str:
        """Validate (allowlist) and quote a simple identifier.

        Case folding (``identifier_case``) is applied AFTER validation, so the
        allowlist always sees the caller's original spelling.
        """

        validate_name(identifier, kind="SQL identifier")
        if self.identifier_case == "upper":
            identifier = identifier.upper()
        elif self.identifier_case == "lower":
            identifier = identifier.lower()
        return f"{self.quote_open}{identifier}{self.quote_close}"

    def qualified_column(self, alias: str, column: str) -> str:
        """Return ``alias.column`` with validated identifiers."""

        quoted = self.quote_identifier(column)
        if not alias:
            return quoted
        return f"{self.quote_identifier(alias)}.{quoted}"

    def namespace_prefix(self, namespace: str | None) -> str:
        """Return a quoted namespace prefix or ``""`` when unqualified."""

        if not namespace:
            return ""
        validate_namespace(namespace, kind="SQL namespace")
        parts = namespace.split(".")
        if len(parts) == 2 and self.name != "mssql":
            raise RedactionDriftError(
                f"database.schema namespaces are supported only by mssql, not {self.name}"
            )
        return "".join(f"{self.quote_identifier(part)}." for part in parts)

    def namespace_parts(self, namespace: str | None) -> tuple[str, ...]:
        """Return validated namespace identifiers for introspection helpers."""

        if not namespace:
            return ()
        validate_namespace(namespace, kind="SQL namespace")
        parts = tuple(namespace.split("."))
        if len(parts) == 2 and self.name != "mssql":
            raise RedactionDriftError(
                f"database.schema namespaces are supported only by mssql, not {self.name}"
            )
        return parts

    # -- parameter rendering -------------------------------------------------

    def render(self, sql: str, params: Sequence[Any]) -> tuple[str, Any]:
        """Render qmark SQL + positional params into this dialect's style.

        The engine never embeds literals, so every ``?`` in ``sql`` is a
        placeholder by construction.
        """

        if not isinstance(sql, str) or not sql.strip():
            raise RedactionDriftError("SQL must be a non-empty string")
        if isinstance(params, (str, bytes, bytearray, Mapping)):
            raise RedactionDriftError("SQL parameters must be a positional collection")
        try:
            stable_params = tuple(params)
        except Exception:
            raise RedactionDriftError(
                "SQL parameters must be a finite positional collection"
            ) from None
        parameter_count = len(stable_params)
        if parameter_count > self.max_statement_params:
            raise RedactionDriftError(
                f"{parameter_count} parameters exceed the {self.name} per-statement "
                f"budget of {self.max_statement_params}"
            )
        parts = _qmark_parts(
            sql,
            bracket_identifiers=self.quote_open == "[",
            postgres_dollar_quotes=self.name in {"postgresql", "redshift"},
            mysql_dash_comments=self.name in {"mysql", "tidb", "vitess"},
            mysql_hash_comments=self.name in {"mysql", "tidb", "vitess"},
            backslash_escapes=self.name in {"mysql", "tidb", "vitess"},
            nested_block_comments=self.name in {"postgresql", "redshift", "mssql"},
            postgres_question_operators=self.name in {"postgresql", "redshift"},
            oracle_alternative_quotes=self.name == "oracle",
        )
        expected = len(parts) - 1
        if expected != parameter_count:
            raise RedactionDriftError(
                f"placeholder/parameter mismatch: {expected} placeholders, {parameter_count} params"
            )
        if self.paramstyle == "qmark":
            collapsed_parts = _qmark_parts(
                sql.replace("??", "?"),
                bracket_identifiers=self.quote_open == "[",
                postgres_dollar_quotes=self.name in {"postgresql", "redshift"},
                mysql_dash_comments=self.name in {"mysql", "tidb", "vitess"},
                mysql_hash_comments=self.name in {"mysql", "tidb", "vitess"},
                backslash_escapes=self.name in {"mysql", "tidb", "vitess"},
                nested_block_comments=self.name in {"postgresql", "redshift", "mssql"},
                postgres_question_operators=self.name in {"postgresql", "redshift"},
                oracle_alternative_quotes=self.name == "oracle",
            )
            if len(collapsed_parts) > len(parts):
                raise RedactionDriftError(
                    "a qmark driver cannot escape a bare question-mark operator; "
                    "use a driver with a non-qmark parameter style"
                )
            return sql, stable_params
        if self.paramstyle == "format":
            return "%s".join(part.replace("%", "%%") for part in parts), stable_params

        if self.paramstyle == "numeric":
            rendered = "".join(
                part + (f":{index + 1}" if index < parameter_count else "")
                for index, part in enumerate(parts)
            )
            return rendered, stable_params
        names = [f"p{index}" for index in range(parameter_count)]
        if self.paramstyle == "named":
            # named-style drivers (oracledb, cx_Oracle) bind ":name" directly
            # and never run %-interpolation over the statement, so doubling
            # "%" here would corrupt a literal instead of escaping anything.
            rendered = "".join(
                part + (f":{names[index]}" if index < parameter_count else "")
                for index, part in enumerate(parts)
            )
        else:  # pyformat
            rendered = "".join(
                part.replace("%", "%%") + (f"%({names[index]})s" if index < parameter_count else "")
                for index, part in enumerate(parts)
            )
        return rendered, {name: value for name, value in zip(names, stable_params)}


# max_statement_params: modern SQLite allows 32766 bound variables (999 before
# 3.32); MSSQL caps at ~2100 per statement; the other engines take far more,
# capped here at a sane 60000.  Oracle folds unquoted DDL to uppercase, so its
# dialect upper-folds mapped names by default -- use
# ``dataclasses.replace(ORACLE, identifier_case="preserve")`` for schemas that
# were intentionally created with lowercase quoted identifiers.
SQLITE = Dialect(
    name="sqlite",
    paramstyle="qmark",
    introspection=INTROSPECTION_SQLITE,
    max_statement_params=32000,
)
POSTGRESQL = Dialect(
    name="postgresql",
    paramstyle="format",
    max_statement_params=60000,
    current_schema_expr="current_schema()",
)
MYSQL = Dialect(
    name="mysql",
    paramstyle="format",
    quote_open="`",
    quote_close="`",
    max_statement_params=60000,
    current_schema_expr="DATABASE()",
    # MySQL before 8.0.19 and every MariaDB reject a WHERE with no FROM.
    dummy_from=" FROM DUAL",
)
TIDB = replace(MYSQL, name="tidb")
MSSQL = Dialect(
    name="mssql",
    paramstyle="qmark",
    quote_open="[",
    quote_close="]",
    max_statement_params=2000,
    current_schema_expr="SCHEMA_NAME()",
)
ORACLE = Dialect(
    name="oracle",
    paramstyle="named",
    introspection=INTROSPECTION_ORACLE,
    dummy_from=" FROM dual",
    max_statement_params=60000,
    identifier_case="upper",
)
GENERIC_ANSI = Dialect(name="generic_ansi", paramstyle="qmark", max_statement_params=2000)
_REDSHIFT = replace(POSTGRESQL, name="redshift")
_VITESS = replace(MYSQL, name="vitess")


def generic_ansi(paramstyle: str = "qmark") -> Dialect:
    """A standards-leaning fallback dialect with a caller-chosen paramstyle."""

    return replace(GENERIC_ANSI, paramstyle=paramstyle)


# Name registry, including same-technology compatibles served by an existing
# dialect (wire/SQL-compatible forks and managed offerings).
DIALECTS: dict[str, Dialect] = {
    "sqlite": SQLITE,
    "sqlite3": SQLITE,
    "postgresql": POSTGRESQL,
    "postgres": POSTGRESQL,
    "cockroachdb": POSTGRESQL,
    "redshift": _REDSHIFT,
    "alloydb": POSTGRESQL,
    "aurora-postgresql": POSTGRESQL,
    "mysql": MYSQL,
    "mariadb": MYSQL,
    "tidb": TIDB,
    "aurora-mysql": MYSQL,
    "vitess": _VITESS,
    "mssql": MSSQL,
    "sqlserver": MSSQL,
    "azure-sql": MSSQL,
    "oracle": ORACLE,
    "generic": GENERIC_ANSI,
    "ansi": GENERIC_ANSI,
    "generic_ansi": GENERIC_ANSI,
}

# pyodbc speaks qmark, but pymssql speaks pyformat: it binds %s / %(name)s and
# rejects ?.  Same SQL Server quoting and introspection, only the paramstyle
# differs.
_MSSQL_PYMSSQL = replace(MSSQL, paramstyle="pyformat")
# PyMySQL and mysqlclient take %s, but MariaDB Connector/Python defaults to
# qmark (?).  The SQL dialect is otherwise MySQL's.
_MYSQL_MARIADB = replace(MYSQL, paramstyle="qmark")

# Driver module name -> dialect, for auto-detection from live connections.
_DRIVER_MODULES: dict[str, Dialect] = {
    "sqlite3": SQLITE,
    "psycopg": POSTGRESQL,
    "psycopg2": POSTGRESQL,
    "pg8000": POSTGRESQL,
    "pymysql": MYSQL,
    "MySQLdb": MYSQL,
    "mysql": MYSQL,  # mysql-connector-python
    "mariadb": _MYSQL_MARIADB,
    "pyodbc": MSSQL,  # pyodbc serves many engines; pass dialect= to override
    "pymssql": _MSSQL_PYMSSQL,
    "oracledb": ORACLE,
    "cx_Oracle": ORACLE,
}


def dialect_for(target: Any) -> Dialect:
    """Resolve a dialect from a name, a Dialect, or a live connection.

    Connection detection inspects the driver's top-level module name.  For an
    unknown PEP 249 driver, the module's mandatory ``paramstyle`` attribute
    seeds :data:`GENERIC_ANSI`.  An explicit ``Dialect`` always wins -- pass
    one whenever detection could be ambiguous (e.g. pyodbc to a non-MSSQL
    engine).
    """

    if isinstance(target, Dialect):
        return target
    if isinstance(target, str):
        dialect = DIALECTS.get(target.strip().lower())
        if dialect is None:
            raise RedactionDriftError(
                f"unknown dialect name {target!r}; known: {sorted(set(DIALECTS))}"
            )
        return dialect

    module_name = type(target).__module__.split(".")[0]
    known = _DRIVER_MODULES.get(module_name)
    if known is not None:
        return known
    import sys

    module = sys.modules.get(module_name)
    paramstyle = getattr(module, "paramstyle", None)
    if paramstyle in _PARAMSTYLES:
        return generic_ansi(paramstyle)
    raise RedactionDriftError(
        f"could not detect a SQL dialect for {type(target)!r}; pass dialect= explicitly."
    )
