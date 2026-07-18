"""Golden-rendering tests for ``jaenys.sql.dialects``.

Covers identifier quoting per dialect, positional-to-dialect param
rendering, name resolution (including aliases and connection
auto-detection), the ``generic_ansi`` factory, Oracle's dummy-FROM/named
paramstyle and identifier case folding, introspection schema scoping, and
one end-to-end predicate render.
"""

from __future__ import annotations

import dataclasses
import sqlite3
from contextlib import closing
from typing import Any

import pytest

from jaenys import SchemaMapping, RedactionDriftError
from jaenys.sql import (
    MYSQL,
    TIDB,
    SqlPredicate,
    combine_predicates,
    flag_predicate,
    not_in_span_predicate,
)
from jaenys.sql.dialects import (
    GENERIC_ANSI,
    MSSQL,
    ORACLE,
    POSTGRESQL,
    SQLITE,
    Dialect,
    dialect_for,
    generic_ansi,
)
from jaenys.sql.guard import (
    _assert_mapping_roles_distinct,
    _assert_mysql_innodb_tables,
    _primary_relation,
    _span_namespace,
    table_columns,
    table_exists,
)

ALL_BUILTIN_DIALECTS = [SQLITE, POSTGRESQL, MYSQL, TIDB, MSSQL, ORACLE, GENERIC_ANSI]


def test_non_sqlite_primary_relations_require_a_fixed_namespace() -> None:
    with pytest.raises(RedactionDriftError) as caught:
        _primary_relation(POSTGRESQL, SchemaMapping(), "records")
    assert caught.value.code == "primary_namespace_required"

    mapping = SchemaMapping(primary_namespace="app")
    assert _primary_relation(POSTGRESQL, mapping, "records") == '"app"."records"'

    with pytest.raises(RedactionDriftError) as caught:
        _span_namespace(POSTGRESQL, mapping)
    assert caught.value.code == "span_namespace_required"

    with pytest.raises(RedactionDriftError) as caught:
        _primary_relation(
            SQLITE,
            SchemaMapping(primary_namespace="temp"),
            "records",
        )
    assert caught.value.code == "primary_namespace_invalid"

    with pytest.raises(RedactionDriftError) as caught:
        _primary_relation(
            POSTGRESQL,
            SchemaMapping(primary_namespace="database.app"),
            "records",
        )
    assert caught.value.code == "primary_namespace_invalid"

    mapping = SchemaMapping(primary_namespace="database.app")
    assert _primary_relation(MSSQL, mapping, "records") == "[database].[app].[records]"


CASE_DISTINCT_MAPPING_OVERRIDES = [
    {"flag_column": "RECORD_ID"},
    {"span_member_id_column": "SPAN_ID"},
    {"span_group_version_column": "SPAN_ID"},
    {"span_member_id_column": "POSITION"},
    {"mirror_reason_column": "RECORD_ID"},
    {"mirror_table": "SPAN_MEMBERS"},
    {"meta_table": "RECORDS"},
]

EVIL_IDENTIFIER = 'x"; DROP TABLE r --'


# ---------------------------------------------------------------------------
# Identifier quoting
# ---------------------------------------------------------------------------


def test_sqlite_postgresql_generic_ansi_use_double_quotes() -> None:
    for dialect in (SQLITE, POSTGRESQL, GENERIC_ANSI):
        assert dialect.quote_identifier("col") == '"col"'


def test_mysql_uses_backticks() -> None:
    assert MYSQL.quote_identifier("col") == "`col`"


def test_mssql_uses_square_brackets() -> None:
    assert MSSQL.quote_identifier("col") == "[col]"


@pytest.mark.parametrize("dialect", ALL_BUILTIN_DIALECTS, ids=lambda d: d.name)
def test_quote_identifier_rejects_evil_identifiers(dialect: Dialect) -> None:
    with pytest.raises(RedactionDriftError):
        dialect.quote_identifier(EVIL_IDENTIFIER)


@pytest.mark.parametrize("overrides", CASE_DISTINCT_MAPPING_OVERRIDES)
def test_sqlite_rejects_case_distinct_mapping_roles(overrides: dict[str, str]) -> None:
    mapping = SchemaMapping(**overrides)

    with pytest.raises(RedactionDriftError):
        _assert_mapping_roles_distinct(mapping, SQLITE)


@pytest.mark.parametrize("overrides", CASE_DISTINCT_MAPPING_OVERRIDES)
def test_postgresql_accepts_case_distinct_mapping_roles(overrides: dict[str, str]) -> None:
    mapping = SchemaMapping(**overrides)

    _assert_mapping_roles_distinct(mapping, POSTGRESQL)


def test_sqlite_predicate_refuses_case_distinct_record_and_flag_columns() -> None:
    mapping = SchemaMapping(flag_column="RECORD_ID")

    with pytest.raises(RedactionDriftError, match="record_id_column"):
        flag_predicate("r", mapping=mapping, dialect=SQLITE)


def test_postgresql_predicate_accepts_case_distinct_record_and_flag_columns() -> None:
    mapping = SchemaMapping(flag_column="RECORD_ID")

    assert flag_predicate("r", mapping=mapping, dialect=POSTGRESQL) == '"r"."RECORD_ID" = 0'


# ---------------------------------------------------------------------------
# render()
# ---------------------------------------------------------------------------


def test_render_qmark_is_passthrough() -> None:
    sql, params = SQLITE.render("a = ? AND b = ?", (1, 2))
    assert sql == "a = ? AND b = ?"
    assert params == (1, 2)


def test_render_refuses_mapping_parameters() -> None:
    with pytest.raises(RedactionDriftError, match="positional collection"):
        SQLITE.render("a = ?", {"value": 1})


def test_sql_predicate_refuses_mapping_parameters() -> None:
    with pytest.raises(RedactionDriftError, match="positional collection"):
        SqlPredicate("a = ?", {"value": 1})  # type: ignore[arg-type]


def test_render_qmark_refuses_a_bare_escaped_question_operator() -> None:
    with pytest.raises(RedactionDriftError, match="qmark driver cannot escape"):
        SQLITE.render("payload ?? ?", ("key",))


def test_render_qmark_keeps_question_marks_inside_literals() -> None:
    sql, params = SQLITE.render("SELECT '??', ?", (1,))
    assert sql == "SELECT '??', ?"
    assert params == (1,)


def test_render_mysql_ignores_question_marks_in_hash_comments() -> None:
    sql, params = MYSQL.render("SELECT 1 # why?\nWHERE value = ?", (7,))
    assert sql == "SELECT 1 # why?\nWHERE value = %s"
    assert params == (7,)


def test_render_oracle_preserves_alternative_quoted_literals() -> None:
    sql, params = ORACLE.render("SELECT q'[What's ?]' AS example, ? FROM dual", (7,))
    assert sql == "SELECT q'[What's ?]' AS example, :p0 FROM dual"
    assert params == {"p0": 7}


def test_render_format_gives_percent_s_with_tuple() -> None:
    sql, params = POSTGRESQL.render("a = ? AND b = ?", (1, 2))
    assert sql == "a = %s AND b = %s"
    assert params == (1, 2)


def test_render_pyformat_gives_named_percent_dict() -> None:
    dialect = generic_ansi("pyformat")
    sql, params = dialect.render("a = ? AND b = ?", (1, 2))
    assert sql == "a = %(p0)s AND b = %(p1)s"
    assert params == {"p0": 1, "p1": 2}


@pytest.mark.parametrize("dialect", [POSTGRESQL, MYSQL, generic_ansi("pyformat")])
def test_render_escapes_literal_percent_for_percent_style_drivers(dialect: Dialect) -> None:
    sql, _params = dialect.render("name LIKE 'a%' AND id = ?", (7,))

    if dialect.paramstyle == "format":
        assert sql == "name LIKE 'a%%' AND id = %s"
    else:
        assert sql == "name LIKE 'a%%' AND id = %(p0)s"


def test_render_named_style_does_not_double_percent_literals() -> None:
    # oracledb/cx_Oracle bind ":name" directly and never run %-interpolation
    # over the statement, so a literal "%" must survive untouched.
    sql, params = ORACLE.render("r.status = '100%' AND r.id = ?", (5,))

    assert "100%" in sql
    assert "100%%" not in sql
    assert sql == "r.status = '100%' AND r.id = :p0"
    assert params == {"p0": 5}


def test_render_format_style_still_doubles_percent_literals() -> None:
    sql, params = POSTGRESQL.render("r.status = '100%' AND r.id = ?", (5,))

    assert "100%%" in sql
    assert sql == "r.status = '100%%' AND r.id = %s"
    assert params == (5,)


def test_render_pyformat_style_still_doubles_percent_literals() -> None:
    dialect = generic_ansi("pyformat")
    sql, params = dialect.render("r.status = '100%' AND r.id = ?", (5,))

    assert "100%%" in sql
    assert sql == "r.status = '100%%' AND r.id = %(p0)s"
    assert params == {"p0": 5}


def test_postgresql_array_brackets_do_not_hide_placeholders() -> None:
    sql, params = POSTGRESQL.render("owner_id = ANY(ARRAY[?, ?]) AND id = ?", (1, 2, 3))

    assert sql == "owner_id = ANY(ARRAY[%s, %s]) AND id = %s"
    assert params == (1, 2, 3)


@pytest.mark.parametrize("literal", ["$$literal ? text$$", "$body$literal ? text$body$"])
def test_postgresql_dollar_quoted_question_marks_are_not_placeholders(literal: str) -> None:
    sql, params = POSTGRESQL.render(f"SELECT {literal}, ?", (7,))
    assert sql == f"SELECT {literal}, %s"
    assert params == (7,)


@pytest.mark.parametrize("identifier", ["field$tag$value", "field$$value"])
def test_postgresql_dollar_signs_inside_identifiers_do_not_open_quotes(identifier: str) -> None:
    sql, params = POSTGRESQL.render(f"{identifier} = ?", (7,))

    assert sql == f"{identifier} = %s"
    assert params == (7,)


def test_standard_string_ending_in_backslash_keeps_the_real_placeholder() -> None:
    source = "SELECT 'ends\\', ?, '?'"

    sql, params = POSTGRESQL.render(source, (7,))

    assert sql == "SELECT 'ends\\', %s, '?'"
    assert params == (7,)


def test_sqlite_standard_string_ending_in_backslash_is_valid() -> None:
    source = "SELECT 'ends\\', ?"

    sql, params = SQLITE.render(source, (7,))

    assert sql == source
    with closing(sqlite3.connect(":memory:")) as conn:
        assert conn.execute(sql, params).fetchone() == ("ends\\", 7)


def test_postgresql_nested_block_comment_hides_question_marks() -> None:
    source = "SELECT ? /* outer /* ignored ? */ still ignored ? */"

    sql, params = POSTGRESQL.render(source, (7,))

    assert sql == "SELECT %s /* outer /* ignored ? */ still ignored ? */"
    assert params == (7,)


def test_doubled_question_mark_renders_as_a_literal_operator() -> None:
    sql, params = POSTGRESQL.render(
        "SELECT * FROM records WHERE payload ?? ? AND record_id = ?",
        ("key", 7),
    )

    assert sql == "SELECT * FROM records WHERE payload ? %s AND record_id = %s"
    assert params == ("key", 7)


@pytest.mark.parametrize("operator", ["?|", "?&"])
def test_postgresql_compound_question_operators_are_not_placeholders(operator: str) -> None:
    sql, params = POSTGRESQL.render(
        f"SELECT * FROM records WHERE payload {operator} ARRAY[?]",
        ("key",),
    )

    assert sql == f"SELECT * FROM records WHERE payload {operator} ARRAY[%s]"
    assert params == ("key",)


def test_mysql_double_minus_without_whitespace_is_not_a_comment() -> None:
    sql, params = MYSQL.render("SELECT 4--2, ?", (7,))
    assert sql == "SELECT 4--2, %s"
    assert params == (7,)


def test_mysql_double_minus_with_whitespace_starts_a_comment() -> None:
    sql, params = MYSQL.render("SELECT 4-- comment ?\n, ?", (7,))
    assert sql == "SELECT 4-- comment ?\n, %s"
    assert params == (7,)


def test_render_named_gives_colon_p_dict() -> None:
    dialect = generic_ansi("named")
    sql, params = dialect.render("a = ? AND b = ?", (1, 2))
    assert sql == "a = :p0 AND b = :p1"
    assert params == {"p0": 1, "p1": 2}


def test_render_numeric_gives_colon_index_tuple() -> None:
    dialect = generic_ansi("numeric")
    sql, params = dialect.render("a = ? AND b = ?", (1, 2))
    assert sql == "a = :1 AND b = :2"
    assert params == (1, 2)


def test_render_raises_on_placeholder_param_count_mismatch() -> None:
    with pytest.raises(RedactionDriftError):
        SQLITE.render("a = ? AND b = ?", (1,))


# ---------------------------------------------------------------------------
# dialect_for()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("postgres", POSTGRESQL),
        ("cockroachdb", POSTGRESQL),
        ("mariadb", MYSQL),
        ("tidb", TIDB),
        ("sqlserver", MSSQL),
    ],
)
def test_dialect_for_resolves_aliases(name: str, expected: Dialect) -> None:
    assert dialect_for(name) is expected


def test_redshift_keeps_its_own_dialect_name() -> None:
    dialect = dialect_for("redshift")
    assert dialect.name == "redshift"
    assert dialect.paramstyle == POSTGRESQL.paramstyle
    assert dialect.quote_open == POSTGRESQL.quote_open


def test_dialect_for_unknown_name_raises() -> None:
    with pytest.raises(RedactionDriftError):
        dialect_for("not-a-real-dialect")


def test_dialect_for_sqlite_connection_auto_detects() -> None:
    conn = sqlite3.connect(":memory:")
    try:
        assert dialect_for(conn) is SQLITE
    finally:
        conn.close()


def test_dialect_for_dialect_instance_passes_through() -> None:
    assert dialect_for(MYSQL) is MYSQL


def _fake_connection(module_name: str) -> Any:
    return type("Connection", (), {"__module__": module_name})()


def test_dialect_for_pymssql_uses_pyformat_not_qmark() -> None:
    """pymssql is SQL Server but binds %s / %(name)s and rejects ?."""
    dialect = dialect_for(_fake_connection("pymssql"))
    assert dialect.name == "mssql"
    assert dialect.paramstyle == "pyformat"
    assert dialect.paramstyle != "qmark"  # pymssql rejects ?


def test_dialect_for_mariadb_uses_qmark() -> None:
    """MariaDB Connector/Python defaults to qmark, unlike other MySQL drivers."""
    dialect = dialect_for(_fake_connection("mariadb"))
    assert dialect.paramstyle == "qmark"  # MariaDB Connector/Python default
    assert dialect.quote_identifier("col") == "`col`"  # only the paramstyle changed


def test_dialect_for_pyodbc_still_qmark() -> None:
    """pyodbc is untouched, so the pymssql fix is targeted."""
    assert dialect_for(_fake_connection("pyodbc")).paramstyle == "qmark"


# ---------------------------------------------------------------------------
# generic_ansi()
# ---------------------------------------------------------------------------


def test_generic_ansi_returns_dialect_with_requested_paramstyle() -> None:
    dialect = generic_ansi("pyformat")
    assert isinstance(dialect, Dialect)
    assert dialect.paramstyle == "pyformat"


def test_generic_ansi_invalid_paramstyle_raises() -> None:
    with pytest.raises(RedactionDriftError):
        generic_ansi("not-a-paramstyle")


# ---------------------------------------------------------------------------
# Oracle specifics
# ---------------------------------------------------------------------------


def test_oracle_has_dummy_from_and_named_paramstyle() -> None:
    assert ORACLE.dummy_from == " FROM dual"
    assert ORACLE.paramstyle == "named"


def test_mysql_has_dummy_from() -> None:
    # MySQL before 8.0.19 and every MariaDB reject a table-less WHERE.
    assert MYSQL.dummy_from == " FROM DUAL"


def test_oracle_upper_folds_identifiers_by_default() -> None:
    # Unquoted Oracle DDL stores names uppercase, so quoting the mapping's
    # lowercase spelling verbatim would miss the table (ORA-00942).
    assert ORACLE.quote_identifier("span_members") == '"SPAN_MEMBERS"'
    assert ORACLE.qualified_column("r", "record_id") == '"R"."RECORD_ID"'
    assert ORACLE.namespace_prefix("span_layer") == '"SPAN_LAYER".'


def test_oracle_preserve_escape_hatch_for_quoted_lowercase_schemas() -> None:
    preserve = dataclasses.replace(ORACLE, identifier_case="preserve")
    assert preserve.quote_identifier("span_members") == '"span_members"'


def test_non_oracle_dialects_preserve_identifier_case() -> None:
    for dialect in (SQLITE, POSTGRESQL, MYSQL, MSSQL, GENERIC_ANSI):
        assert dialect.identifier_case == "preserve"
        assert "Span_Members" in dialect.quote_identifier("Span_Members")


def test_identifier_case_folding_runs_after_validation() -> None:
    with pytest.raises(RedactionDriftError, match="unsafe"):
        ORACLE.quote_identifier(EVIL_IDENTIFIER)


# ---------------------------------------------------------------------------
# Field validation
# ---------------------------------------------------------------------------


def test_identifier_case_is_validated() -> None:
    with pytest.raises(RedactionDriftError, match="identifier_case"):
        Dialect(name="x", identifier_case="title")


def test_max_statement_params_is_validated() -> None:
    with pytest.raises(RedactionDriftError, match="max_statement_params"):
        Dialect(name="x", max_statement_params=0)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("name", "x;drop"),
        ("quote_open", '"; DROP TABLE records; --'),
        ("quote_close", '"; DROP TABLE records; --'),
        ("dummy_from", " FROM dual; DROP TABLE records"),
        ("current_schema_expr", "current_schema(); DROP TABLE records"),
        ("introspection", "sqlite; DROP TABLE records"),
    ],
)
def test_dialect_rejects_unsafe_sql_fragments(field: str, value: str) -> None:
    with pytest.raises(RedactionDriftError):
        Dialect(**{"name": "safe", field: value})


def test_builtin_statement_budgets_match_engine_limits() -> None:
    assert MSSQL.max_statement_params == 2000  # engine caps at ~2100
    assert SQLITE.max_statement_params == 32000
    assert GENERIC_ANSI.max_statement_params == 2000  # conservative fallback


def test_render_refuses_a_combined_predicate_over_the_statement_budget() -> None:
    tiny = dataclasses.replace(SQLITE, max_in_params=2, max_statement_params=2)
    predicate = combine_predicates(
        SqlPredicate('"r"."kind" = ?', ("a",)),
        SqlPredicate('"r"."state" IN (?, ?)', ("b", "c")),
    )

    with pytest.raises(RedactionDriftError, match="per-statement budget"):
        predicate.render(tiny)


# ---------------------------------------------------------------------------
# Introspection schema scoping (current_schema_expr)
# ---------------------------------------------------------------------------


class RecordingConnection:
    """Minimal PEP 249 stand-in that records executed SQL and returns no rows."""

    def __init__(self) -> None:
        self.executed: list[tuple[str, Any]] = []

    def cursor(self) -> Any:
        conn = self

        class _Result:
            def execute(self, sql: str, params: Any = ()) -> None:
                conn.executed.append((sql, params))

            def fetchone(self) -> None:
                return None

            def fetchall(self) -> list:
                return []

            def close(self) -> None:
                pass

        return _Result()


class EngineConnection:
    def __init__(self, engine: str | None) -> None:
        self.engine = engine
        self.executed: list[tuple[str, Any]] = []

    def cursor(self) -> Any:
        engine = self.engine
        conn = self

        class _Result:
            def execute(self, sql: str, params: Any = ()) -> None:
                conn.executed.append((sql, params))

            def fetchone(self) -> tuple[str] | None:
                return None if engine is None else (engine,)

            def close(self) -> None:
                pass

        return _Result()


def test_unqualified_information_schema_lookup_scopes_to_current_schema() -> None:
    conn = RecordingConnection()
    table_exists(conn, "records", dialect=POSTGRESQL)
    sql, params = conn.executed[0]
    assert "table_schema = current_schema()" in sql
    assert params == ("records",)

    conn = RecordingConnection()
    table_columns(conn, "records", dialect=MYSQL)
    sql, _ = conn.executed[0]
    assert "table_schema = DATABASE()" in sql
    assert "BINARY" not in sql


def test_explicit_namespace_overrides_current_schema_scoping() -> None:
    conn = RecordingConnection()
    table_exists(conn, "records", dialect=POSTGRESQL, namespace="span_layer")
    sql, params = conn.executed[0]
    assert "current_schema()" not in sql
    assert "table_schema = %s" in sql
    assert params == ("records", "span_layer")


def test_mssql_database_schema_namespace_uses_cross_database_introspection() -> None:
    conn = RecordingConnection()
    table_exists(conn, "records", dialect=MSSQL, namespace="span_db.guard_schema")
    sql, params = conn.executed[0]
    assert "[span_db].information_schema.tables" in sql
    assert params == ("records", "guard_schema")
    assert MSSQL.namespace_prefix("span_db.guard_schema") == "[span_db].[guard_schema]."


def test_sqlite_introspection_is_unchanged_by_schema_scoping() -> None:
    conn = RecordingConnection()
    table_exists(conn, "records", dialect=SQLITE)
    sql, _ = conn.executed[0]
    assert "sqlite_master" in sql
    assert "table_schema" not in sql


def test_information_schema_table_names_match_quoted_spelling() -> None:
    conn = RecordingConnection()
    table_exists(conn, "MixedCase", dialect=POSTGRESQL)
    sql, params = conn.executed[0]
    assert "table_name = %s" in sql
    assert "lower(table_name)" not in sql
    assert params == ("MixedCase",)


def test_mysql_catalog_lookup_follows_server_identifier_case_rules() -> None:
    conn = RecordingConnection()
    table_exists(conn, "MixedCase", dialect=MYSQL, namespace="Application")
    sql, params = conn.executed[0]

    assert "table_name = %s" in sql
    assert "table_schema = %s" in sql
    assert "BINARY" not in sql
    assert params == ("MixedCase", "Application")


def test_information_schema_column_names_match_quoted_spelling() -> None:
    class ColumnConnection(RecordingConnection):
        def cursor(self) -> Any:
            conn = self

            class _Result:
                def execute(self, sql: str, params: Any = ()) -> None:
                    conn.executed.append((sql, params))

                def fetchall(self) -> list[tuple[str]]:
                    return [("Record_ID",)]

                def close(self) -> None:
                    pass

            return _Result()

    columns = table_columns(ColumnConnection(), "records", dialect=POSTGRESQL)
    assert columns == {"Record_ID"}


def test_oracle_unqualified_introspection_scopes_to_current_schema() -> None:
    conn = RecordingConnection()
    table_exists(conn, "records", dialect=ORACLE)
    sql, params = conn.executed[0]
    assert "owner = SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA')" in sql
    assert "upper(table_name)" not in sql
    assert params == {"p0": "RECORDS"}


def test_mysql_snapshot_tables_must_use_innodb() -> None:
    conn = EngineConnection("InnoDB")
    _assert_mysql_innodb_tables(conn, [(None, "records")], dialect=MYSQL)
    assert "BINARY" not in conn.executed[0][0]
    with pytest.raises(RedactionDriftError, match="must use InnoDB"):
        _assert_mysql_innodb_tables(EngineConnection("MyISAM"), [(None, "records")], dialect=MYSQL)


# ---------------------------------------------------------------------------
# End-to-end golden SQL
# ---------------------------------------------------------------------------


def test_combined_low_level_predicate_mysql_golden_sql() -> None:
    mapping = SchemaMapping()
    predicate = combine_predicates(
        SqlPredicate(flag_predicate("r", mapping=mapping, dialect=MYSQL)),
        not_in_span_predicate("r", [1, 2], mapping=mapping, dialect=MYSQL),
    )

    assert "`r`.`sensitive`" in predicate.sql
    assert "`r`.`record_id`" in predicate.sql

    sql, params = predicate.render(MYSQL)
    assert "%s" in sql
    assert "?" not in sql
    assert params == (1, 2)
