"""SQL predicate behavior on the SQLite reference engine.

Covers the serve-path chokepoint: predicate exclusion, identifier
validation, search-index protection, id filtering, blur inclusion, version
scoping, and counts-only status.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import pytest

from jaenys import RedactionDriftError, SchemaMapping
from jaenys.sql import (
    SqlPredicate,
    filter_visible_ids,
    guard_for_connection,
    is_record_visible,
    not_in_span_predicate,
    normal_record_predicate,
    sql_read_snapshot,
    sqlite,
    status as sql_status,
)
from jaenys.sql.dialects import GENERIC_ANSI, MSSQL, MYSQL, ORACLE, POSTGRESQL, SQLITE
from jaenys.sql.guard import _relation_is_in_sql_code
from tests.conftest import build_primary_db, create_mirror_table, create_span_member_table


def query_ids(predicate) -> list[int]:
    rows = predicate.fetchall(
        "SELECT r.record_id FROM {primary} r WHERE {predicate} ORDER BY r.record_id"
    )
    return [row[0] for row in rows]


@pytest.mark.parametrize(
    ("query", "dialect"),
    [
        ("SELECT * FROM ONLY records", POSTGRESQL),
        ("SELECT * FROM [database].[schema].[records]", MSSQL),
        ("SELECT * FROM other_rows o, records r", POSTGRESQL),
        ("SELECT * FROM other_rows o, (records) r", POSTGRESQL),
        ("SELECT * FROM (records)", POSTGRESQL),
        ("SELECT * FROM 'records'", SQLITE),
        ("SELECT * FROM other_schema /* gap */ . records", POSTGRESQL),
        ("UPDATE records SET sensitive = 0", POSTGRESQL),
        ("SELECT * FROM other_rows o STRAIGHT_JOIN records r", MYSQL),
        ("SELECT * FROM other_rows o JOIN q ON 1 = 1, records r", SQLITE),
        ("SELECT * FROM other_rows o LEFT JOIN q ON (o.a = q.a), records r", POSTGRESQL),
        ("SELECT * FROM other_rows o JOIN q ON o.a IN (1, 2), records r", MYSQL),
        # SQL Server reads a table source after APPLY, and names DELETE and
        # MERGE targets without FROM or INTO, optionally after TOP (n).
        ("SELECT * FROM other_rows o CROSS APPLY records r", MSSQL),
        ("SELECT * FROM other_rows o OUTER APPLY records r", MSSQL),
        ("SELECT * FROM other_rows o CROSS APPLY (SELECT 1 AS x) y, records r", MSSQL),
        (
            "MERGE records AS t USING other_rows AS s ON t.a = s.a "
            "WHEN MATCHED THEN UPDATE SET t.a = t.a OUTPUT inserted.*;",
            MSSQL,
        ),
        ("DELETE records OUTPUT deleted.* WHERE 1 = 1", MSSQL),
        ("DELETE TOP (5) PERCENT records OUTPUT deleted.*", MSSQL),
        ("UPDATE TOP (5) records SET a = a OUTPUT inserted.*", MSSQL),
        ("DELETE other_rows, records FROM other_rows JOIN q ON 1 = 1", MYSQL),
        ("HANDLER records READ FIRST", MYSQL),
        # A quote that one reading pairs differently from the engine must not
        # hide the code after it.
        ("SELECT a FROM other_rows -- it's\nJOIN records r ON 1 = 1 WHERE b = 'x'", SQLITE),
        ("SELECT [it's] FROM other_rows JOIN records r ON 1 = 1 WHERE b = 'x'", SQLITE),
        ("SELECT a FROM other_rows /* it's */ JOIN records r ON 1 = 1 WHERE b = 'x'", MSSQL),
        ("SELECT $$it's$$ FROM other_rows JOIN records r ON 1 = 1 WHERE b = 'x'", POSTGRESQL),
        ("SELECT a FROM other_rows WHERE a = ANY(ARRAY[(SELECT id FROM records)])", POSTGRESQL),
        ("SELECT a FROM other_rows -- c\rJOIN records r ON 1 = 1", POSTGRESQL),
        # standard_conforming_strings = off makes the backslash escape the quote.
        (r"SELECT a FROM other_rows WHERE b = 'x\' , ' FROM records -- '", POSTGRESQL),
        # NO_BACKSLASH_ESCAPES ends the string at the backslash.
        (
            r"SELECT a FROM other_rows WHERE b = 'x\' AND a IN (SELECT id FROM records) "
            "AND c = 'z'",
            MYSQL,
        ),
        (
            r"SELECT a FROM other_rows WHERE b = 'x\' AND a IN (SELECT id FROM records) "
            "AND c = 'z'",
            GENERIC_ANSI,
        ),
        # An empty qualifier means the default schema, and MySQL accepts a
        # leading dot.
        ("SELECT * FROM archive..records r", MSSQL),
        ("SELECT * FROM server.archive..records r", MSSQL),
        ("SELECT * FROM .records r", MYSQL),
        # A column or an alias named like a clause keyword does not end the
        # relation list.
        ("SELECT * FROM a JOIN b ON a.offset = b.offset, records r", SQLITE),
        ('SELECT * FROM a JOIN b ON a."order" = b."order", records r', POSTGRESQL),
        ("SELECT * FROM a JOIN b ON a.[group] = b.[group], records r", MSSQL),
        ("SELECT * FROM a AS offset, records r", SQLITE),
        ("SELECT * FROM a fetch, records r", SQLITE),
        ('SELECT * FROM a AS "where", records r', SQLITE),
        ("SELECT * FROM a set, records r", POSTGRESQL),
        ("SELECT * FROM a limit, records r", MSSQL),
        ("SELECT * FROM a USE INDEX FOR ORDER BY (i), records r", MYSQL),
        # SQLite takes a bare table name after IN and compares whole rows.
        ("SELECT (1, 0) IN records", SQLITE),
        ("SELECT a FROM other_rows WHERE (a, b) NOT IN main.records", SQLITE),
        # The dot of a number after the name is not a qualifier.
        ("SELECT (1, 0) IN records + 1.5 AS a FROM other_rows", SQLITE),
        ("SELECT (1, 0) IN records + .5 AS a FROM other_rows", SQLITE),
        # The ODBC outer join escape wraps the first table of the join.
        ("SELECT * FROM {OJ records r LEFT OUTER JOIN q ON r.a = q.a}", MYSQL),
        ("SELECT * FROM q, { oj records r LEFT OUTER JOIN q ON r.a = q.a }", MSSQL),
        ("SELECT * FROM {OJ (q, records r) LEFT OUTER JOIN p ON r.a = p.a}", MYSQL),
        # A number or MySQL's \N ends where the next keyword starts.
        ("SELECT 1e0FROM records", MYSQL),
        ("SELECT 1.5e+3FROM records", MSSQL),
        ("SELECT 1.eFROM records", MSSQL),
        (r"SELECT \NFROM records", MYSQL),
    ],
)
def test_direct_relation_detection_handles_dialect_qualifiers(query, dialect) -> None:
    assert _relation_is_in_sql_code(query, "records", dialect)


@pytest.mark.parametrize(
    ("query", "dialect"),
    [
        ("SELECT a FROM other_rows WHERE tags = ARRAY[1, 2]", POSTGRESQL),
        ("SELECT TOP (5) records FROM other_rows", MSSQL),
        ("SELECT a FROM #records", MSSQL),
        (";WITH records AS (SELECT 1 AS a) SELECT a FROM records", MSSQL),
        ("SELECT a FROM other_rows -- it's records\nWHERE b = 'x'", SQLITE),
        ("SELECT 'it''s', a FROM other_rows WHERE b = 'FROM records'", SQLITE),
        (r"SELECT a FROM other_rows WHERE b = E'x\' FROM records'", POSTGRESQL),
        ("SELECT * FROM (SELECT a, records FROM other_rows) x", SQLITE),
        ("SELECT a FROM q EXCEPT SELECT a, records FROM other_rows", SQLITE),
        ("SELECT a FROM other_rows ORDER BY a, records LIMIT 5 OFFSET 2", SQLITE),
        ("SELECT a FROM other_rows GROUP BY a, records", POSTGRESQL),
        ("SELECT a FROM other_rows WHERE a IN (records, 2)", SQLITE),
        ("SELECT position('x' IN records) FROM other_rows", POSTGRESQL),
    ],
)
def test_direct_relation_detection_allows_names_outside_relation_positions(
    query: str, dialect
) -> None:
    assert not _relation_is_in_sql_code(query, "records", dialect)


@pytest.mark.parametrize(
    "query",
    [
        "SELECT count(*) AS records FROM {primary} r WHERE {predicate}",
        "SELECT r.records FROM {primary} r WHERE {predicate}",
        "SELECT records + 1 FROM {primary} r WHERE {predicate}",
        "SELECT * FROM records.other_rows",
        "SELECT * FROM json_each(value, records)",
        "SELECT * FROM other_rows o JOIN q ON q.a IN (1, records)",
    ],
)
def test_direct_relation_detection_ignores_nonrelation_identifiers(query: str) -> None:
    assert not _relation_is_in_sql_code(query, "records", POSTGRESQL)


@pytest.mark.parametrize(
    ("cte_name", "relation_name", "mapped_name", "dialect"),
    [
        ('"Records"', '"records"', "records", POSTGRESQL),
        ('"records"', '"Records"', "Records", POSTGRESQL),
        ('"records"', '"RECORDS"', "records", ORACLE),
        ('"Records"', '"records"', "records", GENERIC_ANSI),
        ("`Records`", "`records`", "records", MYSQL),
        ("[Records]", "[records]", "records", MSSQL),
        # Engines fold only ASCII letters here, so a CTE spelled with a long s
        # or a Kelvin sign is a different name from the mapped table.
        ('"record\u017f"', "records", "records", SQLITE),
        ("record\u017f", "records", "records", GENERIC_ANSI),
        ("boo\u212as", "books", "books", POSTGRESQL),
    ],
)
def test_case_distinct_quoted_cte_does_not_hide_mapped_relation(
    cte_name: str,
    relation_name: str,
    mapped_name: str,
    dialect,
) -> None:
    query = (
        f"WITH {cte_name} AS (SELECT 1) SELECT * FROM guarded_rows CROSS JOIN {relation_name} raw"
    )

    assert _relation_is_in_sql_code(query, mapped_name, dialect)


@pytest.mark.parametrize(
    ("cte_name", "relation_name", "mapped_name", "dialect"),
    [
        ('"records"', '"records"', "records", POSTGRESQL),
        ("RECORDS", '"records"', "records", POSTGRESQL),
        ('"RECORDS"', '"RECORDS"', "records", ORACLE),
        ('"records"', '"records"', "records", GENERIC_ANSI),
        ("`records`", "`records`", "records", MYSQL),
        ("[records]", "[records]", "records", MSSQL),
    ],
)
def test_same_identifier_cte_hides_mapped_relation(
    cte_name: str,
    relation_name: str,
    mapped_name: str,
    dialect,
) -> None:
    query = (
        f"WITH {cte_name} AS (SELECT 1) SELECT * FROM guarded_rows CROSS JOIN {relation_name} raw"
    )

    assert not _relation_is_in_sql_code(query, mapped_name, dialect)


@pytest.mark.parametrize(
    ("query", "dialect"),
    [
        ('SELECT * FROM U&"r\\0065cords"', POSTGRESQL),
        ("SELECT * FROM /*! records */", MYSQL),
        ("SELECT * FROM /*!80000 records */", MYSQL),
        ("SELECT * FROM /*M! records */", MYSQL),
        ("SELECT * FROM /*m!100000 records */", MYSQL),
    ],
)
def test_direct_relation_detection_refuses_unsupported_dialect_syntax(
    query: str,
    dialect,
) -> None:
    with pytest.raises(RedactionDriftError) as raised:
        _relation_is_in_sql_code(query, "records", dialect)

    assert raised.value.code == "guarded_sql_syntax_unsupported"


@pytest.mark.parametrize(
    ("query", "dialect"),
    [
        ("SELECT 'U&\"records\"' FROM other_rows", POSTGRESQL),
        ("SELECT '/*! records */' FROM other_rows", MYSQL),
        ("SELECT '/*M! records */' FROM other_rows", MYSQL),
        ("SELECT 1 /* /*! records */ FROM ignored */ FROM other_rows", MYSQL),
    ],
)
def test_unsupported_dialect_syntax_inside_literals_and_comments_is_ignored(
    query: str,
    dialect,
) -> None:
    assert not _relation_is_in_sql_code(query, "records", dialect)


def test_attached_predicate_excludes_flags_and_span_ids(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1, 0, 0])
    create_span_member_table(span, [ids[2]])
    create_mirror_table(span, flagged_ids=[ids[1]], span_ids=[ids[2]])

    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            predicate = guard.predicate("r")
            assert query_ids(predicate) == [ids[0], ids[3]]


def test_guarded_primary_stays_filtered_when_outer_predicate_is_weakened(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1, 0])
    create_span_member_table(span, [ids[2]])
    create_mirror_table(span, flagged_ids=[ids[1]], span_ids=[ids[2]])

    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            predicate = guard.predicate("r")
            rows = predicate.fetchall(
                "SELECT r.record_id FROM {primary} r "
                "WHERE 1 = 1 OR ({predicate}) ORDER BY r.record_id"
            )

    assert rows == [(ids[0],)]


def test_guarded_query_slots_inside_literals_refuse(store_pair: tuple[Path, Path]) -> None:
    primary, span = store_pair
    build_primary_db(primary, [0])
    create_span_member_table(span, [])
    create_mirror_table(span)

    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            predicate = guard.predicate("r")
            with pytest.raises(RedactionDriftError, match="literal or comment"):
                predicate.fetchall("SELECT '{primary}' FROM records r WHERE {predicate}")


def test_guarded_query_refuses_a_second_raw_primary_reference(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    build_primary_db(primary, [0, 1])
    create_span_member_table(span, [])
    create_mirror_table(span, flagged_ids=[2])

    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            predicate = guard.predicate("r")
            with pytest.raises(RedactionDriftError, match="only through"):
                predicate.fetchall(
                    "SELECT raw.record_id FROM {primary} r "
                    "JOIN records raw ON 1 = 1 WHERE {predicate}"
                )


def test_guarded_query_allows_primary_name_as_an_implicit_alias(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1, 0])
    create_span_member_table(span, [ids[2]])
    create_mirror_table(span, flagged_ids=[ids[1]], span_ids=[ids[2]])

    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            predicate = guard.predicate("records")
            rows = predicate.fetchall(
                "SELECT records.record_id FROM {primary} records "
                "WHERE {predicate} ORDER BY records.record_id"
            )

    assert rows == [(ids[0],)]


def test_guarded_query_allows_a_top_level_cte_named_for_the_primary_table(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1, 0])
    create_span_member_table(span, [ids[2]])
    create_mirror_table(span, flagged_ids=[ids[1]], span_ids=[ids[2]])

    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            predicate = guard.predicate("r")
            rows = predicate.fetchall(
                "WITH records AS (SELECT * FROM {primary}) "
                "SELECT r.record_id FROM records AS r "
                "WHERE {predicate} ORDER BY r.record_id"
            )

    assert rows == [(ids[0],)]


def test_guarded_query_allows_a_nested_cte_named_for_the_primary_table(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1, 0])
    create_span_member_table(span, [ids[2]])
    create_mirror_table(span, flagged_ids=[ids[1]], span_ids=[ids[2]])

    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            predicate = guard.predicate("r")
            rows = predicate.fetchall(
                "SELECT r.record_id FROM ("
                "WITH records AS (SELECT * FROM {primary}) "
                "SELECT * FROM records"
                ") r WHERE {predicate} ORDER BY r.record_id"
            )

    assert rows == [(ids[0],)]


def test_guarded_query_refuses_a_raw_primary_reference_inside_a_nested_cte(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    build_primary_db(primary, [0, 1])
    create_span_member_table(span, [])
    create_mirror_table(span, flagged_ids=[2])

    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            predicate = guard.predicate("safe")
            with pytest.raises(RedactionDriftError, match="only through"):
                predicate.fetchall(
                    "SELECT safe.record_id FROM {primary} safe JOIN ("
                    "WITH records AS (SELECT * FROM records) "
                    "SELECT * FROM records"
                    ") nested ON 1 = 1 WHERE {predicate}"
                )


def test_guarded_query_nested_cte_shadow_ends_at_the_query_block(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    build_primary_db(primary, [0, 1])
    create_span_member_table(span, [])
    create_mirror_table(span, flagged_ids=[2])

    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            predicate = guard.predicate("safe")
            with pytest.raises(RedactionDriftError, match="only through"):
                predicate.fetchall(
                    "SELECT safe.record_id FROM ("
                    "WITH records AS (SELECT * FROM {primary}) "
                    "SELECT * FROM records"
                    ") safe JOIN records raw ON 1 = 1 WHERE {predicate}"
                )


def test_guarded_query_still_refuses_a_raw_primary_reference_inside_a_cte(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    build_primary_db(primary, [0, 1])
    create_span_member_table(span, [])
    create_mirror_table(span, flagged_ids=[2])

    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            predicate = guard.predicate("r")
            with pytest.raises(RedactionDriftError, match="only through"):
                predicate.fetchall(
                    "WITH records AS (SELECT * FROM records) "
                    "SELECT r.record_id FROM {primary} AS r WHERE {predicate}"
                )


def test_guarded_query_still_refuses_a_qualified_primary_after_a_shadowing_cte(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    build_primary_db(primary, [0, 1])
    create_span_member_table(span, [])
    create_mirror_table(span, flagged_ids=[2])

    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            predicate = guard.predicate("r")
            with pytest.raises(RedactionDriftError, match="only through"):
                predicate.fetchall(
                    "WITH records AS (SELECT * FROM {primary}) "
                    "SELECT raw.record_id FROM records AS r "
                    "JOIN main.records AS raw ON 1 = 1 WHERE {predicate}"
                )


def test_guarded_query_cte_shadow_ends_at_the_statement_boundary(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    build_primary_db(primary, [0, 1])
    create_span_member_table(span, [])
    create_mirror_table(span, flagged_ids=[2])

    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            predicate = guard.predicate("r")
            with pytest.raises(RedactionDriftError, match="only through"):
                predicate.fetchall(
                    "WITH records AS (SELECT * FROM {primary}) "
                    "SELECT r.record_id FROM records AS r WHERE {predicate}; "
                    "SELECT record_id FROM records"
                )


def test_guarded_query_refuses_a_single_quoted_sqlite_relation(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    build_primary_db(primary, [0, 1])
    create_span_member_table(span, [])
    create_mirror_table(span, flagged_ids=[2])
    with closing(sqlite3.connect(primary)) as raw:
        assert raw.execute("SELECT COUNT(*) FROM 'records'").fetchone() == (2,)

    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            predicate = guard.predicate("r")
            with pytest.raises(RedactionDriftError, match="only through"):
                predicate.fetchall(
                    "SELECT raw.record_id FROM {primary} r "
                    "JOIN 'records' raw ON 1 = 1 WHERE {predicate}"
                )


@pytest.mark.parametrize(
    "query",
    [
        "SELECT DISTINCT raw.record_id FROM {primary} r JOIN a ON 1 = 1 "
        "JOIN b ON a.offset = b.offset, records raw WHERE {predicate}",
        "SELECT DISTINCT raw.record_id FROM {primary} r JOIN a AS offset, records raw "
        "WHERE {predicate}",
        'SELECT DISTINCT raw.record_id FROM {primary} r JOIN a AS "set", records raw '
        "WHERE {predicate}",
        'WITH "record\u017f" AS (SELECT 1) SELECT DISTINCT raw.record_id '
        "FROM {primary} r JOIN records raw WHERE {predicate}",
        "SELECT (3, 'agent_a', '2024-01-01 10:03:00', 'synthetic ticket line 3', 0) "
        "IN records FROM {primary} r WHERE {predicate}",
    ],
)
def test_guarded_query_refuses_a_raw_table_sqlite_would_read(
    store_pair: tuple[Path, Path], query: str
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1, 0, 0])
    create_span_member_table(span, [ids[2]])
    create_mirror_table(span, flagged_ids=[ids[1]], span_ids=[ids[2]])
    with closing(sqlite3.connect(primary)) as raw:
        raw.executescript(
            "CREATE TABLE a (offset INTEGER); INSERT INTO a VALUES (1);"
            "CREATE TABLE b (offset INTEGER); INSERT INTO b VALUES (1);"
        )

    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            with pytest.raises(RedactionDriftError, match="only through"):
                rows = guard.predicate("r").fetchall(query)
                pytest.fail(f"served {rows}")


def test_guarded_query_refuses_a_commented_second_primary_reference(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    build_primary_db(primary, [0, 1])
    create_span_member_table(span, [])
    create_mirror_table(span, flagged_ids=[2])

    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            predicate = guard.predicate("r")
            with pytest.raises(RedactionDriftError, match="only through"):
                predicate.fetchall(
                    "SELECT raw.record_id FROM {primary} r "
                    "CROSS JOIN /* direct reference */ records raw "
                    "WHERE {predicate}"
                )


def test_guarded_query_allows_primary_name_inside_a_comment(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0])
    create_span_member_table(span, [])
    create_mirror_table(span)

    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            predicate = guard.predicate("r")
            rows = predicate.fetchall(
                "SELECT r.record_id FROM {primary} r "
                "/* records is only mentioned here */ WHERE {predicate}"
            )

    assert rows == [(ids[0],)]


def test_guarded_query_allows_primary_name_inside_a_literal(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0])
    create_span_member_table(span, [])
    create_mirror_table(span)

    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            predicate = guard.predicate("r")
            rows = predicate.fetchall(
                "SELECT 'records', r.record_id FROM {primary} r WHERE {predicate}"
            )

    assert rows == [("records", ids[0])]


def test_guarded_query_keeps_parameters_before_primary_in_order(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1])
    create_span_member_table(span, [])
    create_mirror_table(span, flagged_ids=[ids[1]])

    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            predicate = guard.predicate("r")
            rows = predicate.fetchall(
                "SELECT ? AS marker, r.record_id FROM {primary} r WHERE {predicate}",
                params_before=("kept",),
            )

    assert rows == [("kept", ids[0])]


def test_guarded_query_refuses_a_reference_hidden_behind_a_quote_in_a_comment(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1, 0])
    create_span_member_table(span, [ids[2]])
    create_mirror_table(span, flagged_ids=[ids[1]], span_ids=[ids[2]])

    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            predicate = guard.predicate("r")
            # The apostrophe once opened a string for the check, which then
            # skipped the raw JOIN that SQLite still runs after the comment.
            with pytest.raises(RedactionDriftError, match="only through"):
                predicate.fetchall(
                    "SELECT raw.record_id FROM {primary} r -- it's\n"
                    "JOIN records raw ON 1 = 1 WHERE {predicate} AND raw.body <> 'z'"
                )


def test_guarded_query_refuses_a_combined_fragment_that_reads_the_primary_table(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1, 0])
    create_span_member_table(span, [ids[2]])
    create_mirror_table(span, flagged_ids=[ids[1]], span_ids=[ids[2]])
    hidden_row = SqlPredicate(
        "EXISTS (SELECT 1 FROM records x WHERE x.record_id = ? AND x.body LIKE ?)",
        (ids[2], "%line%"),
    )

    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            predicate = guard.predicate("r").and_(hidden_row)
            with pytest.raises(RedactionDriftError, match="only through"):
                predicate.fetchall("SELECT r.record_id FROM {primary} r WHERE {predicate}")


def test_guarded_query_refuses_a_second_statement(store_pair: tuple[Path, Path]) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1])
    create_span_member_table(span, [])
    create_mirror_table(span, flagged_ids=[ids[1]])

    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            predicate = guard.predicate("r")
            with pytest.raises(RedactionDriftError) as caught:
                predicate.fetchall(
                    "SELECT r.record_id FROM {primary} r WHERE {predicate}; SELECT 1"
                )
            assert caught.value.code == "guarded_sql_multiple_statements"
            rows = predicate.fetchall("SELECT r.record_id FROM {primary} r WHERE {predicate};")

    assert rows == [(ids[0],)]


def test_direct_relation_check_stays_linear_for_long_queries() -> None:
    long_query = "SELECT r.id FROM guarded_rows r WHERE " + " OR ".join(
        f"(r.c{index} = ? AND r.d{index} IN (1, 2, 3))" for index in range(1000)
    )
    nested = "r.x"
    for index in range(200):
        nested = f"(coalesce({nested}, r.y{index}) + 1)"
    nested_query = f"SELECT r.id FROM guarded_rows r WHERE {nested} > 0"

    started = time.perf_counter()
    for dialect in (SQLITE, POSTGRESQL, MYSQL, MSSQL, GENERIC_ANSI):
        assert not _relation_is_in_sql_code(long_query, "records", dialect)
        assert not _relation_is_in_sql_code(nested_query, "records", dialect)
    # Rescanning the query once per token took minutes at these sizes. One
    # pass per reading takes well under a second.
    assert time.perf_counter() - started < 10


def test_guarded_read_streams_the_primary_table_once_per_verification(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1, 0, 0])
    create_span_member_table(span, [ids[2]])
    create_mirror_table(span, flagged_ids=[ids[1]], span_ids=[ids[2]])
    statements: list[str] = []
    full_scan = 'SELECT "record_id", "sensitive" FROM "main"."records"'

    def full_scans() -> int:
        return sum(statement.strip() == full_scan for statement in statements)

    with closing(sqlite.open_readonly(primary)) as conn:
        conn.set_trace_callback(statements.append)
        with sqlite.attached_guard(conn, span) as guard:
            assert full_scans() == 1
            # predicate() only confirms the snapshot is open; fetchall()
            # verifies again before and after the query.
            predicate = guard.predicate("r")
            assert full_scans() == 1
            rows = predicate.fetchall(
                "SELECT r.record_id FROM {primary} r WHERE {predicate} ORDER BY r.record_id"
            )
            assert full_scans() == 3
        conn.set_trace_callback(None)

    assert rows == [(ids[0],), (ids[3],)]
    assert 'SELECT "record_id" FROM "main"."records"' not in [
        statement.strip() for statement in statements
    ]


def test_predicate_refuses_after_the_guarded_read_ends(store_pair: tuple[Path, Path]) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1])
    create_span_member_table(span, [])
    create_mirror_table(span, flagged_ids=[ids[1]])

    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            pass
        with pytest.raises(RedactionDriftError) as caught:
            guard.predicate("r")

    assert caught.value.code == "sql_snapshot_missing"


def test_guard_for_connection_without_a_span_layer_refuses(
    store_pair: tuple[Path, Path],
) -> None:
    primary, _span = store_pair
    build_primary_db(primary, [0, 0])

    with closing(sqlite.open_readonly(primary)) as conn:
        with sql_read_snapshot(conn, dialect=SQLITE) as snapshot:
            with pytest.raises(RedactionDriftError) as caught:
                guard_for_connection(
                    conn, dialect=SQLITE, span_layer_ready=False, snapshot=snapshot
                )

    assert caught.value.code == "witness_unavailable"


def test_include_blur_keeps_standalone_flagged_rows(store_pair: tuple[Path, Path]) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1, 0, 1])
    create_span_member_table(span, [ids[3]])
    create_mirror_table(
        span,
        flagged_ids=[ids[1], ids[3]],
        span_ids=[ids[3]],
    )

    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            predicate = guard.predicate("r", include_blur=True)
            # The standalone flagged row stays, while the span member does not.
            assert query_ids(predicate) == [ids[0], ids[1], ids[2]]


@pytest.mark.parametrize(
    ("record_ids", "include_blur"),
    [
        ([], False),
        ([], "false"),
        ([], 1),
        ([], None),
        ("12", False),
        (b"12", False),
        ({12: True}, False),
    ],
)
def test_normal_predicate_always_refuses_unchecked_inputs(
    record_ids: object, include_blur: object
) -> None:
    with pytest.raises(RedactionDriftError) as caught:
        normal_record_predicate(
            "r",
            record_ids,  # type: ignore[arg-type]
            include_blur=include_blur,  # type: ignore[arg-type]
        )
    assert caught.value.code == "unchecked_sql_predicate"


def test_span_predicate_keeps_a_falsey_nonempty_id_iterable() -> None:
    class FalseyIds:
        def __bool__(self) -> bool:
            return False

        def __iter__(self):
            yield 12

    predicate = not_in_span_predicate("r", FalseyIds())

    assert predicate.params == (12,)
    assert "NOT IN" in predicate.sql


@pytest.mark.parametrize("value", ["12", b"12", {12: True}])
def test_span_predicate_refuses_scalar_or_mapping_id_inputs(value: object) -> None:
    with pytest.raises(RedactionDriftError, match="collection of record ids"):
        not_in_span_predicate("r", value)  # type: ignore[arg-type]


def test_unsafe_alias_is_rejected() -> None:
    with pytest.raises(RedactionDriftError, match="unsafe"):
        not_in_span_predicate("r; DROP TABLE records", [])


def test_empty_span_store_refuses_guarded_output(store_pair: tuple[Path, Path]) -> None:
    primary, span = store_pair
    build_primary_db(primary, [0, 1, 0])
    guard = sqlite.load_guard(span)
    assert guard.span_layer_ready is False
    assert guard.span_member_ids == frozenset()
    with closing(sqlite.open_readonly(primary)) as conn:
        with pytest.raises(RedactionDriftError):
            with sqlite.attached_guard(conn, span):
                pass


def test_loads_member_table_spans(store_pair: tuple[Path, Path]) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 0, 0, 0])
    create_span_member_table(span, [ids[1], ids[2]])
    create_mirror_table(span, span_ids=[ids[1], ids[2]])
    guard = sqlite.load_guard(span)
    assert guard.span_layer_ready is True
    assert guard.span_sources == ("span_members", "mirror.span")
    assert guard.span_member_ids == frozenset({ids[1], ids[2]})


def test_incomplete_mirror_span_rows_refuse(store_pair: tuple[Path, Path]) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 0, 0])
    create_mirror_table(span, span_ids=[ids[1]], modern=False)
    with pytest.raises(RedactionDriftError, match="mirror"):
        sqlite.load_guard(span)


def test_attached_predicate_protects_search_results_from_stale_index(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1, 0, 0])
    create_span_member_table(span, [ids[2]])
    create_mirror_table(span, flagged_ids=[ids[1]], span_ids=[ids[2]])
    with closing(sqlite3.connect(primary)) as conn:
        conn.execute("CREATE VIRTUAL TABLE record_search USING fts5(body)")
        conn.execute("INSERT INTO record_search (rowid, body) SELECT record_id, body FROM records")
        conn.commit()

    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            predicate = guard.predicate("r")
            rows = predicate.fetchall(
                "SELECT r.record_id FROM record_search s"
                " JOIN {primary} r ON r.record_id = s.rowid"
                " WHERE record_search MATCH ? AND {predicate}"
                " ORDER BY r.record_id",
                params_before=("synthetic",),
            )
    assert [row[0] for row in rows] == [ids[0], ids[3]]


def test_attached_include_blur_keeps_standalone_hides_span(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1, 0, 1, 0])
    create_span_member_table(span, [ids[2], ids[3]])
    create_mirror_table(span, flagged_ids=[ids[1], ids[3]], span_ids=[ids[2], ids[3]])
    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            predicate = guard.predicate("r", include_blur=True)
            rows = predicate.fetchall(
                "SELECT r.record_id FROM {primary} r WHERE {predicate} ORDER BY r.record_id"
            )
    assert [row[0] for row in rows] == [ids[0], ids[1], ids[4]]


def test_attached_predicate_requires_boolean_include_blur(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    build_primary_db(primary, [0])
    create_span_member_table(span, [])
    create_mirror_table(span)
    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            with pytest.raises(RedactionDriftError, match="include_blur must be a boolean"):
                guard.predicate("r", include_blur="false")  # type: ignore[arg-type]


def test_attached_mirror_span_superset_of_members_still_hidden(
    store_pair: tuple[Path, Path],
) -> None:
    """Both span shapes present with the mirror-span a superset of the members
    table: the unversioned anti-join must still exclude the mirror-only span
    id, matching the materialized guard (which unions both sources). Otherwise
    an inconsistent or externally built span store under-filters here while the
    materialized path hides the row -- the two serve paths must agree.
    """

    primary, span = store_pair
    ids = build_primary_db(primary, [0, 0, 0, 0])
    # The members table covers ids[1], ids[2]; the mirror's span rows add ids[3]
    # -- an inconsistency the reference writer never produces but an external
    # pipeline can.
    create_span_member_table(span, [ids[1], ids[2]])
    create_mirror_table(span, span_ids=[ids[1], ids[2], ids[3]])

    guard = sqlite.load_guard(span)
    assert guard.span_member_ids == frozenset({ids[1], ids[2], ids[3]})

    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as attached:
            predicate = attached.predicate("r")
            rows = predicate.fetchall(
                "SELECT r.record_id FROM {primary} r WHERE {predicate} ORDER BY r.record_id"
            )
    # ids[3] is a mirror-only span member but must not leak.
    assert [row[0] for row in rows] == [ids[0]]


def test_attached_predicate_rejects_reserved_span_aliases(
    store_pair: tuple[Path, Path],
) -> None:
    """A caller alias equal to one of the anti-join subqueries' own inner
    aliases would make the correlated column resolve against the wrong
    table, so the subquery would match every row and silently exclude the
    whole table instead of raising. predicate() must refuse up front, and
    the check is case-insensitive because unquoted identifiers resolve that
    way on SQLite, MySQL, and SQL Server.
    """

    primary, span = store_pair
    ids = build_primary_db(primary, [0, 0, 0])
    create_span_member_table(span, [ids[1]])
    create_mirror_table(span, span_ids=[ids[1]])
    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            for alias in ("sg_member", "sg_mirror", "sg_group", "SG_MEMBER"):
                with pytest.raises(RedactionDriftError, match="reserved"):
                    guard.predicate(alias)

            # A normal alias on the same guard is unaffected by the check.
            for ok_alias in ("r", "t"):
                predicate = guard.predicate(ok_alias)
                rows = predicate.fetchall(
                    f"SELECT {ok_alias}.record_id FROM {{primary}} {ok_alias} "
                    f"WHERE {{predicate}} ORDER BY {ok_alias}.record_id"
                )
                assert [row[0] for row in rows] == [ids[0], ids[2]]


def test_attached_predicate_requires_an_alias(store_pair: tuple[Path, Path]) -> None:
    """An empty alias leaves the record id column unqualified inside the
    anti-join subqueries, where it resolves against the inner span table
    first and the subquery matches every row. Same silent over-hide as a
    reserved alias, so predicate() refuses it the same way.
    """

    primary, span = store_pair
    ids = build_primary_db(primary, [0, 0, 0])
    create_span_member_table(span, [ids[1]])
    create_mirror_table(span, span_ids=[ids[1]])
    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            with pytest.raises(RedactionDriftError, match="alias"):
                guard.predicate("")


def test_attached_predicate_refuses_a_string_subclass_alias(
    store_pair: tuple[Path, Path],
) -> None:
    class Alias(str):
        def lower(self) -> str:
            raise RuntimeError("must not run")

    primary, span = store_pair
    build_primary_db(primary, [0])
    create_span_member_table(span, [])
    create_mirror_table(span)
    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            with pytest.raises(RedactionDriftError, match="plain string"):
                guard.predicate(Alias("r"))


@pytest.mark.parametrize("primary_role", ["record_table", "meta_table"])
def test_single_namespace_guard_refuses_primary_span_table_overlap(
    primary_role: str,
) -> None:
    mapping_values = {primary_role: "span_members"}
    mapping = SchemaMapping(**mapping_values)
    with closing(sqlite3.connect(":memory:")) as conn:
        with sql_read_snapshot(conn) as snapshot:
            with pytest.raises(RedactionDriftError, match="distinct relation names"):
                guard_for_connection(conn, mapping=mapping, snapshot=snapshot)


def test_attached_version_scoping_uses_requested_snapshot(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 0, 0, 0])
    # Version 1 span covers ids[1]; version 2 span covers ids[2].
    create_span_member_table(span, [ids[1]], span_id=1, version_id=1)
    create_span_member_table(span, [ids[2]], span_id=2, version_id=2)
    create_mirror_table(span, span_ids=[ids[1], ids[2]])
    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            assert "span_members.versioned" in guard.span_sources
            v1 = guard.predicate("r", version_id=1)
            rows = v1.fetchall(
                "SELECT r.record_id FROM {primary} r WHERE {predicate} ORDER BY r.record_id"
            )
    # Only the version-1 span hides for a version-1 request.
    assert [row[0] for row in rows] == [ids[0], ids[2], ids[3]]


def test_attached_phantom_version_id_refuses(store_pair: tuple[Path, Path]) -> None:
    """A version the span layer never derived would anti-join nothing and leak."""

    primary, span = store_pair
    build_primary_db(primary, [0, 0, 0, 0])
    create_span_member_table(span, [2], span_id=1, version_id=1)
    create_mirror_table(span, span_ids=[2])
    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            with pytest.raises(RedactionDriftError, match="no derivation for version"):
                guard.predicate("r", version_id=99)


def test_attached_empty_version_group_refuses(store_pair: tuple[Path, Path]) -> None:
    primary, span = store_pair
    build_primary_db(primary, [0, 0, 0])
    create_span_member_table(span, [2], span_id=1, version_id=1)
    create_mirror_table(span, span_ids=[2])
    with closing(sqlite3.connect(span)) as conn:
        conn.execute("INSERT INTO spans VALUES (2, 99)")
        conn.commit()

    with closing(sqlite.open_readonly(primary)) as conn:
        with pytest.raises(RedactionDriftError, match="span group .* has no members"):
            with sqlite.attached_guard(conn, span):
                pass


def test_attached_boolean_version_id_refuses(store_pair: tuple[Path, Path]) -> None:
    primary, span = store_pair
    build_primary_db(primary, [0, 0])
    create_span_member_table(span, [2], span_id=1, version_id=1)
    create_mirror_table(span, span_ids=[2])

    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            with pytest.raises(RedactionDriftError, match="version id is not an integer"):
                guard.predicate("r", version_id=True)


def test_attached_version_id_against_unversioned_store_refuses(
    store_pair: tuple[Path, Path],
) -> None:
    """version_id must not be silently ignored when no versioned layer exists."""

    primary, span = store_pair
    build_primary_db(primary, [0, 0, 0])
    create_span_member_table(span, [2])  # no versioned span-group table
    create_mirror_table(span, span_ids=[2])
    with closing(sqlite.open_readonly(primary)) as conn:
        with sqlite.attached_guard(conn, span) as guard:
            assert "span_members.versioned" not in guard.span_sources
            with pytest.raises(RedactionDriftError, match="no versioned span layer"):
                guard.predicate("r", version_id=1)


def test_incomplete_versioned_layer_refuses_before_query(store_pair: tuple[Path, Path]) -> None:
    primary, span = store_pair
    build_primary_db(primary, [0, 0])
    with closing(sqlite3.connect(span)) as conn:
        conn.execute("CREATE TABLE span_members (record_id INTEGER)")
        conn.execute("CREATE TABLE spans (source_version_id INTEGER)")
        conn.execute("INSERT INTO spans VALUES (1)")
        conn.commit()
    create_mirror_table(span, span_ids=[])

    with closing(sqlite.open_readonly(primary)) as conn:
        with pytest.raises(RedactionDriftError):
            with sqlite.attached_guard(conn, span):
                pass


def test_filter_visible_ids_preserves_order_and_duplicates(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1, 0, 0])
    create_span_member_table(span, [ids[2]])
    create_mirror_table(span, flagged_ids=[ids[1]], span_ids=[ids[2]])
    guard = sqlite.load_guard(span)
    with closing(sqlite.open_readonly(primary)) as conn:
        visible = filter_visible_ids(
            conn, [ids[3], ids[2], ids[1], ids[0], 9999, ids[0]], guard=guard
        )
    assert visible == [ids[3], ids[0], ids[0]]


@pytest.mark.parametrize("value", ["12", b"12", {12: True}])
def test_filter_visible_ids_refuses_scalar_or_mapping_inputs(
    store_pair: tuple[Path, Path], value: object
) -> None:
    primary, span = store_pair
    build_primary_db(primary, [0])
    create_span_member_table(span, [])
    create_mirror_table(span)
    guard = sqlite.load_guard(span)
    with closing(sqlite.open_readonly(primary)) as conn:
        with pytest.raises(RedactionDriftError, match="collection of record ids"):
            filter_visible_ids(conn, value, guard=guard)  # type: ignore[arg-type]


def test_convenience_reads_forward_both_unknown_transaction_assumptions(
    store_pair: tuple[Path, Path],
) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1, 0])
    create_span_member_table(span, [ids[2]])
    create_mirror_table(span, flagged_ids=[ids[1]], span_ids=[ids[2]])
    guard = sqlite.load_guard(span)

    class TransactionOpaqueConnection:
        def __init__(self, connection: sqlite3.Connection) -> None:
            self.connection = connection

        def cursor(self):
            return self.connection.cursor()

        def rollback(self) -> None:
            self.connection.rollback()

    with closing(sqlite3.connect(primary)) as raw:
        conn = TransactionOpaqueConnection(raw)
        options = {
            "dialect": "sqlite",
            "snapshot_begin_sql": "BEGIN",
            "snapshot_assume_no_transaction": True,
            "snapshot_assume_transaction_active": True,
        }
        assert filter_visible_ids(conn, ids, guard=guard, **options) == [ids[0]]
        assert is_record_visible(conn, ids[0], guard=guard, **options) is True
        assert sql_status(conn, guard, **options)["layers_in_sync"] is True


def test_status_is_counts_only_and_read_only(store_pair: tuple[Path, Path]) -> None:
    primary, span = store_pair
    ids = build_primary_db(primary, [0, 1, 0, 0])
    create_span_member_table(span, [ids[2]])
    create_mirror_table(span, flagged_ids=[ids[1]], span_ids=[ids[2]])
    primary_before = hashlib.sha256(primary.read_bytes()).hexdigest()
    span_before = hashlib.sha256(span.read_bytes()).hexdigest()

    report = sqlite.status(primary, span)

    assert hashlib.sha256(primary.read_bytes()).hexdigest() == primary_before
    assert hashlib.sha256(span.read_bytes()).hexdigest() == span_before
    assert report["primary_db"]["records"] == 4
    assert report["guard"]["excluded_by_flag"] == 1
    assert report["guard"]["excluded_by_span_only"] == 1
    assert report["guard"]["visible_normal_records"] == 2
    assert report["guard"]["blurred_standalone"] == 1
    assert report["guard"]["hidden_in_span"] == 1
    # Counts only: no record content may appear anywhere in the report.
    assert "synthetic ticket line" not in json.dumps(report)
