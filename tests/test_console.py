"""Console hardening: every user-triggerable failure refuses instead of crashing."""

from __future__ import annotations

import io
import json
import os
import sqlite3
import stat
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

import jaenys.console as console_module
from jaenys import RedactionDriftError
from jaenys.console import JaenysConsole
from tests.conftest import build_primary_db


def make_console(
    tmp_path: Path, answers: tuple[str, ...] = (), **overrides: object
) -> tuple[JaenysConsole, io.StringIO]:
    """Console over a scripted input feed and captured output; feed exhaustion is EOF."""

    output = io.StringIO()
    feed = iter(answers)

    def input_fn(_prompt: str) -> str:
        try:
            return next(feed)
        except StopIteration:
            raise EOFError from None

    console = JaenysConsole(config_path=tmp_path / ".jaenys.json", input_fn=input_fn, output=output)
    for name, value in overrides.items():
        setattr(console.config, name, value)
    return console, output


def reset(output: io.StringIO) -> None:
    output.truncate(0)
    output.seek(0)


def saved_config(tmp_path: Path) -> dict[str, object]:
    return json.loads((tmp_path / ".jaenys.json").read_text(encoding="utf-8"))


def test_default_config_is_stored_outside_the_project(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = tmp_path / "project"
    config_root = tmp_path / "user-config"
    project.mkdir()
    monkeypatch.chdir(project)
    if os.name == "nt":
        monkeypatch.setenv("APPDATA", str(config_root))
        expected = config_root / "Jaenys" / "config.json"
    else:
        monkeypatch.setenv("XDG_CONFIG_HOME", str(config_root))
        expected = config_root / "jaenys" / "config.json"

    console = JaenysConsole(output=io.StringIO())
    console.dispatch("/timeout set 30")

    assert console.config_path == expected
    assert expected.exists()
    assert not (project / ".jaenys.json").exists()
    if os.name != "nt":
        assert stat.S_IMODE(expected.stat().st_mode) == 0o600


def test_timeout_junk_input_refuses_without_crashing(tmp_path: Path) -> None:
    console, output = make_console(tmp_path, answers=("/timeout set soon", "/quit"))

    assert console.run() == 0

    text = output.getvalue()
    assert "Refused [console_timeout_invalid]" in text
    assert "Goodbye." in text
    assert not (tmp_path / ".jaenys.json").exists()


def test_closed_input_stream_exits_cleanly(tmp_path: Path) -> None:
    output = io.StringIO()

    def closed_input(_prompt: str) -> str:
        raise ValueError("I/O operation on closed file")

    console = JaenysConsole(
        config_path=tmp_path / ".jaenys.json",
        input_fn=closed_input,
        output=output,
    )

    assert console.run() == 0
    assert "Goodbye." in output.getvalue()


def test_refused_negative_timeout_leaves_config_and_file_untouched(tmp_path: Path) -> None:
    console, _output = make_console(tmp_path)
    console.dispatch("/timeout set 30")

    with pytest.raises(RedactionDriftError) as raised:
        console.dispatch("/timeout set -5")

    assert raised.value.code == "console_timeout_invalid"
    assert console.config.timeout_minutes == 30.0
    assert saved_config(tmp_path)["timeout_minutes"] == 30.0
    # A later unrelated save must not carry a refused value to disk.
    console.dispatch("/keywords add account number")
    assert saved_config(tmp_path)["timeout_minutes"] == 30.0


def test_underscored_timeout_refuses_like_the_coercers_do(tmp_path: Path) -> None:
    # float("1_0") is 10.0, a silent remap the id coercers refuse elsewhere.
    console, _output = make_console(tmp_path)

    with pytest.raises(RedactionDriftError) as raised:
        console.dispatch("/timeout set 1_0")

    assert raised.value.code == "console_timeout_invalid"
    assert console.config.timeout_minutes is None


def test_timeout_requires_a_console_timestamp_column(tmp_path: Path) -> None:
    console, _output = make_console(tmp_path)
    console.config.primary_db = str(tmp_path / "primary.db")
    console.config.span_db = str(tmp_path / "span.db")
    console.config.start_cues = ["begin"]
    console.config.timeout_minutes = 30

    with pytest.raises(RedactionDriftError) as raised:
        console._validate_layer_config()

    assert raised.value.code == "console_timestamp_required"
    assert "Timestamp column" in str(raised.value)


def test_keywords_preserve_internal_whitespace(tmp_path: Path) -> None:
    console, _output = make_console(tmp_path)

    console.dispatch("/keywords add credit  card\t number")
    console.dispatch("/cues start add verify  account\t details")

    assert console.config.keywords == ["credit  card\t number"]
    assert console.config.start_cues == ["verify  account\t details"]


def _os_named(name: str) -> SimpleNamespace:
    """Copy the os module under another platform name.

    Changing ``os.name`` itself makes pathlib before Python 3.12 build paths
    for the wrong platform, which fails for every caller in the process.
    """

    return SimpleNamespace(**{**vars(os), "name": name})


def test_plain_windows_console_disables_ansi_colors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class TtyBuffer(io.StringIO):
        def isatty(self) -> bool:
            return True

    monkeypatch.setattr(console_module, "os", _os_named("nt"))
    for name in ("TERM", "WT_SESSION", "ANSICON", "ConEmuANSI"):
        monkeypatch.delenv(name, raising=False)
    output = TtyBuffer()
    console = JaenysConsole(config_path=tmp_path / ".jaenys.json", output=output)

    assert console._paint("Jaenys", "36") == "Jaenys"


def test_broken_output_stream_disables_color(tmp_path: Path) -> None:
    class BrokenTty(io.StringIO):
        def isatty(self) -> bool:
            raise ValueError("I/O operation on closed file")

    console = JaenysConsole(config_path=tmp_path / ".jaenys.json", output=BrokenTty())

    assert console.color is False


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "Infinity"])
def test_non_finite_timeout_refuses_before_any_save(tmp_path: Path, value: str) -> None:
    console, _output = make_console(tmp_path)

    with pytest.raises(RedactionDriftError) as raised:
        console.dispatch(f"/timeout set {value}")

    assert raised.value.code == "console_timeout_invalid"
    assert console.config.timeout_minutes is None
    assert not (tmp_path / ".jaenys.json").exists()


def test_unwritable_config_path_refuses_with_a_code(tmp_path: Path) -> None:
    output = io.StringIO()
    console = JaenysConsole(
        config_path=tmp_path / "no_such_dir" / ".jaenys.json",
        input_fn=lambda _prompt: "",
        output=output,
    )

    with pytest.raises(RedactionDriftError) as raised:
        console.dispatch("/keywords add account number")

    assert raised.value.code == "console_config_unwritable"
    assert console.config.keywords == []


@pytest.mark.skipif(os.name != "posix", reason="POSIX file metadata test")
def test_save_config_restricts_existing_file_mode(tmp_path: Path) -> None:
    path = tmp_path / ".jaenys.json"
    path.write_text("{}\n", encoding="utf-8")
    path.chmod(0o640)
    console = JaenysConsole(config_path=path, output=io.StringIO())

    console._save_config()

    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_save_config_mode_failure_leaves_existing_file_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / ".jaenys.json"
    original = b"{}\n"
    path.write_bytes(original)
    console = JaenysConsole(config_path=path, output=io.StringIO())

    monkeypatch.setattr(console_module, "os", _os_named("posix"))
    monkeypatch.setattr(
        console_module.sqlite,
        "_copy_posix_file_metadata",
        lambda _source, _destination: None,
    )

    def refuse_mode_change(_path: Path, _mode: int) -> None:
        raise OSError("mode change refused")

    monkeypatch.setattr(Path, "chmod", refuse_mode_change)

    with pytest.raises(RedactionDriftError) as raised:
        console._save_config()

    assert raised.value.code == "console_config_unwritable"
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    "raw",
    [
        [],
        {"primary_db": []},
        {"keywords": "term"},
        {"keywords": ["term", 7]},
        {"timeout_minutes": True},
        {"timeout_minutes": 0},
        {"timeout_minutes": float("nan")},
        {"unexpected": "value"},
    ],
)
def test_loaded_config_rejects_wrong_json_shapes(tmp_path: Path, raw: object) -> None:
    path = tmp_path / ".jaenys.json"
    path.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(RedactionDriftError) as raised:
        JaenysConsole(config_path=path, output=io.StringIO())

    assert raised.value.code == "console_config_invalid"


def test_loaded_config_rejects_duplicate_fields(tmp_path: Path) -> None:
    path = tmp_path / ".jaenys.json"
    path.write_text(
        '{"keywords":["first"],"keywords":["second"]}',
        encoding="utf-8",
    )

    with pytest.raises(RedactionDriftError) as raised:
        JaenysConsole(config_path=path, output=io.StringIO())

    assert raised.value.code == "console_config_invalid"


def test_failed_timeout_save_restores_in_memory_value(tmp_path: Path) -> None:
    console = JaenysConsole(config_path=tmp_path / "missing" / ".jaenys.json", output=io.StringIO())

    with pytest.raises(RedactionDriftError):
        console.dispatch("/timeout set 15")

    assert console.config.timeout_minutes is None


def test_failed_remove_restores_value_and_saved_file(tmp_path: Path) -> None:
    console, _output = make_console(tmp_path)
    console.dispatch("/keywords add account number")
    console.config_path = tmp_path / "missing" / ".jaenys.json"

    with pytest.raises(RedactionDriftError):
        console.dispatch("/keywords remove account number")

    assert console.config.keywords == ["account number"]
    assert saved_config(tmp_path)["keywords"] == ["account number"]


def test_failed_start_save_leaves_live_config_untouched(tmp_path: Path) -> None:
    answers = iter(("primary.db", "span.db", "items", "item_id", "flagged", "body", ""))
    console = JaenysConsole(
        config_path=tmp_path / "missing" / ".jaenys.json",
        input_fn=lambda _prompt: next(answers),
        output=io.StringIO(),
    )

    with pytest.raises(RedactionDriftError):
        console.dispatch("/start")

    assert console.config == console_module.ConsoleConfig()


def test_start_refuses_empty_database_paths(tmp_path: Path) -> None:
    console, _output = make_console(tmp_path, answers=("", "", "", "", "", "", ""))

    with pytest.raises(RedactionDriftError) as raised:
        console.dispatch("/start")

    assert raised.value.code == "database_paths_missing"
    assert console.config == console_module.ConsoleConfig()
    assert not (tmp_path / ".jaenys.json").exists()


def test_failed_atomic_replace_cleans_temp_file_and_restores_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    console, _output = make_console(tmp_path)

    def fail_replace(_source: object, _target: object) -> None:
        raise OSError("synthetic replace failure")

    monkeypatch.setattr(console_module.os, "replace", fail_replace)
    with pytest.raises(RedactionDriftError):
        console.dispatch("/keywords add account number")

    assert console.config.keywords == []
    assert list(tmp_path.glob(".*.tmp")) == []


def test_interrupted_save_restores_in_memory_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    console, _output = make_console(tmp_path)

    def interrupt_save() -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(console, "_save_config", interrupt_save)
    with pytest.raises(KeyboardInterrupt):
        console.dispatch("/keywords add account number")

    assert console.config.keywords == []


def test_preview_with_missing_primary_refuses_and_creates_no_file(tmp_path: Path) -> None:
    missing = tmp_path / "typo.db"
    console, _output = make_console(
        tmp_path,
        primary_db=str(missing),
        span_db=str(tmp_path / "span.db"),
        keywords=["account number"],
        start_cues=["verify identity"],
        end_cues=["verification complete"],
    )

    with pytest.raises(RedactionDriftError) as raised:
        console.dispatch("/preview")

    assert raised.value.code == "primary_store_missing"
    assert "/start" in str(raised.value)
    assert not missing.exists()


def test_preview_with_wrong_table_refuses_naming_table_and_start(tmp_path: Path) -> None:
    primary = tmp_path / "primary.db"
    conn = sqlite3.connect(primary)
    conn.execute("CREATE TABLE other_records (x INTEGER)")
    conn.commit()
    conn.close()
    console, _output = make_console(
        tmp_path,
        primary_db=str(primary),
        span_db=str(tmp_path / "span.db"),
        keywords=["account number"],
        start_cues=["verify identity"],
        end_cues=["verification complete"],
    )

    with pytest.raises(RedactionDriftError) as raised:
        console.dispatch("/preview")

    assert raised.value.code == "console_primary_unreadable"
    assert "records" in str(raised.value)
    assert "/start" in str(raised.value)


def test_preview_derives_in_time_order_when_timestamp_configured(tmp_path: Path) -> None:
    # Record ids deliberately disagree with time order: id order would see the
    # end cue before the start cue and derive an unclosed one-member session.
    primary = tmp_path / "primary.db"
    conn = sqlite3.connect(primary)
    conn.execute(
        "CREATE TABLE records ("
        "record_id INTEGER PRIMARY KEY,"
        "sender TEXT NOT NULL,"
        "sent_at TEXT NOT NULL,"
        "body TEXT NOT NULL,"
        "sensitive INTEGER NOT NULL DEFAULT 0)"
    )
    conn.executemany(
        "INSERT INTO records VALUES (?, ?, ?, ?, 0)",
        [
            (7, "agent_a", "2024-01-01 10:00:00", "please verify identity"),
            (1, "customer_b", "2024-01-01 10:01:00", "synthetic ticket line"),
            (2, "agent_a", "2024-01-01 10:02:00", "verification complete"),
        ],
    )
    conn.commit()
    conn.close()
    console, output = make_console(
        tmp_path,
        primary_db=str(primary),
        span_db=str(tmp_path / "span.db"),
        text_column="body",
        timestamp_column="sent_at",
        keywords=["account number"],
        start_cues=["verify identity"],
        end_cues=["verification complete"],
    )

    console.dispatch("/preview")

    text = output.getvalue()
    assert "Sensitive sessions:     1" in text
    assert "Span members to hide:   3" in text


def test_preview_sorts_timezone_offsets_by_actual_moment(tmp_path: Path) -> None:
    primary = tmp_path / "primary.db"
    conn = sqlite3.connect(primary)
    conn.execute(
        "CREATE TABLE records ("
        "record_id INTEGER PRIMARY KEY,"
        "sent_at TEXT NOT NULL,"
        "body TEXT NOT NULL,"
        "sensitive INTEGER NOT NULL DEFAULT 0)"
    )
    conn.executemany(
        "INSERT INTO records VALUES (?, ?, ?, 0)",
        [
            (1, "2026-01-01T00:30:00+02:00", "verify identity"),
            (2, "2025-12-31T23:00:00+00:00", "verification complete"),
        ],
    )
    conn.commit()
    conn.close()
    console, output = make_console(
        tmp_path,
        answers=("rebuild",),
        primary_db=str(primary),
        span_db=str(tmp_path / "span.db"),
        text_column="body",
        timestamp_column="sent_at",
        start_cues=["verify identity"],
        end_cues=["verification complete"],
    )

    console.dispatch("/preview")

    text = output.getvalue()
    assert "Sensitive sessions:     1" in text
    assert "Span members to hide:   2" in text

    console.dispatch("/rebuild")

    assert "Rebuild verified. Safe to serve." in output.getvalue()


def test_keyword_only_rebuild_uses_record_id_order(tmp_path: Path) -> None:
    primary = tmp_path / "primary.db"
    conn = sqlite3.connect(primary)
    conn.execute(
        "CREATE TABLE records ("
        "record_id INTEGER PRIMARY KEY,"
        "sent_at TEXT NOT NULL,"
        "body TEXT NOT NULL,"
        "sensitive INTEGER NOT NULL DEFAULT 0)"
    )
    conn.executemany(
        "INSERT INTO records VALUES (?, ?, ?, 0)",
        [
            (1, "2026-01-02T00:00:00", "ordinary"),
            (2, "2026-01-01T00:00:00", "account number"),
        ],
    )
    conn.commit()
    conn.close()
    console, output = make_console(
        tmp_path,
        answers=("rebuild",),
        primary_db=str(primary),
        span_db=str(tmp_path / "span.db"),
        text_column="body",
        timestamp_column="sent_at",
        keywords=["account number"],
    )

    console.dispatch("/rebuild")

    assert "Rebuild verified. Safe to serve." in output.getvalue()


def test_cues_usage_messages_name_the_real_command(tmp_path: Path) -> None:
    console, _output = make_console(tmp_path)

    with pytest.raises(RedactionDriftError) as too_few:
        console.dispatch("/cues start add")
    assert "/cues start add TEXT" in str(too_few.value)
    assert "/start cues" not in str(too_few.value)

    with pytest.raises(RedactionDriftError) as unknown:
        console.dispatch("/cues end promote verification complete")
    assert "/cues end add|list|remove TEXT" in str(unknown.value)
    assert "/start cues" not in str(unknown.value)


def test_inspect_reports_mapping_and_status_stays_counts_only(tmp_path: Path) -> None:
    primary = tmp_path / "primary.db"
    span = tmp_path / "span.db"
    build_primary_db(primary, [0, 0])
    span.touch()
    console, output = make_console(tmp_path, primary_db=str(primary), span_db=str(span))

    console.dispatch("/inspect")
    inspect_report = json.loads(output.getvalue())
    assert inspect_report["mapping"]["record_table"] == "records"
    assert inspect_report["inspection"]["primary_table_found"] is True

    reset(output)
    console.dispatch("/status json")
    status_report = json.loads(output.getvalue())
    assert "mapping" not in status_report
    assert status_report["primary_db"]["records"] == 2


def test_status_prints_a_short_summary_and_names_the_next_step(tmp_path: Path) -> None:
    primary = tmp_path / "primary.db"
    build_primary_db(primary, [0, 0])
    console, output = make_console(
        tmp_path,
        answers=("rebuild",),
        primary_db=str(primary),
        span_db=str(tmp_path / "span.db"),
        text_column="body",
        keywords=["line 2"],
    )

    console.dispatch("/status")
    before = output.getvalue()
    assert before.startswith("NOT IN SYNC. Serving refuses.")
    assert "Refusal [span_layer_unavailable]" in before
    assert "/rebuild" in before and "/status json" in before
    # The summary is a table of counts and paths, not the JSON report.
    assert "{" not in before
    assert "synthetic ticket line" not in before

    console.dispatch("/rebuild")
    reset(output)
    console.dispatch("/status")
    after = output.getvalue()
    assert after.startswith("IN SYNC. Safe to serve.")
    assert "Records                    2" in after
    assert "Blur (standalone flagged)  1" in after
    assert "/rebuild" not in after

    with pytest.raises(RedactionDriftError) as raised:
        console.dispatch("/status yaml")
    assert raised.value.code == "console_usage"


def test_dash_clears_a_saved_timestamp_column(tmp_path: Path) -> None:
    console, _output = make_console(
        tmp_path,
        answers=(str(tmp_path / "p.db"), str(tmp_path / "s.db"), "", "", "", "", "-"),
        timestamp_column="sent_at",
    )

    console.dispatch("/start")

    assert console.config.timestamp_column == ""
    assert console.config.record_table == "records"
    assert saved_config(tmp_path)["timestamp_column"] == ""


def test_start_refuses_an_unsafe_text_column_before_saving(tmp_path: Path) -> None:
    console, _output = make_console(
        tmp_path,
        answers=(str(tmp_path / "p.db"), str(tmp_path / "s.db"), "", "", "", "body;", ""),
    )

    with pytest.raises(RedactionDriftError):
        console.dispatch("/start")

    assert not (tmp_path / ".jaenys.json").exists()


def test_start_refuses_an_unsafe_timestamp_column_before_saving(tmp_path: Path) -> None:
    console, _output = make_console(
        tmp_path,
        answers=(str(tmp_path / "p.db"), str(tmp_path / "s.db"), "", "", "", "body", "sent at"),
    )

    with pytest.raises(RedactionDriftError):
        console.dispatch("/start")

    assert not (tmp_path / ".jaenys.json").exists()


@pytest.mark.parametrize(
    ("record_id", "flag", "text", "timestamp"),
    [
        ("record_id", "sensitive", "sensitive", ""),
        ("record_id", "sensitive", "body", "BODY"),
        ("record_id", "record_id", "body", ""),
    ],
)
def test_start_refuses_colliding_source_columns_before_saving(
    tmp_path: Path, record_id: str, flag: str, text: str, timestamp: str
) -> None:
    console, _output = make_console(
        tmp_path,
        answers=(
            str(tmp_path / "p.db"),
            str(tmp_path / "s.db"),
            "records",
            record_id,
            flag,
            text,
            timestamp,
        ),
    )

    with pytest.raises(RedactionDriftError) as raised:
        console.dispatch("/start")

    assert raised.value.code == "console_source_columns_overlap"
    assert not (tmp_path / ".jaenys.json").exists()


def test_preview_refuses_colliding_columns_in_loaded_config(tmp_path: Path) -> None:
    console, _output = make_console(
        tmp_path,
        primary_db=str(tmp_path / "primary.db"),
        span_db=str(tmp_path / "span.db"),
        text_column="sensitive",
        keywords=["account"],
    )

    with pytest.raises(RedactionDriftError) as raised:
        console.dispatch("/preview")

    assert raised.value.code == "console_source_columns_overlap"


def test_start_refuses_same_database_path_before_saving(tmp_path: Path) -> None:
    database = tmp_path / "data.db"
    console, _output = make_console(
        tmp_path,
        answers=(str(database), str(tmp_path / "." / "data.db"), "", "", "", "body", ""),
    )

    with pytest.raises(RedactionDriftError) as raised:
        console.dispatch("/start")

    assert raised.value.code == "database_paths_overlap"
    assert not (tmp_path / ".jaenys.json").exists()


def test_rebuild_refuses_same_database_path_before_reading_or_writing(tmp_path: Path) -> None:
    database = tmp_path / "data.db"
    build_primary_db(database, [0, 0])
    console, _output = make_console(
        tmp_path,
        primary_db=str(database),
        span_db=str(database),
        keywords=["account number"],
        start_cues=["verify identity"],
        end_cues=["verification complete"],
    )

    with pytest.raises(RedactionDriftError) as raised:
        console.dispatch("/rebuild")

    assert raised.value.code == "database_paths_overlap"
    with closing(sqlite3.connect(database)) as conn:
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'records'"
            ).fetchone()[0]
            == 1
        )


def test_rebuild_cancellation_happens_before_derivation(tmp_path: Path) -> None:
    console, output = make_console(
        tmp_path,
        answers=("cancel",),
        primary_db=str(tmp_path / "primary.db"),
        span_db=str(tmp_path / "span.db"),
        keywords=["account number"],
        start_cues=["verify identity"],
        end_cues=["verification complete"],
    )

    def fail_if_called() -> None:
        raise AssertionError("derivation ran before confirmation")

    console._layers = fail_if_called  # type: ignore[method-assign]
    console.dispatch("/rebuild")

    assert "Rebuild cancelled" in output.getvalue()


def test_empty_policy_refuses_before_derivation(tmp_path: Path) -> None:
    console, _output = make_console(
        tmp_path,
        primary_db=str(tmp_path / "primary.db"),
        span_db=str(tmp_path / "span.db"),
    )

    with pytest.raises(RedactionDriftError) as raised:
        console.dispatch("/preview")

    assert raised.value.code == "console_policy_missing"


def test_keyword_only_policy_can_preview(tmp_path: Path) -> None:
    primary = tmp_path / "primary.db"
    conn = sqlite3.connect(primary)
    conn.execute(
        "CREATE TABLE records ("
        "record_id INTEGER PRIMARY KEY, body TEXT NOT NULL, "
        "sensitive INTEGER NOT NULL DEFAULT 0)"
    )
    conn.executemany("INSERT INTO records (body) VALUES (?)", [("ordinary",), ("account",)])
    conn.commit()
    conn.close()
    console, output = make_console(
        tmp_path,
        primary_db=str(primary),
        span_db=str(tmp_path / "span.db"),
        text_column="body",
        keywords=["account"],
    )

    console.dispatch("/preview")

    assert "Standalone flagged:     1" in output.getvalue()
    assert "Sensitive sessions:     0" in output.getvalue()


def test_span_only_policy_can_preview(tmp_path: Path) -> None:
    primary = tmp_path / "primary.db"
    conn = sqlite3.connect(primary)
    conn.execute(
        "CREATE TABLE records ("
        "record_id INTEGER PRIMARY KEY, body TEXT NOT NULL, "
        "sensitive INTEGER NOT NULL DEFAULT 0)"
    )
    conn.executemany(
        "INSERT INTO records (body) VALUES (?)",
        [("begin review",), ("middle",), ("review complete",)],
    )
    conn.commit()
    conn.close()
    console, output = make_console(
        tmp_path,
        primary_db=str(primary),
        span_db=str(tmp_path / "span.db"),
        text_column="body",
        start_cues=["begin review"],
        end_cues=["review complete"],
    )

    console.dispatch("/preview")

    assert "Standalone flagged:     0" in output.getvalue()
    assert "Sensitive sessions:     1" in output.getvalue()


def test_preview_does_not_count_span_members_as_standalone(tmp_path: Path) -> None:
    primary = tmp_path / "primary.db"
    conn = sqlite3.connect(primary)
    conn.execute(
        "CREATE TABLE records ("
        "record_id INTEGER PRIMARY KEY, body TEXT NOT NULL, "
        "sensitive INTEGER NOT NULL DEFAULT 0)"
    )
    conn.executemany(
        "INSERT INTO records (body) VALUES (?)",
        [("begin account review",), ("middle",), ("review complete",)],
    )
    conn.commit()
    conn.close()
    console, output = make_console(
        tmp_path,
        primary_db=str(primary),
        span_db=str(tmp_path / "span.db"),
        text_column="body",
        keywords=["account"],
        start_cues=["begin"],
        end_cues=["complete"],
    )

    console.dispatch("/preview")

    assert "Standalone flagged:     0" in output.getvalue()
    assert "Sensitive sessions:     1" in output.getvalue()


def test_partial_session_policy_still_refuses(tmp_path: Path) -> None:
    console, _output = make_console(
        tmp_path,
        primary_db=str(tmp_path / "primary.db"),
        span_db=str(tmp_path / "span.db"),
        start_cues=["begin review"],
    )

    with pytest.raises(RedactionDriftError) as raised:
        console.dispatch("/preview")

    assert raised.value.code == "console_end_cues_missing"


def test_invalid_database_path_refuses_without_raw_value_error(tmp_path: Path) -> None:
    console, _output = make_console(
        tmp_path,
        primary_db="bad\x00path.db",
        span_db=str(tmp_path / "span.db"),
    )

    with pytest.raises(RedactionDriftError) as raised:
        console.dispatch("/status")

    assert raised.value.code == "database_paths_unverifiable"


def test_config_report_hides_policy_terms(tmp_path: Path) -> None:
    console, output = make_console(
        tmp_path,
        keywords=["confidential keyword"],
        start_cues=["private start cue"],
        end_cues=["private end cue"],
    )

    console.dispatch("/config")

    report = json.loads(output.getvalue())
    assert report["keywords"] == {"configured": 1}
    assert report["start_cues"] == {"configured": 1}
    assert report["end_cues"] == {"configured": 1}
    assert "confidential keyword" not in output.getvalue()
    assert "private start cue" not in output.getvalue()


def test_commands_work_without_the_leading_slash(tmp_path: Path) -> None:
    console, output = make_console(tmp_path)

    assert console.dispatch("quit") is False

    console.dispatch("/config")
    slashed = output.getvalue()
    reset(output)
    console.dispatch("config")

    assert json.loads(output.getvalue()) == json.loads(slashed)

    # Only the first token is aliased, so multi-word commands keep their
    # arguments intact.
    console.dispatch("keywords add account number")
    assert console.config.keywords == ["account number"]
    console.dispatch("timeout set 15")
    assert console.config.timeout_minutes == 15.0


def test_duplicate_keyword_add_compares_casefolded_and_claims_no_add(tmp_path: Path) -> None:
    console, output = make_console(tmp_path)
    console.dispatch("/keywords add Account Number")

    reset(output)
    console.dispatch("/keywords add ACCOUNT number")

    text = output.getvalue()
    assert "already configured" in text
    assert "Added" not in text
    assert console.config.keywords == ["Account Number"]
    assert saved_config(tmp_path)["keywords"] == ["Account Number"]


def test_keyword_removal_matches_casefolded(tmp_path: Path) -> None:
    console, output = make_console(tmp_path)
    console.dispatch("/keywords add Account Number")

    reset(output)
    console.dispatch("/keywords remove ACCOUNT NUMBER")

    assert "Removed keyword." in output.getvalue()
    assert console.config.keywords == []
    assert saved_config(tmp_path)["keywords"] == []


@pytest.mark.parametrize("interrupt", [EOFError, KeyboardInterrupt])
def test_nested_interrupt_cancels_the_command_not_the_console(
    tmp_path: Path, interrupt: type[BaseException]
) -> None:
    # The scripted feed answers the main prompt with /start, then the first
    # nested prompt raises; the console must cancel and keep running.
    feed = iter(("/start",))
    output = io.StringIO()

    def input_fn(_prompt: str) -> str:
        try:
            return next(feed)
        except StopIteration:
            raise interrupt from None

    console = JaenysConsole(config_path=tmp_path / ".jaenys.json", input_fn=input_fn, output=output)

    assert console.run() == 0

    text = output.getvalue()
    assert "Cancelled." in text
    assert "Goodbye." in text
    assert not (tmp_path / ".jaenys.json").exists()


def _policy_primary(tmp_path: Path) -> Path:
    primary = tmp_path / "primary.db"
    with closing(sqlite3.connect(primary)) as conn:
        conn.execute(
            "CREATE TABLE records ("
            "record_id INTEGER PRIMARY KEY, body TEXT, "
            "sensitive INTEGER NOT NULL DEFAULT 0)"
        )
        conn.executemany(
            "INSERT INTO records (body) VALUES (?)",
            [
                ("ordinary",),
                ("Account detail",),
                ("open cue",),
                ("inside",),
                ("close cue",),
                (None,),
            ],
        )
        conn.commit()
    return primary


def test_preview_report_is_counts_hits_and_ids_only(tmp_path: Path) -> None:
    primary = _policy_primary(tmp_path)
    console, _output = make_console(
        tmp_path,
        primary_db=str(primary),
        span_db=str(tmp_path / "span.db"),
        text_column="body",
        keywords=["account"],
        start_cues=["open cue"],
        end_cues=["close cue"],
    )

    report = console.preview_report(id_limit=2)

    assert report["records"] == 6
    assert (report["visible"], report["blur"], report["hidden"]) == (2, 1, 3)
    assert report["sessions_by_end_reason"] == {"end_cue": 1}
    assert report["keyword_hits"] == {"account": 1}
    assert report["start_cue_hits"] == {"open cue": 1}
    assert report["span_member_ids"] == [3, 4]
    assert report["span_member_ids_omitted"] == 1
    rendered = json.dumps(report)
    for text in ("ordinary", "Account detail", "inside"):
        assert text not in rendered
    assert not (tmp_path / "span.db").exists()


def test_update_project_validates_everything_before_saving(tmp_path: Path) -> None:
    primary = _policy_primary(tmp_path)
    console, _output = make_console(tmp_path)

    console.update_project(record_table="records")
    assert saved_config(tmp_path)["record_table"] == "records"
    with pytest.raises(RedactionDriftError) as unknown:
        console.update_project(primary_path=str(primary))
    assert unknown.value.code == "console_setting_unknown"
    with pytest.raises(RedactionDriftError) as overlap:
        console.update_project(primary_db=str(primary), span_db=str(primary))
    assert overlap.value.code == "database_paths_overlap"
    with pytest.raises(RedactionDriftError):
        console.update_project(text_column="record_id")

    assert saved_config(tmp_path)["primary_db"] == ""
    assert console.config.text_column == "text"


def test_cli_derive_previews_then_publishes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from jaenys.cli import main as cli_main

    primary = _policy_primary(tmp_path)
    span = tmp_path / "span.db"
    config = tmp_path / "console.json"
    config.write_text(
        json.dumps(
            {
                "primary_db": str(primary),
                "span_db": str(span),
                "text_column": "body",
                "keywords": ["account"],
                "start_cues": ["open cue"],
                "end_cues": ["close cue"],
            }
        ),
        encoding="utf-8",
    )

    assert cli_main(["derive", "--dry-run", "--console-config", str(config)]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["dry_run"] is True
    assert preview["hidden"] == 3
    assert not span.exists()

    assert cli_main(["derive", "--console-config", str(config)]) == 0
    published = json.loads(capsys.readouterr().out)
    assert published == {
        "dry_run": False,
        "flagged_records": 1,
        "layers_in_sync": True,
        "sessions": 1,
        "span_members": 3,
    }


def test_cli_derive_refuses_an_empty_policy(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from jaenys.cli import main as cli_main

    primary = _policy_primary(tmp_path)
    config = tmp_path / "console.json"
    config.write_text(
        json.dumps({"primary_db": str(primary), "span_db": str(tmp_path / "span.db")}),
        encoding="utf-8",
    )

    assert cli_main(["derive", "--console-config", str(config)]) == 1
    assert "[console_policy_missing]" in capsys.readouterr().err


def test_cli_derive_keeps_policy_terms_out_unless_asked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from jaenys.cli import main as cli_main

    primary = _policy_primary(tmp_path)
    config = tmp_path / "console.json"
    config.write_text(
        json.dumps(
            {
                "primary_db": str(primary),
                "span_db": str(tmp_path / "span.db"),
                "text_column": "body",
                "keywords": ["account", "unused term"],
                "start_cues": ["open cue"],
                "end_cues": ["close cue"],
            }
        ),
        encoding="utf-8",
    )

    assert cli_main(["derive", "--dry-run", "--console-config", str(config)]) == 0
    output = capsys.readouterr().out
    assert "account" not in output and "open cue" not in output
    assert json.loads(output)["keyword_hits"] == [1, 0]

    assert cli_main(["derive", "--dry-run", "--show-terms", "--console-config", str(config)]) == 0
    assert json.loads(capsys.readouterr().out)["keyword_hits"] == {"account": 1, "unused term": 0}


def test_keyword_removal_prefers_the_exact_spelling(tmp_path: Path) -> None:
    console, _output = make_console(tmp_path, keywords=["Pin", "pin"])

    console.dispatch("/keywords remove pin")

    assert console.config.keywords == ["Pin"]


def test_policy_entry_removal_by_position_restores_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    console, _output = make_console(tmp_path, keywords=["Pin", " pin"])

    assert console.remove_policy_entry("keywords", 1) == " pin"
    assert console.config.keywords == ["Pin"]
    with pytest.raises(RedactionDriftError) as missing:
        console.remove_policy_entry("keywords", 5)
    assert missing.value.code == "console_setting_unknown"

    def fail_save() -> None:
        raise RedactionDriftError("disk full", code="console_config_unwritable")

    monkeypatch.setattr(console, "_save_config", fail_save)
    with pytest.raises(RedactionDriftError):
        console.remove_policy_entry("keywords", 0)
    assert console.config.keywords == ["Pin"]


def test_project_messages_name_both_interfaces() -> None:
    from jaenys import refusal_details

    missing = refusal_details(RedactionDriftError("x", code="console_project_missing"))
    assert "/start" in missing["remediation"] and "/open" in missing["remediation"]
    unknown = refusal_details(RedactionDriftError("x", code="console_setting_unknown"))
    assert "/mapping" in unknown["remediation"]


def test_home_relative_paths_open_after_save_and_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    build_primary_db(home / "primary.db", [0, 1, 0])
    console, _output = make_console(tmp_path)

    # The path checks expanded "~" while the commands did not, so a path that
    # passed validation then failed with "not found".
    console.update_project(primary_db="~/primary.db", span_db="~/span.db", text_column="body")
    console.config.keywords.append("line 2")

    assert Path(console.config.primary_db) == home / "primary.db"
    assert console.preview_report()["records"] == 3

    config_path = tmp_path / ".jaenys.json"
    data = json.loads(config_path.read_text(encoding="utf-8"))
    data["span_db"] = "~/span.db"
    config_path.write_text(json.dumps(data), encoding="utf-8")
    reloaded, _output = make_console(tmp_path)
    assert Path(reloaded.config.span_db) == home / "span.db"


def test_start_saves_absolute_database_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The settings file lives in the user config directory. A relative path
    # saved as typed pointed at another file from any other directory.
    project = tmp_path / "project"
    project.mkdir()
    build_primary_db(project / "primary.db", [0, 1])
    monkeypatch.chdir(project)
    console, _output = make_console(
        tmp_path, answers=("primary.db", "span.db", "", "", "", "body", "")
    )

    console.dispatch("/start")

    saved = saved_config(tmp_path)
    assert Path(str(saved["primary_db"])) == project / "primary.db"
    assert Path(str(saved["span_db"])) == project / "span.db"
    assert os.path.isabs(str(saved["primary_db"]))

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    reloaded, _output = make_console(tmp_path)
    reloaded.config.keywords.append("line 2")
    assert reloaded.preview_report()["records"] == 2


def test_update_project_saves_absolute_database_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    console, _output = make_console(tmp_path)

    console.update_project(primary_db="primary.db", span_db="span.db")

    assert Path(console.config.primary_db) == tmp_path / "primary.db"
    assert Path(str(saved_config(tmp_path)["span_db"])) == tmp_path / "span.db"


def test_start_points_out_a_column_the_table_does_not_have(tmp_path: Path) -> None:
    primary = tmp_path / "primary.db"
    build_primary_db(primary, [0, 0])
    console, output = make_console(
        tmp_path,
        answers=(str(primary), str(tmp_path / "span.db"), "", "", "", "", "sent_on"),
    )

    console.dispatch("/start")

    text = output.getvalue()
    # The default text column is "text"; this table calls it "body".
    assert "Check: table records has no column text" in text
    assert "Check: table records has no column sent_on" in text
    assert "/keywords add TEXT" in text
    # A warning is not a refusal: the settings are saved either way.
    assert saved_config(tmp_path)["timestamp_column"] == "sent_on"


def test_schema_problems_name_a_missing_store_and_table(tmp_path: Path) -> None:
    console, _output = make_console(
        tmp_path, primary_db=str(tmp_path / "typo.db"), span_db=str(tmp_path / "span.db")
    )
    assert "does not exist yet" in console.schema_problems()[0]

    primary = tmp_path / "primary.db"
    build_primary_db(primary, [0])
    console.config.primary_db = str(primary)
    console.config.record_table = "tickets"
    assert console.schema_problems() == ["the primary database has no table tickets"]

    console.config.record_table = "records"
    console.config.text_column = "body"
    assert console.schema_problems() == []


def test_missing_column_refuses_by_name_before_reading_rows(tmp_path: Path) -> None:
    # SQLite reads an unknown double-quoted name as a string literal, so the
    # query itself does not fail on a mistyped column.
    primary = tmp_path / "primary.db"
    build_primary_db(primary, [0, 0])
    console, _output = make_console(
        tmp_path,
        primary_db=str(primary),
        span_db=str(tmp_path / "span.db"),
        text_column="bodie",
        keywords=["line 2"],
    )

    with pytest.raises(RedactionDriftError) as raised:
        console.dispatch("/preview")

    assert raised.value.code == "console_columns_missing"
    assert "bodie" in str(raised.value)
    assert "/mapping" in str(raised.value)
    assert "synthetic ticket line" not in str(raised.value)


def _spoil_one_timestamp(primary: Path) -> None:
    with closing(sqlite3.connect(primary)) as conn:
        conn.execute("UPDATE records SET sent_at = ? WHERE record_id = 2", ("not a time",))
        conn.commit()


def test_keyword_policy_does_not_read_the_timestamp_column(tmp_path: Path) -> None:
    primary = tmp_path / "primary.db"
    build_primary_db(primary, [0, 0, 0])
    _spoil_one_timestamp(primary)
    console, output = make_console(
        tmp_path,
        answers=("rebuild",),
        primary_db=str(primary),
        span_db=str(tmp_path / "span.db"),
        text_column="body",
        timestamp_column="sent_at",
        keywords=["line 3"],
    )

    # Only sessions use the timestamps. One unparsable value used to refuse
    # a policy that never looks at them.
    assert console.preview_report()["flagged_ids"] == [3]
    console.dispatch("/rebuild")
    assert "Rebuild verified. Safe to serve." in output.getvalue()


def test_session_policy_still_refuses_an_unusable_timestamp(tmp_path: Path) -> None:
    primary = tmp_path / "primary.db"
    build_primary_db(primary, [0, 0, 0])
    _spoil_one_timestamp(primary)
    console, _output = make_console(
        tmp_path,
        primary_db=str(primary),
        span_db=str(tmp_path / "span.db"),
        text_column="body",
        timestamp_column="sent_at",
        start_cues=["line 1"],
        end_cues=["line 3"],
    )

    with pytest.raises(RedactionDriftError) as raised:
        console.dispatch("/preview")

    assert "not ISO format" in str(raised.value)


def test_unknown_command_names_the_closest_real_one(tmp_path: Path) -> None:
    console, output = make_console(tmp_path, answers=("/statsu", "prevew", "/quit"))

    assert console.run() == 0

    text = output.getvalue()
    assert "Refused [console_command_unknown]" in text
    assert "Did you mean /status?" in text
    # A typo is not labelled as drift.
    assert "Refused [redaction_drift]" not in text

    with pytest.raises(RedactionDriftError) as far:
        console.dispatch("/zzzzzz account number 1234")
    assert "Did you mean" not in str(far.value)
    assert "account number" not in str(far.value)

    with pytest.raises(RedactionDriftError) as long_word:
        console.dispatch("/" + "x" * 40)
    assert "x" * 40 not in str(long_word.value)


@pytest.mark.parametrize(
    "line",
    [
        "/timeout",
        "/timeout later",
        "/cues middle add text",
        "/keywords add",
        "/keywords promote text",
        "/cues start add",
    ],
)
def test_wrong_arguments_refuse_as_usage_not_drift(tmp_path: Path, line: str) -> None:
    console, _output = make_console(tmp_path)

    with pytest.raises(RedactionDriftError) as raised:
        console.dispatch(line)

    assert raised.value.code == "console_usage"
    assert not (tmp_path / ".jaenys.json").exists()


def test_bare_cues_lists_both_kinds(tmp_path: Path) -> None:
    console, output = make_console(tmp_path, start_cues=["verify identity"])

    console.dispatch("/cues")

    assert output.getvalue().splitlines() == [
        "Start cues",
        "  verify identity",
        "End cues",
        "No end cues configured.",
    ]


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        ('{"keywordz": ["account number"]}', "unknown setting keywordz"),
        ('{"account number": 1}', "it holds an unknown setting"),
        ('{"keywords": ["account number", 7]}', "setting keywords must be a list"),
        ('{"primary_db": 5}', "setting primary_db must be text"),
        ('{"timeout_minutes": "soon"}', "setting timeout_minutes must be a number"),
        ('["account number"]', "one JSON object"),
        ('{"keywords": ["account number"]', "not valid JSON"),
    ],
)
def test_config_errors_name_the_setting_and_never_a_value(
    tmp_path: Path, raw: str, reason: str
) -> None:
    path = tmp_path / ".jaenys.json"
    path.write_text(raw, encoding="utf-8")

    with pytest.raises(RedactionDriftError) as raised:
        JaenysConsole(config_path=path, output=io.StringIO())

    assert raised.value.code == "console_config_invalid"
    assert reason in str(raised.value)
    assert "account number" not in str(raised.value)


def test_derive_accepts_columns_spelled_in_another_case(tmp_path: Path) -> None:
    # SQLite matches names without regard to case but returns the table's own
    # spelling, so a row looked up by the configured spelling had no id.
    primary = tmp_path / "primary.db"
    with closing(sqlite3.connect(primary)) as conn:
        conn.execute(
            "CREATE TABLE records (Record_ID INTEGER PRIMARY KEY, Sent_At TEXT, "
            "Body TEXT NOT NULL, Sensitive INTEGER NOT NULL DEFAULT 0)"
        )
        conn.executemany(
            "INSERT INTO records (Sent_At, Body) VALUES (?, ?)",
            [
                ("2024-01-01 10:00:00", "please verify identity"),
                ("2024-01-01 10:01:00", "verification complete"),
                ("2024-01-01 10:02:00", "synthetic ticket line"),
            ],
        )
        conn.commit()
    console, _ = make_console(
        tmp_path,
        primary_db=str(primary),
        span_db=str(tmp_path / "span.db"),
        text_column="body",
        timestamp_column="sent_at",
        start_cues=["verify identity"],
        end_cues=["verification complete"],
    )

    console.dispatch("/preview")
    report = console.publish()

    assert report.layers_in_sync is True
    assert report.span_members == 2


def test_derive_reads_a_generated_text_column(tmp_path: Path) -> None:
    primary = tmp_path / "primary.db"
    with closing(sqlite3.connect(primary)) as conn:
        conn.execute(
            "CREATE TABLE records (record_id INTEGER PRIMARY KEY, payload TEXT NOT NULL, "
            "sensitive INTEGER NOT NULL DEFAULT 0, "
            "body TEXT GENERATED ALWAYS AS (lower(payload)) VIRTUAL)"
        )
        conn.execute("INSERT INTO records (payload) VALUES ('ACCOUNT NUMBER 1')")
        conn.commit()
    console, _ = make_console(
        tmp_path,
        primary_db=str(primary),
        span_db=str(tmp_path / "span.db"),
        text_column="body",
        keywords=["account number"],
    )

    assert console.schema_problems() == []
    assert console.publish().flagged_records == 1
