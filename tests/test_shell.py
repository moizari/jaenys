"""The full-screen shell, driven headless through Textual's test harness.

Skipped when the ``shell`` extra is not installed, so a bare install still
runs a green suite.
"""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import stat
import threading
from contextlib import closing
from pathlib import Path
from typing import Any, Awaitable, Callable

import pytest

pytest.importorskip("textual")

from textual.widgets import DataTable, Static  # noqa: E402

from jaenys import cli  # noqa: E402
from jaenys.shell import JaenysShell, _export_snippet  # noqa: E402
from jaenys.sql import sqlite  # noqa: E402
from tests.conftest import build_primary_db  # noqa: E402

RECORD_TEXT = "synthetic ticket line"


def _project(tmp_path: Path, *, flags: list[int] | None = None) -> tuple[Path, Path, Path]:
    """A primary store whose text column matches the console default."""

    primary = tmp_path / "primary.db"
    span = tmp_path / "span.db"
    build_primary_db(primary, flags or [0, 0, 0, 0, 0, 0])
    with closing(sqlite3.connect(primary)) as conn:
        conn.execute("ALTER TABLE records RENAME COLUMN body TO text")
        conn.commit()
    return primary, span, tmp_path / "console.json"


def _configure(config: Path, primary: Path, span: Path, **policy: Any) -> None:
    config.write_text(
        json.dumps({"primary_db": str(primary), "span_db": str(span), **policy}),
        encoding="utf-8",
    )


def _drive(config: Path, script: Callable[[JaenysShell, Any], Awaitable[None]]) -> None:
    async def run() -> None:
        app = JaenysShell(config_path=config)
        async with app.run_test(size=(140, 45)) as pilot:
            await _settle(pilot)
            await script(app, pilot)

    asyncio.run(run())


async def _settle(pilot: Any) -> None:
    """Wait for background store work, including jobs a finished job starts."""

    for _ in range(6):
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()


async def _type(pilot: Any, line: str) -> None:
    command = pilot.app.query_one("#command")
    command.value = line
    command.focus()
    await pilot.press("enter")
    await _settle(pilot)


def _text(app: JaenysShell, selector: str) -> str:
    return str(app.query_one(selector, Static).content)


def _log(app: JaenysShell) -> str:
    return "\n".join(app.log_history)


def test_first_run_shows_not_configured_and_guidance(tmp_path: Path) -> None:
    async def script(app: JaenysShell, pilot: Any) -> None:
        assert _text(app, "#badge") == "NOT CONFIGURED"
        await _type(pilot, "/help")
        assert "/open PRIMARY SPAN" in _log(app)
        assert "No project is configured yet" in _log(app)

    _drive(tmp_path / "console.json", script)


def test_open_mapping_and_policy_edits_save_the_shared_config(tmp_path: Path) -> None:
    primary, span, config = _project(tmp_path)

    async def script(app: JaenysShell, pilot: Any) -> None:
        await _type(pilot, f'/open "{primary}" "{span}"')
        assert _text(app, "#badge") == "NO SPAN LAYER"
        await _type(pilot, "/mapping timestamp_column sent_at")
        await _type(pilot, "/keywords add line 2")
        await _type(pilot, "/cues start add line 4")
        await _type(pilot, "/cues end add line 5")
        table = app.query_one("#vocabulary", DataTable)
        kinds = [table.get_row_at(index)[0] for index in range(table.row_count)]
        assert kinds == ["keyword", "start cue", "end cue", "timeout"]

    _drive(config, script)
    saved = json.loads(config.read_text(encoding="utf-8"))
    assert saved["primary_db"] == str(primary)
    assert saved["timestamp_column"] == "sent_at"
    assert saved["keywords"] == ["line 2"]
    assert saved["start_cues"] == ["line 4"]
    assert saved["end_cues"] == ["line 5"]


def test_delete_key_removes_the_selected_vocabulary_row(tmp_path: Path) -> None:
    primary, span, config = _project(tmp_path)
    _configure(config, primary, span, keywords=["line 2", "line 3"])

    async def script(app: JaenysShell, pilot: Any) -> None:
        app.query_one("#tabs").active = "vocabulary-tab"
        await pilot.pause()
        table = app.query_one("#vocabulary", DataTable)
        table.focus()
        table.move_cursor(row=1)
        await pilot.press("delete")
        await pilot.pause()
        assert [table.get_row_at(index)[1] for index in range(table.row_count)] == [
            "line 2",
            "not set",
        ]

    _drive(config, script)
    assert json.loads(config.read_text(encoding="utf-8"))["keywords"] == ["line 2"]


def test_preview_reports_counts_hits_and_ids_but_never_record_text(tmp_path: Path) -> None:
    primary, span, config = _project(tmp_path)
    _configure(
        config,
        primary,
        span,
        keywords=["line 2"],
        start_cues=["line 4"],
        end_cues=["line 5"],
    )

    async def script(app: JaenysShell, pilot: Any) -> None:
        await _type(pilot, "/preview")
        preview = _text(app, "#preview-body")
        assert app.query_one("#tabs").active == "preview-tab"
        assert "Hidden            2" in preview
        assert "Blur              1" in preview
        assert "Visible           3" in preview
        assert "end_cue 1" in preview
        assert "Span member ids (ids only, first 50): 4, 5" in preview
        assert RECORD_TEXT not in preview
        assert RECORD_TEXT not in _log(app)

    _drive(config, script)
    assert not span.exists()


def test_derive_confirms_publishes_and_verifies(tmp_path: Path) -> None:
    primary, span, config = _project(tmp_path)
    _configure(config, primary, span, start_cues=["line 4"], end_cues=["line 5"])

    async def script(app: JaenysShell, pilot: Any) -> None:
        await _type(pilot, "/derive")
        await pilot.click("#confirm")
        await _settle(pilot)
        assert _text(app, "#badge") == "IN SYNC"
        assert "Rebuild verified" in _log(app)
        assert "Reload any path-loaded guard" in _log(app)
        await _type(pilot, "/verify")
        assert "Layers verified in sync" in _log(app)

    _drive(config, script)
    assert sqlite.status(primary, span)["layers_in_sync"] is True


def test_cancelled_derive_writes_nothing(tmp_path: Path) -> None:
    primary, span, config = _project(tmp_path)
    _configure(config, primary, span, keywords=["line 2"])

    async def script(app: JaenysShell, pilot: Any) -> None:
        await _type(pilot, "/derive")
        await pilot.click("#cancel")
        await _settle(pilot)
        assert "Rebuild cancelled" in _log(app)

    _drive(config, script)
    assert not span.exists()


def test_drift_shows_the_badge_and_a_refusal_banner(tmp_path: Path) -> None:
    primary, span, config = _project(tmp_path)
    _configure(config, primary, span, start_cues=["line 4"], end_cues=["line 5"])

    async def publish(app: JaenysShell, pilot: Any) -> None:
        await _type(pilot, "/derive")
        await pilot.click("#confirm")
        await _settle(pilot)

    _drive(config, publish)
    with closing(sqlite3.connect(primary)) as conn:
        conn.execute("UPDATE records SET sensitive = 1 WHERE record_id = 1")
        conn.commit()

    async def script(app: JaenysShell, pilot: Any) -> None:
        assert _text(app, "#badge") == "DRIFT"
        await _type(pilot, "/verify")
        banner = _text(app, "#banner")
        assert "Refused [flag_mirror_mismatch]" in banner
        assert app.query_one("#banner").has_class("visible")

    _drive(config, script)


def test_refused_commands_show_codes_and_change_nothing(tmp_path: Path) -> None:
    primary, span, config = _project(tmp_path)
    _configure(config, primary, span)
    before = config.read_text(encoding="utf-8")

    async def script(app: JaenysShell, pilot: Any) -> None:
        await _type(pilot, f'/open "{primary}"')
        assert "Refused [database_paths_missing]" in _text(app, "#banner")
        await _type(pilot, "/mapping record_table bad-name")
        assert "Refused [redaction_drift]" in _text(app, "#banner")
        await _type(pilot, "/mapping unknown_field value")
        assert "Refused [console_setting_unknown]" in _text(app, "#banner")
        await _type(pilot, "/derive")
        assert "Refused [console_policy_missing]" in _text(app, "#banner")
        await _type(pilot, "/nonsense")
        assert "unknown command" in _text(app, "#banner")

    _drive(config, script)
    assert config.read_text(encoding="utf-8") == before


def test_unexpected_errors_report_only_the_error_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    primary, span, config = _project(tmp_path)
    _configure(config, primary, span, keywords=["line 2"])

    def fail(self: Any, **_kwargs: Any) -> None:
        raise ValueError(RECORD_TEXT)

    monkeypatch.setattr("jaenys.console.JaenysConsole.preview_report", fail)

    async def script(app: JaenysShell, pilot: Any) -> None:
        await _type(pilot, "/preview")
        assert "failed with ValueError" in _text(app, "#banner")
        assert RECORD_TEXT not in _text(app, "#banner")
        assert RECORD_TEXT not in _log(app)

    _drive(config, script)


def test_export_writes_a_runnable_snippet_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    primary, span, config = _project(tmp_path)
    _configure(
        config,
        primary,
        span,
        keywords=["line 2"],
        start_cues=["line 4"],
        end_cues=["line 5"],
    )
    monkeypatch.chdir(tmp_path)

    async def script(app: JaenysShell, pilot: Any) -> None:
        await _type(pilot, "/export")
        assert "Wrote jaenys_derivation.py" in _log(app)
        await _type(pilot, "/export")
        assert "Refused [shell_export_exists]" in _text(app, "#banner")

    _drive(config, script)
    namespace: dict[str, Any] = {}
    exec(compile((tmp_path / "jaenys_derivation.py").read_text(), "snippet", "exec"), namespace)
    with closing(sqlite3.connect(primary)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM records ORDER BY record_id").fetchall()
    layers = namespace["derive"](rows)
    assert layers.flagged_ids == {2}
    assert layers.span_member_ids == {4, 5}


def test_export_expands_the_home_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    primary, span, config = _project(tmp_path)
    _configure(config, primary, span, keywords=["line 2"])
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.chdir(tmp_path)

    async def script(app: JaenysShell, pilot: Any) -> None:
        await _type(pilot, "/export ~/policy.py")

    _drive(config, script)
    assert (home / "policy.py").is_file()


def test_export_snippet_handles_an_empty_policy(tmp_path: Path) -> None:
    primary, span, config = _project(tmp_path)
    _configure(config, primary, span)
    app = JaenysShell(config_path=config)

    snippet = _export_snippet(app.project)

    assert "detector = None" in snippet
    assert "deriver = None" in snippet
    compile(snippet, "snippet", "exec")


def test_palette_prefills_commands_that_take_arguments(tmp_path: Path) -> None:
    async def script(app: JaenysShell, pilot: Any) -> None:
        app.palette_command("/open PRIMARY SPAN")
        await pilot.pause()
        assert app.query_one("#command").value == "/open "

    _drive(tmp_path / "console.json", script)


def test_cli_shell_refuses_without_the_extra(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "_shell_available", lambda: False)

    assert cli.main(["shell"]) == 1
    assert "[shell_unavailable]" in capsys.readouterr().err


def test_bare_interactive_launch_prefers_the_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(cli.sys, "argv", ["jaenys"])
    monkeypatch.setattr(cli, "_stdin_is_interactive", lambda: True)
    monkeypatch.setattr(cli, "_run_shell", lambda _path: calls.append("shell") or 0)
    monkeypatch.setattr(cli, "run_console", lambda **_kwargs: calls.append("console") or 0)

    monkeypatch.setattr(cli, "_shell_available", lambda: True)
    assert cli.main() == 0
    monkeypatch.setattr(cli, "_shell_available", lambda: False)
    assert cli.main() == 0

    assert calls == ["shell", "console"]


def test_store_checks_run_in_the_background_and_block_other_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    primary, span, config = _project(tmp_path)
    _configure(config, primary, span, keywords=["line 2"])
    release = threading.Event()
    real_status = sqlite.status

    def slow_status(*args: Any, **kwargs: Any) -> Any:
        release.wait(timeout=10)
        return real_status(*args, **kwargs)

    monkeypatch.setattr("jaenys.shell.sqlite.status", slow_status)

    async def run() -> None:
        app = JaenysShell(config_path=config)
        async with app.run_test(size=(140, 45)) as pilot:
            await pilot.pause()
            assert app.busy is True
            assert _text(app, "#badge") == "CHECKING"
            await pilot.pause()
            app.run_command("/keywords add line 3")
            assert "Refused [shell_busy]" in _text(app, "#banner")
            app.run_command("/help")
            assert "/open PRIMARY SPAN" in _log(app)
            release.set()
            await _settle(pilot)
            assert app.busy is False
            assert _text(app, "#badge") == "NO SPAN LAYER"

    asyncio.run(run())
    assert json.loads(config.read_text(encoding="utf-8"))["keywords"] == ["line 2"]


def test_missing_primary_store_shows_its_own_badge(tmp_path: Path) -> None:
    config = tmp_path / "console.json"
    _configure(config, tmp_path / "typo.db", tmp_path / "span.db")

    async def script(app: JaenysShell, pilot: Any) -> None:
        assert _text(app, "#badge") == "PRIMARY MISSING"
        await _type(pilot, "/verify")
        assert "primary database not found" in _text(app, "#banner")

    _drive(config, script)


def test_unloadable_span_store_shows_drift_and_its_refusal(tmp_path: Path) -> None:
    primary, span, config = _project(tmp_path)
    _configure(config, primary, span)
    with closing(sqlite3.connect(span)) as conn:
        conn.execute(
            "CREATE TABLE sensitive_records (record_id INTEGER NOT NULL, copy_reason TEXT NOT NULL)"
        )
        conn.commit()

    async def script(app: JaenysShell, pilot: Any) -> None:
        # The status report now carries this refusal instead of raising, and
        # a damaged span file is not the same as no span layer.
        assert _text(app, "#badge") == "DRIFT"
        body = _text(app, "#status-body")
        assert "Refusal [redaction_drift]" in body
        assert "Status refused" not in body

    _drive(config, script)


def test_counts_the_store_could_not_produce_show_as_na(tmp_path: Path) -> None:
    primary, span, config = _project(tmp_path)
    _configure(config, primary, span, flag_column="is_sensitive")

    async def script(app: JaenysShell, pilot: Any) -> None:
        body = _text(app, "#status-body")
        assert "Refusal [primary_schema_missing]" in body
        assert "n/a" in body
        assert "None" not in body

    _drive(config, script)


def test_export_refuses_a_policy_derivation_would_refuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    primary, span, config = _project(tmp_path)
    _configure(config, primary, span, start_cues=["line 4"])
    monkeypatch.chdir(tmp_path)

    async def script(app: JaenysShell, pilot: Any) -> None:
        await _type(pilot, "/export")
        assert "Refused [console_end_cues_missing]" in _text(app, "#banner")

    _drive(config, script)
    assert not (tmp_path / "jaenys_derivation.py").exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_export_file_is_readable_by_its_owner_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    primary, span, config = _project(tmp_path)
    _configure(config, primary, span, keywords=["line 2"])
    monkeypatch.chdir(tmp_path)
    previous = os.umask(0o022)
    try:

        async def script(app: JaenysShell, pilot: Any) -> None:
            await _type(pilot, "/export")

        _drive(config, script)
    finally:
        os.umask(previous)
    assert stat.S_IMODE((tmp_path / "jaenys_derivation.py").stat().st_mode) == 0o600


def test_delete_key_removes_the_exact_selected_row(tmp_path: Path) -> None:
    primary, span, config = _project(tmp_path)
    _configure(config, primary, span, keywords=["Pin", "pin", " pin"])

    async def script(app: JaenysShell, pilot: Any) -> None:
        app.query_one("#tabs").active = "vocabulary-tab"
        await pilot.pause()
        table = app.query_one("#vocabulary", DataTable)
        table.focus()
        table.move_cursor(row=2)
        await pilot.press("delete")
        await pilot.pause()
        table.move_cursor(row=1)
        await pilot.press("delete")
        await pilot.pause()

    _drive(config, script)
    assert json.loads(config.read_text(encoding="utf-8"))["keywords"] == ["Pin"]


def test_mistyped_command_suggests_the_real_one(tmp_path: Path) -> None:
    primary, span, config = _project(tmp_path)
    _configure(config, primary, span)

    async def script(app: JaenysShell, pilot: Any) -> None:
        await _type(pilot, "/verfy")
        banner = _text(app, "#banner")
        assert "Refused [console_command_unknown]" in banner
        assert "Did you mean /verify?" in banner
        await _type(pilot, '/export "one two')
        assert "Refused [console_usage]" in _text(app, "#banner")

    _drive(config, script)


def test_open_and_mapping_point_out_a_schema_mismatch(tmp_path: Path) -> None:
    primary, span, config = _project(tmp_path)

    async def script(app: JaenysShell, pilot: Any) -> None:
        await _type(pilot, f'/open "{primary}" "{span}"')
        assert "Check:" not in _log(app)
        await _type(pilot, "/mapping text_column boddy")
        assert "Check: table records has no column boddy." in _log(app)
        await _type(pilot, "/mapping record_table tickets")
        assert "Check: the primary database has no table tickets." in _log(app)

    _drive(config, script)


def test_open_saves_absolute_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    primary, span, config = _project(tmp_path)
    monkeypatch.chdir(tmp_path)

    async def script(app: JaenysShell, pilot: Any) -> None:
        await _type(pilot, "/open primary.db span.db")

    _drive(config, script)
    saved = json.loads(config.read_text(encoding="utf-8"))
    assert Path(saved["primary_db"]) == primary
    assert Path(saved["span_db"]) == span


def test_export_leaves_out_a_timestamp_column_the_policy_never_reads(tmp_path: Path) -> None:
    primary, span, config = _project(tmp_path)
    _configure(config, primary, span, timestamp_column="sent_at", keywords=["line 2"])
    app = JaenysShell(config_path=config)

    snippet = _export_snippet(app.project)

    assert "TIMESTAMP_COLUMN = None" in snippet
    assert "ORDER_KEYS = ('record_id',)" in snippet

    _configure(
        config,
        primary,
        span,
        timestamp_column="sent_at",
        start_cues=["line 4"],
        end_cues=["line 5"],
    )
    timed = _export_snippet(JaenysShell(config_path=config).project)
    assert "TIMESTAMP_COLUMN = 'sent_at'" in timed
