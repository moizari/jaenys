"""CLI refusal paths: console config errors, inspect reports, and bare launches."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

import jaenys.cli as cli_module
from jaenys import RedactionDriftError
from jaenys.cli import main


class _NonInteractiveStdin:
    """Stand-in for a piped or closed stdin."""

    def isatty(self) -> bool:
        return False


class _BrokenStdin:
    """Stand-in for a stream that was closed before startup."""

    def isatty(self) -> bool:
        raise ValueError("I/O operation on closed file")


def test_version_flag_reports_installed_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["--version"])

    assert raised.value.code == 0
    assert capsys.readouterr().out == f"jaenys {cli_module.__version__}\n"


def test_console_with_corrupt_config_refuses_without_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / ".jaenys.json"
    config.write_text("{not json", encoding="utf-8")

    exit_code = main(["console", "--console-config", str(config)])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "console_config_invalid" in captured.err
    assert "Traceback" not in captured.err


def test_derive_show_terms_without_dry_run_is_a_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    primary = tmp_path / "primary.db"
    span = tmp_path / "span.db"
    conn = sqlite3.connect(primary)
    conn.execute(
        "CREATE TABLE records (record_id INTEGER PRIMARY KEY, text TEXT NOT NULL, "
        "sensitive INTEGER NOT NULL DEFAULT 0)"
    )
    conn.execute("INSERT INTO records (text) VALUES ('line one')")
    conn.commit()
    conn.close()
    config = tmp_path / ".jaenys.json"
    config.write_text(
        json.dumps({"primary_db": str(primary), "span_db": str(span), "keywords": ["line"]}),
        encoding="utf-8",
    )

    # Without --dry-run the flag used to be ignored and derive published.
    with pytest.raises(SystemExit) as raised:
        main(["derive", "--show-terms", "--console-config", str(config)])

    assert raised.value.code == 2
    assert "--dry-run" in capsys.readouterr().err
    assert not span.exists()


def test_inspect_with_missing_flag_column_reports_and_exits_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    primary = tmp_path / "primary.db"
    span = tmp_path / "span.db"
    span.touch()
    conn = sqlite3.connect(primary)
    conn.execute("CREATE TABLE records (record_id INTEGER PRIMARY KEY, body TEXT NOT NULL)")
    conn.commit()
    conn.close()

    exit_code = main(["inspect", "--primary-db", str(primary), "--span-db", str(span)])

    captured = capsys.readouterr()
    assert exit_code == 1
    report = json.loads(captured.out)
    assert "sensitive" in report["inspection"]["missing_primary_fields"]


def test_template_with_unwritable_output_refuses_without_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "no_such_dir" / "mapping.json"

    exit_code = main(["template", "--output", str(output)])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "template_output_unwritable" in captured.err
    assert "Traceback" not in captured.err


def test_template_with_invalid_path_refuses_without_traceback(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(["template", "--output", "bad\x00path.json"])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "template_output_unwritable" in captured.err
    assert "Traceback" not in captured.err


def test_template_never_overwrites_an_existing_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "mapping.json"
    output.write_text("keep this\n", encoding="utf-8")

    exit_code = main(["template", "--output", str(output)])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "template_output_exists" in captured.err
    assert output.read_text(encoding="utf-8") == "keep this\n"


def test_mapping_with_invalid_utf8_refuses_without_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mapping = tmp_path / "mapping.json"
    mapping.write_bytes(b"\xff")

    exit_code = main(
        [
            "status",
            "--primary-db",
            str(tmp_path / "primary.db"),
            "--span-db",
            str(tmp_path / "span.db"),
            "--mapping",
            str(mapping),
        ]
    )

    assert exit_code == 1
    assert "not valid UTF-8 JSON" in capsys.readouterr().err


def test_mapping_with_duplicate_fields_refuses_without_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mapping = tmp_path / "mapping.json"
    mapping.write_text(
        '{"record_table":"records","record_table":"other_records"}',
        encoding="utf-8",
    )

    exit_code = main(
        [
            "status",
            "--primary-db",
            str(tmp_path / "primary.db"),
            "--span-db",
            str(tmp_path / "span.db"),
            "--mapping",
            str(mapping),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "not valid JSON" in captured.err
    assert "Traceback" not in captured.err


def test_mapping_read_error_refuses_without_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = main(
        [
            "status",
            "--primary-db",
            str(tmp_path / "primary.db"),
            "--span-db",
            str(tmp_path / "span.db"),
            "--mapping",
            str(tmp_path),
        ]
    )

    assert exit_code == 1
    assert "cannot read mapping file" in capsys.readouterr().err


def test_template_uses_exclusive_creation_when_file_appears_during_open(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "mapping.json"
    original_open = Path.open

    def raced_open(path: Path, mode: str = "r", *args: object, **kwargs: object):
        if path == output and mode == "x" and not output.exists():
            output.write_text("created by another process\n", encoding="utf-8")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", raced_open)

    exit_code = main(["template", "--output", str(output)])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "template_output_exists" in captured.err
    assert output.read_text(encoding="utf-8") == "created by another process\n"


def test_template_removes_partial_file_after_write_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "mapping.json"

    def fail_dump(value: object, handle: object, **_kwargs: object) -> None:
        handle.write('{"partial":')  # type: ignore[attr-defined]
        raise OSError("synthetic disk failure")

    monkeypatch.setattr(cli_module.json, "dump", fail_dump)

    exit_code = main(["template", "--output", str(output)])

    assert exit_code == 1
    assert "template_output_unwritable" in capsys.readouterr().err
    assert not output.exists()


def test_bare_launch_with_non_tty_stdin_refuses(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["jaenys"])
    monkeypatch.setattr(sys, "stdin", _NonInteractiveStdin())

    exit_code = main(None)

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "database_paths_missing" in captured.err


def test_bare_launch_with_broken_stdin_refuses(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["jaenys"])
    monkeypatch.setattr(sys, "stdin", _BrokenStdin())

    exit_code = main(None)

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "database_paths_missing" in captured.err


def test_bare_launch_with_devnull_stdin_refuses_as_subprocess() -> None:
    """A bare run with stdin attached to a null device must not look interactive.

    On Windows, msvcrt reports a character device (NUL included) as a tty,
    which is exactly what a scheduled task or service commonly attaches as
    stdin: this drives the real console-launch decision end to end, not a
    faked stdin object.
    """
    src_dir = str(Path(__file__).resolve().parent.parent / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = src_dir

    result = subprocess.run(
        [sys.executable, "-m", "jaenys"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )

    assert result.returncode == 1
    assert "database_paths_missing" in result.stderr


def test_old_textual_falls_back_to_the_plain_console(monkeypatch: pytest.MonkeyPatch) -> None:
    from jaenys import cli

    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda _name: object())
    monkeypatch.setattr(cli.importlib.metadata, "version", lambda _name: "0.47.1")
    assert cli._shell_available() is False
    monkeypatch.setattr(cli.importlib.metadata, "version", lambda _name: "8.2.0")
    assert cli._shell_available() is True
    monkeypatch.setattr(cli.importlib.metadata, "version", lambda _name: "unknown")
    assert cli._shell_available() is False


def test_shell_import_failure_falls_back_to_the_plain_console(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from jaenys import cli

    calls: list[str] = []

    def broken_shell(_path: object) -> int:
        raise RedactionDriftError("broken", code="shell_unavailable")

    monkeypatch.setattr(cli.sys, "argv", ["jaenys"])
    monkeypatch.setattr(cli, "_stdin_is_interactive", lambda: True)
    monkeypatch.setattr(cli, "_shell_available", lambda: True)
    monkeypatch.setattr(cli, "_run_shell", broken_shell)
    monkeypatch.setattr(cli, "run_console", lambda **_kwargs: calls.append("console") or 0)

    assert cli.main() == 0
    assert calls == ["console"]
    assert "jaenys[shell]" in capsys.readouterr().out


def _saved_project(tmp_path: Path, **settings: object) -> tuple[Path, Path, Path]:
    """A primary store plus a console configuration that points at it."""

    primary = tmp_path / "primary.db"
    span = tmp_path / "span.db"
    conn = sqlite3.connect(primary)
    conn.execute(
        "CREATE TABLE tickets (ticket_id INTEGER PRIMARY KEY, body TEXT NOT NULL, "
        "hold INTEGER NOT NULL DEFAULT 0)"
    )
    conn.executemany("INSERT INTO tickets (body) VALUES (?)", [("line one",), ("line two",)])
    conn.commit()
    conn.close()
    config = tmp_path / "console.json"
    config.write_text(
        json.dumps(
            {
                "primary_db": str(primary),
                "span_db": str(span),
                "record_table": "tickets",
                "record_id_column": "ticket_id",
                "flag_column": "hold",
                "text_column": "body",
                "keywords": ["two"],
                **settings,
            }
        ),
        encoding="utf-8",
    )
    return primary, span, config


def _use_default_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: Path | None
) -> Path:
    """Point the per-user configuration at a temp folder, optionally filled."""

    config_root = tmp_path / "user-config"
    default = config_root / ("Jaenys" if os.name == "nt" else "jaenys") / "config.json"
    monkeypatch.setenv("APPDATA" if os.name == "nt" else "XDG_CONFIG_HOME", str(config_root))
    if source is not None:
        default.parent.mkdir(parents=True)
        default.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    return default


def test_status_and_inspect_check_the_saved_project(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _primary, span, config = _saved_project(tmp_path)

    # Not derived yet: the saved project is found and refuses, exit 1.
    assert main(["status", "--console-config", str(config)]) == 1
    assert json.loads(capsys.readouterr().out)["refusal_code"] == "span_layer_unavailable"

    assert main(["derive", "--console-config", str(config)]) == 0
    capsys.readouterr()

    # The saved table and column names apply, so no --mapping file is needed.
    assert main(["status", "--console-config", str(config)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["layers_in_sync"] is True
    assert report["primary_db"]["flagged"] == 1
    assert Path(report["span_db"]["path"]) == span.resolve()

    assert main(["inspect", "--console-config", str(config)]) == 0
    assert json.loads(capsys.readouterr().out)["mapping"]["record_table"] == "tickets"


def test_project_flag_reads_the_default_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _primary, _span, config = _saved_project(tmp_path)
    default = _use_default_config(tmp_path, monkeypatch, None)

    # No saved project yet: say so, and do not fall back to anything else.
    assert main(["status", "--project"]) == 1
    assert "console_project_missing" in capsys.readouterr().err

    default.parent.mkdir(parents=True)
    default.write_text(config.read_text(encoding="utf-8"), encoding="utf-8")
    assert main(["derive"]) == 0
    capsys.readouterr()
    assert main(["status", "--project"]) == 0
    assert json.loads(capsys.readouterr().out)["layers_in_sync"] is True


def test_status_without_stores_still_refuses_and_names_the_project_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # A saved project is never picked up implicitly: a deploy gate checks
    # what its command line names.
    _primary, _span, config = _saved_project(tmp_path)
    _use_default_config(tmp_path, monkeypatch, config)

    assert main(["status"]) == 1

    captured = capsys.readouterr()
    assert "database_paths_missing" in captured.err
    assert "--project" in captured.err


def test_summary_prints_a_table_and_keeps_the_exit_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    primary, span, config = _saved_project(tmp_path)
    mapping = tmp_path / "mapping.json"
    mapping.write_text(
        json.dumps(
            {"record_table": "tickets", "record_id_column": "ticket_id", "flag_column": "hold"}
        ),
        encoding="utf-8",
    )
    stores = ["--primary-db", str(primary), "--span-db", str(span), "--mapping", str(mapping)]

    assert main(["status", "--summary", *stores]) == 1
    refused = capsys.readouterr().out
    assert refused.startswith("NOT IN SYNC. Serving refuses.")
    assert "Refusal [span_layer_unavailable]" in refused

    assert main(["derive", "--console-config", str(config)]) == 0
    capsys.readouterr()
    assert main(["status", "--summary", *stores]) == 0
    healthy = capsys.readouterr().out
    assert healthy.startswith("IN SYNC. Safe to serve.")
    assert "Records                    2" in healthy
    assert "{" not in healthy and "line two" not in healthy


@pytest.mark.parametrize(
    "arguments",
    [
        ["derive", "--primary-db", "other.db", "--span-db", "other-span.db"],
        ["derive", "--mapping", "mapping.json"],
        ["status", "--dry-run", "--primary-db", "p.db", "--span-db", "s.db"],
        ["status", "--output", "out.json", "--primary-db", "p.db", "--span-db", "s.db"],
        ["inspect", "--summary", "--primary-db", "p.db", "--span-db", "s.db"],
        ["template", "--output", "out.json", "--project"],
        ["status", "--project", "--primary-db", "p.db"],
        ["status", "--project", "--mapping", "mapping.json"],
    ],
)
def test_an_option_another_command_owns_is_a_usage_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
) -> None:
    # "derive --primary-db other.db" used to publish to the saved project
    # while the caller believed they had named the stores.
    _primary, span, config = _saved_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    if arguments[0] == "derive":
        arguments = [*arguments, "--console-config", str(config)]

    with pytest.raises(SystemExit) as raised:
        main(arguments)

    assert raised.value.code == 2
    assert "usage:" in capsys.readouterr().err
    assert not span.exists()
    assert not (tmp_path / "out.json").exists()


@pytest.mark.parametrize("command", ["status", "inspect", "derive"])
def test_a_named_configuration_file_must_exist(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    missing = tmp_path / "typo.json"

    assert main([command, "--console-config", str(missing)]) == 1

    captured = capsys.readouterr()
    assert "console_project_missing" in captured.err
    assert "no configuration file" in captured.err
    assert not missing.exists()


@pytest.mark.parametrize(
    "content", [None, "{not json", "[]", '{"record_tabel": "tickets"}', b"\xff\xfe"]
)
def test_mapping_file_errors_carry_their_own_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], content: str | bytes | None
) -> None:
    mapping = tmp_path / "mapping.json"
    if isinstance(content, bytes):
        mapping.write_bytes(content)
    elif content is not None:
        mapping.write_text(content, encoding="utf-8")

    exit_code = main(
        ["status", "--primary-db", "p.db", "--span-db", "s.db", "--mapping", str(mapping)]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.err.startswith("[mapping_file_invalid]")


@pytest.mark.parametrize("option", ["--primary-db", "--span-db", "--mapping", "--console-config"])
@pytest.mark.parametrize("command", ["status", "derive"])
def test_an_empty_option_value_is_a_usage_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
    option: str,
) -> None:
    # An unset variable in a script arrives as an empty string. It used to
    # count as "not given", so derive published to the saved project.
    _primary, span, config = _saved_project(tmp_path)
    _use_default_config(tmp_path, monkeypatch, config)

    with pytest.raises(SystemExit) as raised:
        main([command, option, ""])

    assert raised.value.code == 2
    assert f"{option} was given an empty value" in capsys.readouterr().err
    assert not span.exists()


def test_summary_survives_a_path_the_output_encoding_cannot_hold(tmp_path: Path) -> None:
    folder = tmp_path / "\u0631\u06cc\u06a9\u0627\u0631\u0688"
    folder.mkdir()
    _primary, _span, config = _saved_project(folder)
    assert main(["derive", "--console-config", str(config)]) == 0

    result = subprocess.run(
        [sys.executable, "-m", "jaenys", "status", "--summary", "--console-config", str(config)],
        capture_output=True,
        env={**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"},
        check=False,
    )

    assert result.stderr == b""
    assert result.stdout.startswith(b"IN SYNC")
    assert b"\\u0631" in result.stdout
    assert result.returncode == 0
