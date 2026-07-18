"""Command-line tools for a SQLite primary/span store pair.

The default ``status`` command prints a counts-only readiness report.
``inspect`` reports mapping and schema fit, ``template`` writes a mapping
file, ``derive`` previews or publishes the configured policy, ``console``
opens the plain guided setup, and ``shell`` opens the full-screen shell from
the ``shell`` extra. None of these commands prints record content.

Status and inspect take the stores either as ``--primary-db`` and
``--span-db`` or, with ``--project`` or ``--console-config``, from the
project the console or shell saved.

Status and inspect exit 0 only when the stores are healthy (the primary
store exists and the layers verify in sync). Any refusal exits 1 so shell
pipelines like ``python -m jaenys ... && deploy`` fail closed.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.metadata
import importlib.util
import io
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

from . import __version__
from .console import ConsoleConfig, JaenysConsole, run_console, status_summary
from .core import SchemaMapping, RedactionDriftError, refusal_details
from .sql import sqlite

if os.name == "nt":
    import msvcrt
else:
    msvcrt = None  # type: ignore[assignment]

__all__ = ["main"]


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _stdin_is_interactive() -> bool:
    """Report whether stdin is a real interactive console.

    isatty() alone is not enough on Windows: msvcrt reports any character
    device as a tty, and NUL is a character device, so a bare run with
    stdin attached to NUL (common for scheduled tasks and services) would
    otherwise look interactive. GetConsoleMode only succeeds on an actual
    console handle, so it is the reliable check there.
    """
    stdin = sys.stdin
    if stdin is None:
        return False
    try:
        interactive = stdin.isatty()
    except Exception:
        return False
    if not interactive:
        return False
    if os.name != "nt":
        return True
    try:
        handle = msvcrt.get_osfhandle(stdin.fileno())
    except (OSError, ValueError, AttributeError):
        # No usable file descriptor behind this stdin (for example a fake
        # or in-memory stream): trust isatty() rather than guess.
        return True
    mode = ctypes.c_uint32()
    try:
        return bool(
            ctypes.windll.kernel32.GetConsoleMode(
                ctypes.c_void_p(handle),
                ctypes.byref(mode),
            )
        )
    except Exception:
        return False


SHELL_HINT = "The full-screen shell is available with pip install 'jaenys[shell]'."


# The oldest Textual release the shell is tested against; pyproject's shell
# extra pins the same floor.
MIN_TEXTUAL = (8, 2)


def _release_tuple(version: str) -> tuple[int, ...] | None:
    numbers: list[int] = []
    for piece in version.split(".")[:2]:
        digits = ""
        for character in piece:
            if not character.isdigit():
                break
            digits += character
        if not digits:
            return None
        numbers.append(int(digits))
    return tuple(numbers) if numbers else None


def _shell_available() -> bool:
    """Report whether a supported Textual release is installed.

    Finding any Textual is not enough: an older release installed outside
    the shell extra can lack the APIs the shell uses, and the bare command
    should then fall back to the plain console instead of failing.
    """

    try:
        if importlib.util.find_spec("textual") is None:
            return False
        release = _release_tuple(importlib.metadata.version("textual"))
    except Exception:
        return False
    return release is not None and release >= MIN_TEXTUAL


def _run_shell(config_path: str | None) -> int:
    if not _shell_available():
        raise RedactionDriftError(
            "the shell needs Textual 8.2 or newer, which the shell extra installs",
            code="shell_unavailable",
        )
    try:
        from .shell import run_shell
    except ImportError:
        raise RedactionDriftError(
            "the installed Textual could not load the shell",
            code="shell_unavailable",
        ) from None
    return run_shell(config_path=config_path)


def _no_prompt(_prompt: str) -> str:
    raise EOFError


def _saved_project(config_path: str | None) -> JaenysConsole:
    """Load the saved project for a command that must not prompt.

    A path the caller named has to exist. The console and shell create a
    missing file, which is right for setup, but a mistyped path here would
    otherwise read as "no project configured" and hide the real mistake.
    """

    if config_path is not None and not Path(config_path).exists():
        raise RedactionDriftError(
            f"no configuration file at {config_path}; check the path, or create it "
            f"with jaenys console --console-config {config_path}",
            code="console_project_missing",
        )
    return JaenysConsole(config_path=config_path, input_fn=_no_prompt, output=io.StringIO())


def _saved_stores(config_path: str | None) -> ConsoleConfig:
    """Return the saved project's settings for a status or inspect run."""

    project = _saved_project(config_path)
    if not project.config.primary_db or not project.config.span_db:
        raise RedactionDriftError(
            f"no project is saved in {project.config_path}; run jaenys console or "
            "jaenys shell to set one up, or pass --primary-db and --span-db",
            code="console_project_missing",
        )
    project._require_project()
    return project.config


def _derive(
    config_path: str | None, *, dry_run: bool, show_terms: bool
) -> tuple[dict[str, Any], bool]:
    """Preview or publish the console policy without prompting.

    Policy terms stay out of the output unless ``show_terms`` is set, because
    this command is meant for CI, whose logs are often shared.
    """

    project = _saved_project(config_path)
    if dry_run:
        return {"dry_run": True, **project.preview_report(include_terms=show_terms)}, True
    rebuild = project.publish()
    final = sqlite.status(
        project.config.primary_db, project.config.span_db, mapping=project.config.mapping()
    )
    in_sync = final.get("layers_in_sync") is True
    return {
        "dry_run": False,
        "flagged_records": rebuild.flagged_records,
        "span_members": rebuild.span_members,
        "sessions": rebuild.sessions,
        "layers_in_sync": in_sync,
    }, in_sync


def _load_mapping_overrides(mapping_path: str | None) -> dict[str, Any]:
    if mapping_path is None:
        return {}
    try:
        with open(mapping_path, encoding="utf-8") as handle:
            data = json.load(handle, object_pairs_hook=_unique_json_object)
    except UnicodeError:
        raise RedactionDriftError(
            f"{mapping_path} is not valid UTF-8 JSON", code="mapping_file_invalid"
        ) from None
    except (json.JSONDecodeError, RecursionError, ValueError):
        raise RedactionDriftError(
            f"{mapping_path} is not valid JSON", code="mapping_file_invalid"
        ) from None
    except OSError:
        raise RedactionDriftError(
            f"cannot read mapping file {mapping_path}", code="mapping_file_invalid"
        ) from None
    if not isinstance(data, dict):
        raise RedactionDriftError(
            f"{mapping_path} must contain a JSON object of field overrides.",
            code="mapping_file_invalid",
        )
    return data


def _build_mapping(overrides: dict[str, Any]) -> SchemaMapping:
    try:
        return SchemaMapping(**overrides)
    except TypeError as exc:
        raise RedactionDriftError(
            f"unknown SchemaMapping field(s) in mapping file: {exc}",
            code="mapping_file_invalid",
        ) from None


# Which commands each option belongs to. An option passed to another command
# is a usage error: silently ignoring "derive --primary-db other.db" would
# publish to the saved project while the caller believes they named the stores.
_OPTION_COMMANDS: dict[str, tuple[str, ...]] = {
    "primary_db": ("status", "inspect"),
    "span_db": ("status", "inspect"),
    "mapping": ("status", "inspect"),
    "project": ("status", "inspect"),
    "summary": ("status",),
    "output": ("template",),
    "console_config": ("status", "inspect", "derive", "console", "shell"),
    "dry_run": ("derive",),
    "show_terms": ("derive",),
}


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="jaenys",
        description=(
            "Check a SQLite primary/span store pair for redaction drift and "
            "print a counts-only readiness report: record and flag counts, "
            "visible/blur/hidden breakdown, and layer-sync state. Fail-closed: "
            "exits 0 only when both stores are found and the layers verify "
            "in sync."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "command",
        nargs="?",
        choices=("status", "inspect", "template", "derive", "console", "shell"),
        help=(
            "status is the default. derive previews or publishes the configured policy. "
            "console opens the plain guided setup; shell opens the full-screen shell."
        ),
    )
    parser.add_argument("--primary-db", help="Path to the primary SQLite store.")
    parser.add_argument("--span-db", help="Path to the span-derivation SQLite store.")
    parser.add_argument(
        "--project",
        action="store_true",
        help=(
            "With status or inspect: check the project the console or shell saved, "
            "its stores and its table and column names, so no paths are needed."
        ),
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="With status: print a short table for reading, not the JSON report.",
    )
    parser.add_argument(
        "--mapping",
        default=None,
        help=(
            "Optional path to a JSON file of SchemaMapping field overrides "
            '(e.g. {"record_table": "tickets"}). Unknown keys are an error.'
        ),
    )
    parser.add_argument(
        "--output",
        help="Output path for the template command. Existing files are not overwritten.",
    )
    parser.add_argument(
        "--console-config",
        default=None,
        help=(
            "Configuration path shared by the console, shell, and derive commands. "
            "Defaults to the user config directory. With status or inspect it "
            "selects that saved project, like --project."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="With derive: report counts and ids without writing either store.",
    )
    parser.add_argument(
        "--show-terms",
        action="store_true",
        help=(
            "With derive --dry-run: name each keyword and cue next to its hit count. "
            "By default the counts are listed in configured order without the terms."
        ),
    )
    args = parser.parse_args(argv)
    if args.show_terms and not args.dry_run:
        # Ignoring the flag would turn "derive --show-terms", meant as a
        # preview, into a write to both stores.
        parser.error("--show-terms only works with --dry-run; add --dry-run to preview")
    command = args.command or "status"
    for option in _OPTION_COMMANDS:
        if getattr(args, option) == "":
            # An unset variable in a script arrives as an empty string. Reading
            # it as "not given" would run against the wrong stores.
            parser.error(f"--{option.replace('_', '-')} was given an empty value")
    for option, commands in _OPTION_COMMANDS.items():
        if getattr(args, option) and command not in commands:
            flag = "--" + option.replace("_", "-")
            parser.error(f"{flag} does not apply to {command}; it works with {', '.join(commands)}")
    if command in ("status", "inspect") and (args.project or args.console_config):
        for option in ("primary_db", "span_db", "mapping"):
            if getattr(args, option):
                flag = "--" + option.replace("_", "-")
                parser.error(
                    f"{flag} cannot be combined with --project or --console-config; "
                    "the saved project already names its stores and columns"
                )
    return args


def _escape_unencodable_output() -> None:
    """Escape characters the output encoding cannot hold instead of crashing.

    Redirected output on Windows uses the legacy code page, and the reports
    name database paths, which may hold any script.
    """

    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        try:
            reconfigure(errors="backslashreplace")
        except (OSError, ValueError):
            pass


def main(argv: Sequence[str] | None = None) -> int:
    _escape_unencodable_output()
    try:
        if argv is None and len(sys.argv) == 1:
            # Auto-launch the console only on a real terminal.  A piped or
            # cron bare run must fall through to parsing, hit the
            # database_paths_missing refusal, and exit 1: an interactive
            # console that EOFs and exits 0 would pass a deploy gate having
            # verified nothing.
            if _stdin_is_interactive():
                if _shell_available():
                    try:
                        return _run_shell(None)
                    except RedactionDriftError as exc:
                        if exc.code != "shell_unavailable":
                            raise
                print(SHELL_HINT)
                return run_console()
        args = _parse_args(argv)
        if args.command == "console":
            return run_console(config_path=args.console_config)
        if args.command == "shell":
            return _run_shell(args.console_config)
        if args.command == "derive":
            derived, healthy = _derive(
                args.console_config, dry_run=args.dry_run, show_terms=args.show_terms
            )
            print(json.dumps(derived, indent=2, sort_keys=True))
            return 0 if healthy else 1
        if args.command == "template":
            if not args.output:
                raise RedactionDriftError(
                    "template requires --output", code="template_output_missing"
                )
            output = Path(args.output)
            created = False
            completed = False
            try:
                with output.open("x", encoding="utf-8", newline="\n") as handle:
                    created = True
                    json.dump(asdict(SchemaMapping()), handle, indent=2, sort_keys=True)
                    handle.write("\n")
                completed = True
            except FileExistsError:
                raise RedactionDriftError(
                    f"template output {output} already exists", code="template_output_exists"
                ) from None
            except (OSError, ValueError):
                raise RedactionDriftError(
                    f"cannot write template output {output}",
                    code="template_output_unwritable",
                ) from None
            finally:
                if created and not completed:
                    try:
                        output.unlink(missing_ok=True)
                    except OSError:
                        pass
            print(json.dumps({"mapping_template": str(output)}, sort_keys=True))
            return 0
        if args.project or args.console_config:
            saved = _saved_stores(args.console_config)
            primary_db, span_db, mapping = saved.primary_db, saved.span_db, saved.mapping()
        else:
            if not args.primary_db or not args.span_db:
                raise RedactionDriftError(
                    "status and inspect require --primary-db and --span-db, or --project "
                    "to check the project the console or shell saved",
                    code="database_paths_missing",
                )
            primary_db, span_db = args.primary_db, args.span_db
            mapping = _build_mapping(_load_mapping_overrides(args.mapping))
        report = (
            sqlite.inspect(primary_db, span_db, mapping=mapping)
            if args.command == "inspect"
            else sqlite.status(primary_db, span_db, mapping=mapping)
        )
    except RedactionDriftError as exc:
        details = refusal_details(exc)
        print(f"[{details['code']}] {exc}", file=sys.stderr)
        return 1
    # The report itself can carry a failure (missing primary store, missing
    # record table, layers out of sync).  A health check that prints the
    # problem but exits 0 passes `... && deploy`-style scripting silently.
    healthy = "error" not in report.get("primary_db", {}) and report.get("layers_in_sync") is True
    if args.summary:
        print("IN SYNC. Safe to serve." if healthy else "NOT IN SYNC. Serving refuses.")
        for line in status_summary(report):
            print(line)
    else:
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if healthy else 1
