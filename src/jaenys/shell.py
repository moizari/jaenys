"""Full-screen shell for a SQLite Jaenys project, built on Textual.

Install it with the ``shell`` extra (``pip install 'jaenys[shell]'``). The
engine itself keeps zero runtime dependencies; nothing outside this module
imports Textual.

The shell is a front end over the functions the plain console and the CLI
already use. Settings, derivation, publishing, and status all go through
:class:`jaenys.console.JaenysConsole` and :mod:`jaenys.sql.sqlite`, and the
two interfaces share one settings file. The shell shows counts, record ids,
paths, and the configured policy terms. It never shows record text.
"""

from __future__ import annotations

import io
import os
import shlex
import sys
from functools import partial
from pathlib import Path
from typing import Any, Callable

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.command import DiscoveryHit, Hit, Hits, Provider
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    DataTable,
    Footer,
    Input,
    Label,
    RichLog,
    Static,
    TabbedContent,
    TabPane,
)

from .console import JaenysConsole, status_summary, unknown_command
from .core import RedactionDriftError, refusal_details
from .sql import sqlite

__all__ = ["JaenysShell", "run_shell"]

COMMANDS: tuple[tuple[str, str], ...] = (
    ("/open PRIMARY SPAN", "set the primary and span database paths"),
    ("/mapping [FIELD VALUE]", "show or change a table or column name"),
    ("/keywords add|list|remove TEXT", "manage standalone-sensitive terms"),
    ("/cues start|end add|list|remove TEXT", "manage session cues"),
    ("/timeout set MINUTES|clear", "set the optional inactivity timeout"),
    ("/preview", "derive counts without writing data"),
    ("/derive", "confirm and publish a paired rebuild"),
    ("/verify", "check that the published layers are in sync"),
    ("/status", "refresh the counts dashboard"),
    ("/export [PATH]", "write the policy as a Python derivation snippet"),
    ("/save", "save the configuration now"),
    ("/help", "list commands"),
    ("/quit", "leave the shell"),
)
MAPPING_FIELDS = (
    "record_table",
    "record_id_column",
    "flag_column",
    "text_column",
    "timestamp_column",
)
DEFAULT_EXPORT_PATH = "jaenys_derivation.py"
_ID_PREVIEW_NOTE = "ids only, first 50"


def _no_prompt(_prompt: str) -> str:
    raise EOFError


def _split_arguments(text: str) -> list[str]:
    """Split command arguments, keeping quoted paths with spaces together."""

    try:
        parts = shlex.split(text, posix=os.name != "nt")
    except ValueError:
        raise RedactionDriftError(
            "unbalanced quotes in the command arguments", code="console_usage"
        ) from None
    return [
        part[1:-1] if len(part) >= 2 and part[0] == part[-1] and part[0] in "\"'" else part
        for part in parts
    ]


def _id_list(ids: list[int], omitted: int) -> str:
    if not ids:
        return "none"
    shown = ", ".join(str(record_id) for record_id in ids)
    return f"{shown} and {omitted} more" if omitted else shown


def _export_snippet(project: JaenysConsole) -> str:
    """Render the configured policy as a runnable derivation module."""

    config = project.config
    time_ordered = bool(config.timestamp_column and config.start_cues)
    order_keys = (
        (config.timestamp_column, config.record_id_column)
        if time_ordered
        else (config.record_id_column,)
    )
    lines = [
        '"""Derivation policy exported from the Jaenys shell.',
        "",
        "Read the rows from the primary store in the order named by ORDER_KEYS,",
        "then publish with sqlite.rebuild_layers. Add callables at the marked",
        "spots for anything a word list cannot express.",
        '"""',
        "",
        "from jaenys import SchemaMapping",
        "from jaenys.derivation import CueSessionDeriver, KeywordDetector, derive_layers",
        "from jaenys.sql import sqlite",
        "",
        f"PRIMARY_DB = {config.primary_db!r}",
        f"SPAN_DB = {config.span_db!r}",
        "MAPPING = SchemaMapping(",
        f"    record_table={config.record_table!r},",
        f"    record_id_column={config.record_id_column!r},",
        f"    flag_column={config.flag_column!r},",
        ")",
        f"TEXT_COLUMN = {config.text_column!r}",
        f"TIMESTAMP_COLUMN = {(config.timestamp_column if time_ordered else None)!r}",
        f"ORDER_KEYS = {order_keys!r}",
        "",
    ]
    if config.keywords:
        lines += [
            "detector = KeywordDetector(",
            f"    keywords={tuple(config.keywords)!r},",
            "    extra=None,  # optional: a callable taking the row text, returning bool",
            ")",
        ]
    else:
        lines += ["detector = None  # no keywords configured; live flags are preserved"]
    if config.start_cues:
        lines += [
            "deriver = CueSessionDeriver(",
            f"    start_cues={tuple(config.start_cues)!r},",
            f"    end_cues={tuple(config.end_cues)!r},",
            f"    timeout_minutes={config.timeout_minutes!r},",
            "    is_start=None,  # optional: a callable taking the row text, returning bool",
            "    is_end=None,  # optional: a callable taking the row text, returning bool",
            ")",
        ]
    else:
        lines += ["deriver = None  # no session cues configured"]
    lines += [
        "",
        "",
        "def derive(rows):",
        '    """Derive both layers from rows already sorted by ORDER_KEYS."""',
        "",
        "    return derive_layers(",
        "        rows,",
        "        detector=detector,",
        "        deriver=deriver,",
        "        id_key=MAPPING.record_id_column,",
        "        text_key=TEXT_COLUMN,",
        "        at_key=TIMESTAMP_COLUMN,",
        "        flag_key=MAPPING.flag_column,",
        "        order_keys=ORDER_KEYS,",
        "    )",
        "",
        "",
        "def publish(rows):",
        '    """Derive and publish a verified paired rebuild."""',
        "",
        "    return sqlite.rebuild_layers(PRIMARY_DB, SPAN_DB, derive(rows), mapping=MAPPING)",
        "",
    ]
    return "\n".join(lines)


class ShellCommands(Provider):
    """Command palette entries for the slash commands."""

    async def discover(self) -> Hits:
        shell = self.app
        if not isinstance(shell, JaenysShell):
            return
        for usage, help_text in COMMANDS:
            yield DiscoveryHit(usage, partial(shell.palette_command, usage), help=help_text)

    async def search(self, query: str) -> Hits:
        shell = self.app
        if not isinstance(shell, JaenysShell):
            return
        matcher = self.matcher(query)
        for usage, help_text in COMMANDS:
            score = matcher.match(usage)
            if score > 0:
                yield Hit(
                    score,
                    matcher.highlight(usage),
                    partial(shell.palette_command, usage),
                    help=help_text,
                )


class ConfirmDerive(ModalScreen[bool]):
    """Ask before a rebuild rewrites both layers and the drift witness."""

    BINDINGS = [Binding("escape", "cancel", "Cancel")]
    DEFAULT_CSS = """
    ConfirmDerive {
        align: center middle;
    }
    ConfirmDerive #dialog {
        width: 64;
        height: auto;
        border: thick $error;
        background: $surface;
        padding: 1 2;
    }
    ConfirmDerive Label {
        width: 100%;
    }
    ConfirmDerive #buttons {
        height: auto;
        margin-top: 1;
        align-horizontal: right;
    }
    ConfirmDerive Button {
        margin-left: 2;
    }
    """

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Label(
                "Rewrite the flag layer, the span store, and the drift witness from "
                "the current policy? Serving refuses until the rebuild verifies."
            )
            with Horizontal(id="buttons"):
                yield Button("Cancel", variant="primary", id="cancel")
                yield Button("Rebuild", variant="error", id="confirm")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "confirm")

    def action_cancel(self) -> None:
        self.dismiss(False)


class JaenysShell(App[int]):
    """Status dashboard, policy editor, dry-run preview, and log."""

    TITLE = "Jaenys"
    COMMANDS = App.COMMANDS | {ShellCommands}
    BINDINGS = [
        Binding("ctrl+q", "quit", "Quit"),
        Binding("f5", "refresh", "Refresh"),
        Binding("f1", "help", "Help"),
    ]
    CSS = """
    #top {
        height: 1;
        background: $panel;
    }
    #stores {
        width: 1fr;
        height: 1;
        padding: 0 1;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    #badge {
        width: auto;
        padding: 0 1;
        text-style: bold;
    }
    #badge.in-sync {
        background: green;
        color: white;
    }
    #badge.drift {
        background: darkred;
        color: white;
    }
    #badge.working {
        background: $primary;
        color: white;
    }
    #badge.no-layer {
        background: grey;
        color: white;
    }
    #tabs {
        height: 1fr;
    }
    #status-body, #preview-body, #vocabulary-hint {
        padding: 1 2;
    }
    #vocabulary {
        height: 1fr;
    }
    #banner {
        display: none;
        background: darkred;
        color: white;
        padding: 0 1;
    }
    #banner.visible {
        display: block;
    }
    """

    def __init__(self, *, config_path: Path | str | None = None) -> None:
        super().__init__()
        self.project = JaenysConsole(
            config_path=config_path,
            input_fn=_no_prompt,
            output=io.StringIO(),
        )
        self.last_status: dict[str, Any] | None = None
        self.last_refusal: RedactionDriftError | None = None
        self.last_preview: dict[str, Any] | None = None
        self.log_history: list[str] = []
        self.busy = False

    # -- layout ---------------------------------------------------------------

    def compose(self) -> ComposeResult:
        with Horizontal(id="top"):
            yield Static(id="stores")
            yield Static(id="badge")
        with TabbedContent(initial="status-tab", id="tabs"):
            with TabPane("Status", id="status-tab"):
                with VerticalScroll():
                    yield Static(id="status-body")
            with TabPane("Vocabulary", id="vocabulary-tab"):
                yield DataTable(id="vocabulary", cursor_type="row", zebra_stripes=True)
                yield Static(
                    "Select a row and press Delete to remove it. Add terms with "
                    "/keywords add TEXT or /cues start|end add TEXT.",
                    id="vocabulary-hint",
                )
            with TabPane("Preview", id="preview-tab"):
                with VerticalScroll():
                    yield Static(
                        "Run /preview to derive counts without writing.", id="preview-body"
                    )
            with TabPane("Log", id="log-tab"):
                yield RichLog(id="log", markup=False, highlight=False, wrap=True)
        yield Static(id="banner")
        yield Input(placeholder="Type a command, for example /help", id="command")
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#vocabulary", DataTable)
        table.add_columns("Kind", "Term")
        self.refresh_vocabulary()
        self.refresh_status()
        self.log_line("Jaenys shell. Type /help for commands, or press ctrl+p.")
        if not (self.project.config.primary_db and self.project.config.span_db):
            self.log_line(
                "No project is configured yet. Start with /open PRIMARY SPAN, adjust "
                "names with /mapping FIELD VALUE, then add /keywords or /cues."
            )
        self.query_one("#command", Input).focus()

    # -- output helpers -------------------------------------------------------

    def log_line(self, text: str) -> None:
        # RichLog renders a hidden tab lazily, so the plain history is what
        # the session actually said, whichever tab is showing.
        self.log_history.append(text)
        self.query_one("#log", RichLog).write(Text(text))

    def show_refusal(self, error: RedactionDriftError) -> None:
        details = refusal_details(error)
        message = f"Refused [{details['code']}]: {error}  {details['remediation']}"
        self._show_banner(message)
        self.log_line(message)

    def _show_banner(self, message: str) -> None:
        banner = self.query_one("#banner", Static)
        banner.update(Text(message))
        banner.add_class("visible")

    def clear_banner(self) -> None:
        self.query_one("#banner", Static).remove_class("visible")

    def _set_badge(self, label: str, css_class: str) -> None:
        badge = self.query_one("#badge", Static)
        badge.remove_class("in-sync", "drift", "no-layer", "working")
        badge.add_class(css_class)
        badge.update(Text(label))

    def _show_tab(self, tab_id: str) -> None:
        self.query_one("#tabs", TabbedContent).active = tab_id

    # -- background work ------------------------------------------------------

    def _start_job(
        self,
        label: str,
        job: Callable[[], Any],
        done: Callable[[Any, BaseException | None], None],
    ) -> None:
        """Run slow store work off the screen's thread, then finish on it.

        Status checks, previews, and rebuilds scan whole tables. Running them
        on the screen's thread would freeze input until they finish. While a
        job runs, commands that read or change the project are refused with
        ``shell_busy`` so the job never sees a half-edited configuration.
        """

        self._refuse_while_busy()
        self.busy = True

        def runner() -> None:
            try:
                result: Any = job()
                error: BaseException | None = None
            except Exception as exc:
                result, error = None, exc
            self.call_from_thread(self._finish_job, done, result, error)

        self.run_worker(runner, thread=True, name=label, exit_on_error=False)

    def _finish_job(
        self,
        done: Callable[[Any, BaseException | None], None],
        result: Any,
        error: BaseException | None,
    ) -> None:
        self.busy = False
        try:
            done(result, error)
        except RedactionDriftError as exc:
            self.show_refusal(exc)
        except Exception as exc:
            self._show_failure(exc)

    def _report_error(self, error: BaseException) -> None:
        if isinstance(error, RedactionDriftError):
            self.show_refusal(error)
        else:
            self._show_failure(error)

    def _show_failure(self, error: BaseException) -> None:
        # The message of an unexpected error is not shown: it could carry
        # stored values. The type name is enough to report the failure.
        message = f"The command failed with {type(error).__name__}; nothing further was run."
        self._show_banner(message)
        self.log_line(message)

    # -- refreshes ------------------------------------------------------------

    def refresh_status(
        self,
        then: Callable[[dict[str, Any] | None, RedactionDriftError | None], None] | None = None,
    ) -> None:
        """Recheck the store pair in the background and redraw the dashboard.

        ``then`` runs on the screen's thread with the report, or with the
        refusal that stopped it, once the check finishes.
        """

        config = self.project.config
        self.query_one("#stores", Static).update(
            Text(
                f"primary {Path(config.primary_db).name if config.primary_db else '(not set)'}"
                f"   span {Path(config.span_db).name if config.span_db else '(not set)'}",
                no_wrap=True,
                overflow="ellipsis",
            )
        )
        if not (config.primary_db and config.span_db):
            self.last_status = None
            self.last_refusal = None
            self._set_badge("NOT CONFIGURED", "no-layer")
            self.query_one("#status-body", Static).update(
                Text("No project configured. Run /open PRIMARY SPAN.")
            )
            if then is not None:
                then(None, None)
            return
        primary_db = config.primary_db
        span_db = config.span_db
        mapping = config.mapping()

        def job() -> dict[str, Any]:
            JaenysConsole._validate_database_paths(primary_db, span_db)
            return sqlite.status(primary_db, span_db, mapping=mapping)

        def done(report: Any, error: BaseException | None) -> None:
            self._render_status(report, error)
            if then is not None:
                then(self.last_status, self.last_refusal)

        self._start_job("status", job, done)
        self._set_badge("CHECKING", "working")

    def _render_status(self, report: Any, error: BaseException | None) -> None:
        body = self.query_one("#status-body", Static)
        self.last_status = None
        self.last_refusal = None
        if error is not None:
            refusal = (
                error
                if isinstance(error, RedactionDriftError)
                else RedactionDriftError(
                    f"the status check failed with {type(error).__name__}; refusing normal output."
                )
            )
            self.last_refusal = refusal
            details = refusal_details(refusal)
            self._set_badge("DRIFT", "drift")
            body.update(
                Text(f"Status refused [{details['code']}]: {refusal}\n{details['remediation']}")
            )
            return
        self.last_status = report
        span = report.get("span_db", {})
        span_ready = bool(span.get("ready"))
        # A non-empty span file that did not load is damaged, not absent.
        span_present = bool(span.get("exists")) and (span.get("size_bytes") or 0) > 0
        if "error" in report.get("primary_db", {}):
            self._set_badge("PRIMARY MISSING", "drift")
        elif report.get("layers_in_sync") is True:
            self._set_badge("IN SYNC", "in-sync")
        elif not span_ready and not span_present:
            self._set_badge("NO SPAN LAYER", "no-layer")
        else:
            self._set_badge("DRIFT", "drift")
        body.update(self._status_text(report))

    @staticmethod
    def _status_text(report: dict[str, Any]) -> Text:
        return Text("\n".join(status_summary(report)))

    def refresh_vocabulary(self) -> None:
        table = self.query_one("#vocabulary", DataTable)
        table.clear()
        config = self.project.config
        for index, term in enumerate(config.keywords):
            table.add_row("keyword", term, key=f"keywords:{index}")
        for index, term in enumerate(config.start_cues):
            table.add_row("start cue", term, key=f"start:{index}")
        for index, term in enumerate(config.end_cues):
            table.add_row("end cue", term, key=f"end:{index}")
        timeout = config.timeout_minutes
        table.add_row(
            "timeout",
            f"{timeout:g} minutes" if timeout is not None else "not set",
            key="timeout:0",
        )

    def render_preview(self, report: dict[str, Any]) -> None:
        self.last_preview = report
        reasons = report["sessions_by_end_reason"]
        reason_text = ", ".join(f"{name} {count}" for name, count in reasons.items()) or "none"
        lines = [
            "Derivation preview. No data was written.",
            "",
            f"Records scanned   {report['records']}",
            f"Visible           {report['visible']}",
            f"Blur              {report['blur']}",
            f"Hidden            {report['hidden']}",
            f"Flagged           {report['flagged']}",
            f"Sessions          {report['sessions']} ({reason_text})",
        ]
        for title, key in (
            ("Keyword hits", "keyword_hits"),
            ("Start cue hits", "start_cue_hits"),
            ("End cue hits", "end_cue_hits"),
        ):
            lines.append("")
            lines.append(title)
            hits = report[key]
            if not hits:
                lines.append("  none configured")
            for term, count in hits.items():
                lines.append(f"  {count:>6}  {term}")
        lines += [
            "",
            f"Flagged ids ({_ID_PREVIEW_NOTE}): "
            + _id_list(report["flagged_ids"], report["flagged_ids_omitted"]),
            f"Span member ids ({_ID_PREVIEW_NOTE}): "
            + _id_list(report["span_member_ids"], report["span_member_ids_omitted"]),
        ]
        self.query_one("#preview-body", Static).update(Text("\n".join(lines)))

    # -- actions and events ---------------------------------------------------

    def action_refresh(self) -> None:
        self.run_command("/status")

    def action_help(self) -> None:
        self.run_command("/help")

    def palette_command(self, usage: str) -> None:
        name = usage.split()[0]
        if len(usage.split()) == 1:
            self.run_command(name)
            return
        command_input = self.query_one("#command", Input)
        command_input.value = f"{name} "
        command_input.cursor_position = len(command_input.value)
        command_input.focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "command":
            return
        line = event.value
        event.input.value = ""
        self.run_command(line)

    def on_key(self, event: Any) -> None:
        if event.key != "delete":
            return
        table = self.query_one("#vocabulary", DataTable)
        if not table.has_focus or table.row_count == 0:
            return
        event.stop()
        row_key, _column_key = table.coordinate_to_cell_key(table.cursor_coordinate)
        kind, _separator, raw_index = str(row_key.value).partition(":")
        if kind == "timeout":
            self.run_command("/timeout clear")
            return
        self._guarded("delete the selected row", lambda: self._remove_entry(kind, int(raw_index)))

    def _remove_entry(self, kind: str, index: int) -> None:
        self._refuse_while_busy()
        self.project.remove_policy_entry(kind, index)
        label = {"keywords": "keyword", "start": "start cue", "end": "end cue"}[kind]
        self.log_line(f"Removed {label}.")
        self.refresh_vocabulary()

    # -- commands -------------------------------------------------------------

    def run_command(self, line: str) -> None:
        line = line.strip()
        if not line:
            return
        self._guarded(line, lambda: self._dispatch(line))

    def _guarded(self, description: str, action: Callable[[], None]) -> None:
        self.log_line(f"> {description}")
        self.clear_banner()
        try:
            action()
        except RedactionDriftError as exc:
            self.show_refusal(exc)
        except Exception as exc:
            self._show_failure(exc)

    def _refuse_while_busy(self) -> None:
        if self.busy:
            raise RedactionDriftError(
                "another command is still running; wait for it to finish",
                code="shell_busy",
            )

    def _dispatch(self, line: str) -> None:
        parts = line.split(maxsplit=1)
        command = parts[0].lower()
        if not command.startswith("/"):
            command = f"/{command}"
        arguments = parts[1] if len(parts) == 2 else ""
        if command in {"/quit", "/exit"}:
            self.exit(0)
            return
        if command != "/help":
            self._refuse_while_busy()
        if command == "/help":
            for usage, help_text in COMMANDS:
                self.log_line(f"  {usage.ljust(38)} {help_text}")
            self._show_tab("log-tab")
        elif command == "/open":
            self._open(arguments)
        elif command == "/mapping":
            self._mapping(arguments)
        elif command in {"/keywords", "/cues", "/timeout"}:
            self._delegate(f"{command} {arguments}".strip())
        elif command == "/preview":
            self._preview()
        elif command == "/derive":
            self._derive()
        elif command == "/verify":
            self._verify()
        elif command == "/status":
            self.refresh_status()
            self._show_tab("status-tab")
        elif command == "/export":
            self._export(arguments)
        elif command == "/save":
            self.project._save_config()
            self.log_line(f"Saved {self.project.config_path}.")
        else:
            names = {usage.split()[0] for usage, _help_text in COMMANDS} | {"/exit"}
            raise unknown_command(command, names)

    def _log_schema_problems(self) -> None:
        """Point out a mistyped path, table, or column right after it is set."""

        for problem in self.project.schema_problems():
            self.log_line(f"Check: {problem}.")

    def _open(self, arguments: str) -> None:
        paths = _split_arguments(arguments)
        if len(paths) != 2:
            raise RedactionDriftError(
                "use /open PRIMARY SPAN, quoting a path that contains spaces",
                code="database_paths_missing",
            )
        self.project.update_project(primary_db=paths[0], span_db=paths[1])
        self.log_line(f"Saved {self.project.config_path}.")
        self._log_schema_problems()
        self.refresh_status()

    def _mapping(self, arguments: str) -> None:
        values = _split_arguments(arguments)
        config = self.project.config
        if not values:
            for name in MAPPING_FIELDS:
                self.log_line(f"  {name.ljust(18)} {getattr(config, name) or '(not set)'}")
            self._show_tab("log-tab")
            return
        if len(values) != 2 or values[0] not in MAPPING_FIELDS:
            raise RedactionDriftError(
                "use /mapping FIELD VALUE with one of: " + ", ".join(MAPPING_FIELDS),
                code="console_setting_unknown",
            )
        field_name, value = values
        if field_name == "timestamp_column" and value == "-":
            value = ""
        self.project.update_project(**{field_name: value})
        self.log_line(f"Set {field_name}. Saved {self.project.config_path}.")
        self._log_schema_problems()
        self.refresh_status()

    def _delegate(self, line: str) -> None:
        output = self.project.output
        output.seek(0)
        output.truncate()
        try:
            self.project.dispatch(line)
        finally:
            for captured in output.getvalue().splitlines():
                if captured.strip():
                    self.log_line(captured)
            self.refresh_vocabulary()

    def _preview(self) -> None:
        self.project._validate_layer_config()

        def done(report: Any, error: BaseException | None) -> None:
            if error is not None:
                self._report_error(error)
                return
            self.render_preview(report)
            self._show_tab("preview-tab")

        self._start_job("preview", self.project.preview_report, done)

    def _derive(self) -> None:
        self.project._validate_layer_config()

        def published(report: Any, error: BaseException | None) -> None:
            if error is not None:
                self._report_error(error)
                self.refresh_status()
                return
            self.log_line(
                f"Rebuild verified. Flagged {report.flagged_records}; span members "
                f"{report.span_members}; sessions {report.sessions}."
            )
            self.log_line(
                "Reload any path-loaded guard now. A guard loaded before this rebuild "
                "refuses until it is reloaded."
            )
            self.refresh_status()
            self._show_tab("status-tab")

        def confirmed(answer: bool | None) -> None:
            if not answer:
                self.log_line("Rebuild cancelled. No data was written.")
                return
            self.clear_banner()
            try:
                self._start_job("derive", self.project.publish, published)
            except RedactionDriftError as exc:
                self.show_refusal(exc)

        self.push_screen(ConfirmDerive(), confirmed)

    def _verify(self) -> None:
        if not (self.project.config.primary_db and self.project.config.span_db):
            raise RedactionDriftError(
                "run /open PRIMARY SPAN before verifying", code="console_project_missing"
            )

        def checked(report: dict[str, Any] | None, refusal: RedactionDriftError | None) -> None:
            if refusal is not None:
                self.show_refusal(refusal)
                return
            if report is None:
                return
            if report.get("layers_in_sync") is True:
                self.log_line("Layers verified in sync. Safe to serve.")
                return
            primary_error = report.get("primary_db", {}).get("error")
            self.show_refusal(
                RedactionDriftError(
                    str(report.get("refusal") or primary_error or "the layers are not in sync"),
                    code=str(report.get("refusal_code") or "redaction_drift"),
                )
            )

        self.refresh_status(checked)

    def _export(self, arguments: str) -> None:
        values = _split_arguments(arguments)
        if len(values) > 1:
            raise RedactionDriftError("use /export or /export PATH", code="console_usage")
        # The same checks /derive runs, so the snippet never encodes a policy
        # the derivation templates would refuse when it is loaded.
        self.project._validate_layer_config()
        target = Path(os.path.expanduser(values[0] if values else DEFAULT_EXPORT_PATH))
        content = _export_snippet(self.project)
        try:
            # Owner-only permissions, like the settings file: the snippet holds
            # the policy terms and the database paths.
            descriptor = os.open(
                target,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0),
                0o600,
            )
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(content)
        except FileExistsError:
            raise RedactionDriftError(
                f"export target {target} already exists", code="shell_export_exists"
            ) from None
        except OSError:
            raise RedactionDriftError(
                f"cannot write export target {target}", code="shell_export_unwritable"
            ) from None
        self.log_line(f"Wrote {target}. It contains the configured policy terms.")


def run_shell(*, config_path: Path | str | None = None) -> int:
    """Launch the full-screen shell and return its exit status."""

    try:
        app = JaenysShell(config_path=config_path)
    except RedactionDriftError as exc:
        print(f"[{exc.code}] {exc}", file=sys.stderr)
        return 1
    result = app.run()
    return 0 if result is None else int(result)
