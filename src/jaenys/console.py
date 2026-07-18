"""Dependency-free guided console for configuring a SQLite Jaenys project."""

from __future__ import annotations

import difflib
import json
import math
import os
import sqlite3
import sys
import tempfile
from contextlib import closing
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable, TextIO

from .core import (
    RedactionDriftError,
    SchemaMapping,
    coerce_record_id,
    validate_name,
)
from .derivation import CueSessionDeriver, KeywordDetector, _normalized_moment, derive_layers
from .sql import guard as _guard
from .sql import sqlite
from .sql.dialects import SQLITE

__all__ = ["ConsoleConfig", "JaenysConsole", "run_console", "status_summary"]


def _default_config_path() -> Path:
    """Return a per-user console path outside the current project."""

    if os.name == "nt":
        app_data = os.environ.get("APPDATA")
        if app_data:
            return Path(app_data) / "Jaenys" / "config.json"
    config_home = os.environ.get("XDG_CONFIG_HOME")
    if config_home:
        return Path(config_home) / "jaenys" / "config.json"
    return Path.home() / ".config" / "jaenys" / "config.json"


def _expanded_path(value: str) -> str:
    """Expand a leading ``~`` so every command reads the path the checks read."""

    return os.path.expanduser(value) if value else value


def _absolute_path(value: str) -> str:
    """Expand ``~`` and pin a relative path to the current directory.

    The settings file lives in the user config directory, not next to the
    databases. A relative path saved as typed would point at a different
    file whenever a later command runs from another directory.
    """

    if not value or "\x00" in value:
        return value
    try:
        return os.path.abspath(os.path.expanduser(value))
    except (OSError, ValueError):
        return value


def status_summary(report: dict[str, Any]) -> list[str]:
    """Render a status report as a short aligned table, one line per fact.

    Takes the report ``sqlite.status`` returns and shows the same counts and
    paths, so it never carries record content. A refusal is listed with its
    code and its remediation under the table.
    """

    primary = report.get("primary_db") or {}
    span = report.get("span_db") or {}
    guard = report.get("guard") or {}
    witness = guard.get("drift_witness")
    rows = [
        ("Primary store", primary.get("path", "n/a")),
        ("Span store", span.get("path", "n/a")),
        ("Records", primary.get("records", "n/a")),
        ("Flagged", primary.get("flagged", "n/a")),
        ("Visible", guard.get("visible_normal_records", "n/a")),
        ("Blur (standalone flagged)", guard.get("blurred_standalone", "n/a")),
        ("Hidden (in a span)", guard.get("hidden_in_span", "n/a")),
        ("Span layer ready", "yes" if span.get("ready") else "no"),
        ("Span members", span.get("unique_span_member_ids", 0)),
        (
            "Drift witness members",
            witness.get("member_count") if isinstance(witness, dict) else "none",
        ),
        ("Layers in sync", "yes" if report.get("layers_in_sync") is True else "no"),
    ]
    width = max(len(label) for label, _value in rows)
    # A count is null when the store could not be counted; the refusal
    # below says why.
    lines = [f"{label.ljust(width)}  {'n/a' if value is None else value}" for label, value in rows]
    if "error" in primary:
        lines.append(f"Primary store: {primary['error']}")
    if report.get("refusal_code"):
        lines.append("")
        lines.append(f"Refusal [{report['refusal_code']}]: {report.get('refusal', '')}")
        lines.append(str(report.get("refusal_remediation", "")))
    return lines


def unknown_command(command: str, known: Iterable[str]) -> RedactionDriftError:
    """Build the refusal for a mistyped command, naming the closest real one."""

    close = difflib.get_close_matches(command, sorted(known), n=1, cutoff=0.6)
    hint = f" Did you mean {close[0]}?" if close else ""
    # Only the first word is echoed back, and only when it is short: the
    # rest of the line could be a policy term typed after a wrong command.
    shown = command if len(command) <= 24 and command.isprintable() else "that command"
    return RedactionDriftError(
        f"unknown command: {shown}.{hint} Run /help.", code="console_command_unknown"
    )


@dataclass
class ConsoleConfig:
    """Local, user-owned setup for the interactive SQLite workflow."""

    primary_db: str = ""
    span_db: str = ""
    record_table: str = "records"
    record_id_column: str = "record_id"
    flag_column: str = "sensitive"
    text_column: str = "text"
    timestamp_column: str = ""
    keywords: list[str] = field(default_factory=list)
    start_cues: list[str] = field(default_factory=list)
    end_cues: list[str] = field(default_factory=list)
    timeout_minutes: float | None = None

    def mapping(self) -> SchemaMapping:
        return SchemaMapping(
            record_table=self.record_table,
            record_id_column=self.record_id_column,
            flag_column=self.flag_column,
        )


class JaenysConsole:
    """Line-oriented slash-command console that needs only the standard library."""

    def __init__(
        self,
        *,
        config_path: Path | str | None = None,
        input_fn: Callable[[str], str] = input,
        output: TextIO = sys.stdout,
    ) -> None:
        self._uses_default_config = config_path is None
        self.config_path = _default_config_path() if config_path is None else Path(config_path)
        self.input = input_fn
        self.output = output
        windows_vt = (
            os.name != "nt"
            or bool(os.environ.get("WT_SESSION"))
            or bool(os.environ.get("ANSICON"))
            or os.environ.get("ConEmuANSI", "").upper() == "ON"
            or bool(os.environ.get("TERM") and os.environ.get("TERM") != "dumb")
        )
        try:
            output_is_tty = output.isatty()
        except Exception:
            output_is_tty = False
        self.color = bool(
            output_is_tty
            and not os.environ.get("NO_COLOR")
            and os.environ.get("TERM") != "dumb"
            and windows_vt
        )
        self.config = self._load_config()

    def _paint(self, text: str, code: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.color else text

    def _write(self, text: str = "") -> None:
        print(text, file=self.output)

    def _load_config(self) -> ConsoleConfig:
        # The reason names the setting at fault and never a stored value: the
        # file holds policy terms, which may be confidential.
        reason = "the file could not be read"
        try:
            if not self.config_path.exists():
                return ConsoleConfig()

            def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
                result: dict[str, Any] = {}
                for key, value in pairs:
                    if key in result:
                        raise ValueError("duplicate JSON object key")
                    result[key] = value
                return result

            text = self.config_path.read_text(encoding="utf-8")
            reason = "the file is not valid JSON with distinct setting names"
            raw = json.loads(text, object_pairs_hook=unique_object)
            reason = "the file must hold one JSON object of settings"
            if not isinstance(raw, dict):
                raise ValueError("configuration is not an object")
            known = set(ConsoleConfig.__dataclass_fields__)
            unknown = sorted(name for name in raw if name not in known)
            if unknown:
                # Only a plain name is repeated; anything else in the key
                # position could be a misplaced policy term.
                named = unknown[0] if unknown[0].isidentifier() and len(unknown[0]) <= 40 else ""
                reason = f"unknown setting {named}" if named else "it holds an unknown setting"
                raise ValueError("unknown configuration setting")
            config = ConsoleConfig(**raw)
            string_fields = (
                "primary_db",
                "span_db",
                "record_table",
                "record_id_column",
                "flag_column",
                "text_column",
                "timestamp_column",
            )
            list_fields = ("keywords", "start_cues", "end_cues")
            for name in string_fields:
                if type(getattr(config, name)) is not str:
                    reason = f"setting {name} must be text"
                    raise TypeError("configuration string field has the wrong type")
            for name in list_fields:
                values = getattr(config, name)
                if not isinstance(values, list) or any(
                    type(value) is not str or not value.strip() for value in values
                ):
                    reason = f"setting {name} must be a list of non-empty text entries"
                    raise TypeError("configuration list field has the wrong type")
            timeout = config.timeout_minutes
            if timeout is not None:
                reason = "setting timeout_minutes must be a number above zero, or null"
                if type(timeout) not in {int, float}:
                    raise TypeError("configuration timeout has the wrong type")
                timeout = float(timeout)
                if not math.isfinite(timeout) or timeout <= 0:
                    raise ValueError("configuration timeout is invalid")
                config.timeout_minutes = timeout
            config.primary_db = _expanded_path(config.primary_db)
            config.span_db = _expanded_path(config.span_db)
            return config
        except (OSError, ValueError, OverflowError, TypeError, RecursionError):
            raise RedactionDriftError(
                f"cannot read local console configuration {self.config_path}: {reason}",
                code="console_config_invalid",
            ) from None

    def _save_config(self, config: ConsoleConfig | None = None) -> None:
        target = self.config if config is None else config
        temp_path: Path | None = None
        try:
            content = json.dumps(asdict(target), indent=2, sort_keys=True) + "\n"
            if self._uses_default_config:
                self.config_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.config_path.parent,
                prefix=f".{self.config_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temp_file:
                temp_path = Path(temp_file.name)
                temp_file.write(content)
                temp_file.flush()
                os.fsync(temp_file.fileno())
            if self.config_path.exists():
                sqlite._copy_posix_file_metadata(self.config_path, temp_path)
            if os.name != "nt":
                temp_path.chmod(0o600)
            sqlite._replace_database_file(temp_path, self.config_path)
            temp_path = None
        except (OSError, TypeError, ValueError):
            raise RedactionDriftError(
                f"cannot write local console configuration {self.config_path}",
                code="console_config_unwritable",
            ) from None
        finally:
            if temp_path is not None:
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def banner(self) -> None:
        self._write(self._paint("Jaenys", "36") + "  span-aware redaction, prove-or-refuse")
        if self.config.primary_db:
            self._write(self._paint("project configured", "32"))
        else:
            self._write(self._paint("no project configured, run /start", "33"))
        self._write()

    def help(self) -> None:
        self._write("  /start                         configure a SQLite project")
        self._write("  /inspect                       report the applied mapping and schema fit")
        self._write("  /status [json]                 readiness summary, or the full report")
        self._write("  /keywords add|list|remove TEXT manage standalone-sensitive terms")
        self._write("  /cues [start|end add|list|remove TEXT]")
        self._write("  /timeout set MINUTES|clear     set the optional inactivity timeout")
        self._write("  /preview                       derive counts without writing data")
        self._write("  /rebuild                       confirm and publish a paired rebuild")
        self._write("  /config                        show configuration with policy counts")
        self._write("  /quit                          leave the console")

    def _prompt(self, label: str, current: str = "", *, allow_clear: bool = False) -> str:
        suffix = f" [{current}]" if current else ""
        answer = self.input(f"{label}{suffix}: ").strip()
        if allow_clear and answer == "-":
            return ""
        return answer or current

    @staticmethod
    def _validate_database_paths(primary_db: str, span_db: str) -> None:
        if not primary_db or not span_db:
            raise RedactionDriftError(
                "primary and span database paths are required",
                code="database_paths_missing",
            )
        if "\x00" in primary_db or "\x00" in span_db:
            raise RedactionDriftError(
                "the configured database paths contain invalid characters",
                code="database_paths_unverifiable",
            )
        try:
            primary = Path(primary_db).expanduser().resolve(strict=False)
            span = Path(span_db).expanduser().resolve(strict=False)
            same_file = primary == span
            if not same_file and primary.exists() and span.exists():
                same_file = os.path.samefile(primary, span)
        except (OSError, RuntimeError, ValueError):
            raise RedactionDriftError(
                "cannot resolve the configured database paths",
                code="database_paths_unverifiable",
            ) from None
        if same_file:
            raise RedactionDriftError(
                "primary and span databases must be different files",
                code="database_paths_overlap",
            )

    def start(self) -> None:
        self._write(
            "Project setup. Store credentials belong in environment variables, not this file."
        )
        # Stage the answers and validate them all before touching the config:
        # a refused value assigned early would ride along with the next
        # unrelated save, the same trap the timeout command guards against.
        primary_db = _absolute_path(
            self._prompt("Primary SQLite database path", self.config.primary_db)
        )
        span_db = _absolute_path(self._prompt("Span SQLite database path", self.config.span_db))
        record_table = self._prompt("Record table", self.config.record_table)
        record_id_column = self._prompt("Record id column", self.config.record_id_column)
        flag_column = self._prompt("Sensitivity flag column", self.config.flag_column)
        text_column = self._prompt("Text column", self.config.text_column)
        timestamp_column = self._prompt(
            "Timestamp column, blank to skip, dash to clear",
            self.config.timestamp_column,
            allow_clear=True,
        )
        config = replace(
            self.config,
            primary_db=primary_db,
            span_db=span_db,
            record_table=record_table,
            record_id_column=record_id_column,
            flag_column=flag_column,
            text_column=text_column,
            timestamp_column=timestamp_column,
        )
        self._validate_project(config, require_paths=True)
        self._save_config(config)
        self.config = config
        self._write(
            self._paint(
                f"Saved {self.config_path}. Keep policy terms local if they are confidential.", "32"
            )
        )
        for problem in self.schema_problems():
            self._write(self._paint(f"Check: {problem}", "33"))
        if not (self.config.keywords or self.config.start_cues):
            self._write(
                "Next: add terms with /keywords add TEXT or /cues start add TEXT, "
                "then run /preview."
            )

    def schema_problems(self) -> list[str]:
        """Say what the configured table and columns do not match, without refusing.

        The front ends print this right after a settings change, so a
        mistyped path or column shows up then and not as a refusal several
        commands later. An empty list means nothing was found. Only paths
        and table or column names appear, never stored values.
        """

        config = self.config
        if not config.primary_db:
            return []
        try:
            if not Path(config.primary_db).exists():
                return [f"primary database {config.primary_db} does not exist yet"]
            with closing(sqlite.open_readonly(config.primary_db)) as conn:
                if not _guard.table_exists(conn, config.record_table, dialect=SQLITE):
                    return [f"the primary database has no table {config.record_table}"]
                missing = self._missing_columns(
                    conn,
                    (
                        config.record_id_column,
                        config.flag_column,
                        config.text_column,
                        config.timestamp_column,
                    ),
                )
        except (RedactionDriftError, sqlite3.DatabaseError, OSError, ValueError):
            return ["the primary database could not be opened to check the table and columns"]
        return [f"table {config.record_table} has no column {column}" for column in missing]

    def _missing_columns(self, conn: sqlite3.Connection, columns: tuple[str, ...]) -> list[str]:
        """Return the configured columns the record table does not have.

        SQLite reads an unknown double-quoted name as a string literal, so a
        query over a mistyped column does not fail: it returns the name
        itself in every row. The column list is the only reliable check.
        """

        present = _guard.table_columns(conn, self.config.record_table, dialect=SQLITE)
        return [column for column in columns if column and column.lower() not in present]

    _PROJECT_FIELDS = (
        "primary_db",
        "span_db",
        "record_table",
        "record_id_column",
        "flag_column",
        "text_column",
        "timestamp_column",
    )

    def _validate_project(self, config: ConsoleConfig, *, require_paths: bool) -> None:
        """Check project names and paths before a configuration is saved."""

        validate_name(config.record_table, kind="record_table")
        validate_name(config.record_id_column, kind="record_id_column")
        validate_name(config.flag_column, kind="flag_column")
        validate_name(config.text_column, kind="text_column")
        if config.timestamp_column:
            validate_name(config.timestamp_column, kind="timestamp_column")
        self._validate_source_columns(
            config.record_id_column,
            config.flag_column,
            config.text_column,
            config.timestamp_column,
        )
        config.mapping()
        if require_paths or config.primary_db or config.span_db:
            self._validate_database_paths(config.primary_db, config.span_db)

    def update_project(self, **changes: str) -> None:
        """Validate and save project settings without prompting.

        Takes the same fields ``/start`` asks for. Nothing is saved unless
        every value passes, so a refused change never rides along with a
        later save.
        """

        unknown = sorted(set(changes) - set(self._PROJECT_FIELDS))
        if unknown:
            raise RedactionDriftError(
                f"unknown project setting: {unknown[0]}",
                code="console_setting_unknown",
            )
        if any(type(value) is not str for value in changes.values()):
            raise RedactionDriftError(
                "project settings must be text", code="console_setting_unknown"
            )
        for name in ("primary_db", "span_db"):
            if name in changes:
                changes[name] = _absolute_path(changes[name])
        config = replace(self.config, **changes)
        self._validate_project(config, require_paths=False)
        self._save_config(config)
        self.config = config

    def _require_project(self) -> None:
        if not self.config.primary_db or not self.config.span_db:
            raise RedactionDriftError(
                "configure a project first: /start in the console or /open in the shell",
                code="console_project_missing",
            )
        self._validate_database_paths(self.config.primary_db, self.config.span_db)

    def _validate_layer_config(self) -> None:
        self._require_project()
        has_keywords = bool(self.config.keywords)
        has_session_policy = bool(
            self.config.start_cues
            or self.config.end_cues
            or self.config.timeout_minutes is not None
        )
        if not has_keywords and not has_session_policy:
            raise RedactionDriftError(
                "add a keyword or configure session cues before deriving",
                code="console_policy_missing",
            )
        if has_session_policy and not self.config.start_cues:
            raise RedactionDriftError(
                "add a start cue with /cues start add", code="console_start_cues_missing"
            )
        if has_session_policy and not self.config.end_cues and self.config.timeout_minutes is None:
            raise RedactionDriftError(
                "add an end cue or timeout before deriving", code="console_end_cues_missing"
            )
        if self.config.timeout_minutes is not None and not self.config.timestamp_column:
            raise RedactionDriftError(
                "set a Timestamp column with /start before using an inactivity timeout",
                code="console_timestamp_required",
            )
        self.config.mapping()
        validate_name(self.config.text_column, kind="text_column")
        if self.config.timestamp_column:
            validate_name(self.config.timestamp_column, kind="timestamp_column")
        self._validate_source_columns(
            self.config.record_id_column,
            self.config.flag_column,
            self.config.text_column,
            self.config.timestamp_column,
        )

    @staticmethod
    def _validate_source_columns(
        record_id_column: str,
        flag_column: str,
        text_column: str,
        timestamp_column: str,
    ) -> None:
        columns = [record_id_column, flag_column, text_column]
        if timestamp_column:
            columns.append(timestamp_column)
        if len({column.casefold() for column in columns}) != len(columns):
            raise RedactionDriftError(
                "record id, flag, text, and timestamp columns must differ",
                code="console_source_columns_overlap",
            )

    def _source_rows(self) -> tuple[list[sqlite3.Row], tuple[str, ...]]:
        """Read the configured source rows in serving order."""

        self._validate_layer_config()
        mapping = self.config.mapping()
        fields = [
            mapping.record_id_column,
            self.config.text_column,
            mapping.flag_column,
        ]
        if self._time_ordered():
            fields.append(self.config.timestamp_column)
        # SQLite matches a name in any case but labels the result with the
        # table's own spelling, so name each column as it is configured.
        quoted = ", ".join(f'"{field}" AS "{field}"' for field in fields)
        if not Path(self.config.primary_db).exists():
            raise RedactionDriftError(
                f"primary database {self.config.primary_db} not found; "
                "check the path with /start (/open in the shell)",
                code="primary_store_missing",
            )
        unreadable = RedactionDriftError(
            f"cannot read table {mapping.record_table} from the primary database; "
            "check the /start settings (/mapping in the shell)",
            code="console_primary_unreadable",
        )
        with closing(sqlite.open_readonly(self.config.primary_db)) as conn:
            conn.row_factory = sqlite3.Row
            try:
                if not _guard.table_exists(conn, mapping.record_table, dialect=SQLITE):
                    raise unreadable
                missing = self._missing_columns(conn, tuple(fields))
                if missing:
                    raise RedactionDriftError(
                        f"table {mapping.record_table} has no column "
                        f"{', '.join(missing)}; check the /start settings "
                        "(/mapping in the shell)",
                        code="console_columns_missing",
                    )
                rows = conn.execute(
                    f'SELECT {quoted} FROM "{mapping.record_table}" '
                    f'ORDER BY "{mapping.record_id_column}"'
                ).fetchall()
            except sqlite3.DatabaseError:
                raise unreadable from None
        order_keys = (mapping.record_id_column,)
        if self._time_ordered():
            ordered: list[tuple[object, int, sqlite3.Row]] = []
            awareness: bool | None = None
            for index, row in enumerate(rows, start=1):
                moment = _normalized_moment(
                    row,
                    self.config.timestamp_column,
                    index=index,
                )
                current_awareness = moment.utcoffset() is not None
                if awareness is not None and current_awareness != awareness:
                    raise RedactionDriftError(
                        f"timestamp column {self.config.timestamp_column!r} mixes "
                        "timezone-aware and timezone-naive values; make the timestamps "
                        "consistent before deriving"
                    )
                awareness = current_awareness
                record_id = coerce_record_id(
                    row[mapping.record_id_column],
                    origin=f"row {index}",
                )
                ordered.append((moment, record_id, row))
            ordered.sort(key=lambda item: (item[0], item[1]))
            rows = [item[2] for item in ordered]
            order_keys = (self.config.timestamp_column, mapping.record_id_column)
        else:
            # SQL sorts text-stored ids as strings ("10" before "2"), which
            # would split a session across the wrong neighbours. Sessions
            # follow the integer record order instead.
            id_ordered = [
                (coerce_record_id(row[mapping.record_id_column], origin=f"row {index}"), row)
                for index, row in enumerate(rows, start=1)
            ]
            id_ordered.sort(key=lambda item: item[0])
            rows = [row for _record_id, row in id_ordered]
        return rows, order_keys

    def _time_ordered(self) -> bool:
        """Report whether the timestamp column takes part in derivation.

        Only sessions use it, for ordering and for the timeout. A policy of
        keywords alone never reads it, so an empty or unparsable timestamp
        in some row must not stop that derivation.
        """

        return bool(self.config.timestamp_column and self.config.start_cues)

    def _layers(self):
        rows, order_keys = self._source_rows()
        return self._derive(rows, order_keys), len(rows)

    def _derive(self, rows: list[sqlite3.Row], order_keys: tuple[str, ...]):
        mapping = self.config.mapping()
        detector = KeywordDetector(keywords=self.config.keywords) if self.config.keywords else None
        deriver = (
            CueSessionDeriver(
                start_cues=self.config.start_cues,
                end_cues=self.config.end_cues,
                timeout_minutes=self.config.timeout_minutes,
            )
            if self.config.start_cues
            else None
        )
        return derive_layers(
            rows,
            detector=detector,
            deriver=deriver,
            id_key=mapping.record_id_column,
            text_key=self.config.text_column,
            at_key=self.config.timestamp_column if self._time_ordered() else None,
            flag_key=mapping.flag_column,
            order_keys=order_keys,
        )

    def preview_report(self, *, id_limit: int = 50, include_terms: bool = True) -> dict[str, Any]:
        """Derive without writing and return counts and record ids only.

        Keyword and cue hit counts use the same case-insensitive substring
        rule as the derivation templates. The report never carries record
        text. With ``include_terms`` the configured terms appear as keys of
        their own counts; without it each hit list is a plain list of counts
        in configured order, so the report can go to a shared log without
        exposing a confidential policy.
        """

        rows, order_keys = self._source_rows()
        layers = self._derive(rows, order_keys)
        texts = [row[self.config.text_column] for row in rows]
        folded = [text.casefold() for text in texts if isinstance(text, str)]

        def hits(terms: list[str]) -> dict[str, int] | list[int]:
            counts = [sum(1 for text in folded if term.casefold() in text) for term in terms]
            return dict(zip(terms, counts)) if include_terms else counts

        sessions_by_reason: dict[str, int] = {}
        for session in layers.sessions:
            sessions_by_reason[session.end_reason] = (
                sessions_by_reason.get(session.end_reason, 0) + 1
            )
        hidden = layers.span_member_ids
        blur = layers.flagged_ids - hidden
        flagged_ids = sorted(layers.flagged_ids)
        span_ids = sorted(hidden)
        return {
            "records": len(rows),
            "flagged": len(layers.flagged_ids),
            "visible": len(rows) - len(hidden) - len(blur),
            "blur": len(blur),
            "hidden": len(hidden),
            "sessions": len(layers.sessions),
            "sessions_by_end_reason": dict(sorted(sessions_by_reason.items())),
            "keyword_hits": hits(self.config.keywords),
            "start_cue_hits": hits(self.config.start_cues),
            "end_cue_hits": hits(self.config.end_cues),
            "flagged_ids": flagged_ids[:id_limit],
            "flagged_ids_omitted": max(0, len(flagged_ids) - id_limit),
            "span_member_ids": span_ids[:id_limit],
            "span_member_ids_omitted": max(0, len(span_ids) - id_limit),
        }

    def preview(self) -> None:
        layers, records = self._layers()
        self._write("Derivation preview, no data was written")
        self._write(f"  Records scanned:        {records}")
        standalone = layers.flagged_ids - layers.span_member_ids
        self._write(f"  Standalone flagged:     {len(standalone)}")
        self._write(f"  Sensitive sessions:     {len(layers.sessions)}")
        self._write(f"  Span members to hide:   {len(layers.span_member_ids)}")

    def rebuild(self) -> None:
        self._validate_layer_config()
        answer = self.input(
            "Write the paired layers and drift witness? Type rebuild to continue: "
        ).strip()
        if answer != "rebuild":
            self._write("Rebuild cancelled. No data was written.")
            return
        report = self.publish()
        self._write(self._paint("Rebuild verified. Safe to serve.", "32"))
        self._write(
            f"  Flagged: {report.flagged_records}; span members: {report.span_members}; "
            f"sessions: {report.sessions}"
        )

    def publish(self) -> sqlite.RebuildReport:
        """Derive from the configured policy and publish a verified rebuild."""

        layers, _records = self._layers()
        return sqlite.rebuild_layers(
            self.config.primary_db, self.config.span_db, layers, mapping=self.config.mapping()
        )

    def inspect(self) -> None:
        self._require_project()
        report = sqlite.inspect(
            self.config.primary_db, self.config.span_db, mapping=self.config.mapping()
        )
        self._write(json.dumps(report, indent=2, sort_keys=True))

    def status(self, *, as_json: bool = False) -> None:
        self._require_project()
        report = sqlite.status(
            self.config.primary_db, self.config.span_db, mapping=self.config.mapping()
        )
        if as_json:
            self._write(json.dumps(report, indent=2, sort_keys=True))
            return
        if report.get("layers_in_sync") is True:
            self._write(self._paint("IN SYNC. Safe to serve.", "32"))
        else:
            self._write(self._paint("NOT IN SYNC. Serving refuses.", "31"))
        for line in status_summary(report):
            self._write(f"  {line}" if line else "")
        span = report.get("span_db") or {}
        if not span.get("ready") and "error" not in (report.get("primary_db") or {}):
            self._write(
                "  Next: check the policy with /preview, then build the layers with /rebuild."
            )
        self._write("  Full report: /status json")

    def show_config(self) -> None:
        report = asdict(self.config)
        report["keywords"] = {"configured": len(self.config.keywords)}
        report["start_cues"] = {"configured": len(self.config.start_cues)}
        report["end_cues"] = {"configured": len(self.config.end_cues)}
        self._write(json.dumps(report, indent=2, sort_keys=True))

    def _list_command(self, values: list[str], label: str) -> None:
        if not values:
            self._write(f"No {label} configured.")
            return
        for value in values:
            self._write(f"  {value}")

    def _edit_values(self, values: list[str], arguments: str, label: str, usage: str) -> None:
        parts = arguments.split(maxsplit=1)
        if not parts or parts[0] == "list":
            self._list_command(values, label)
            return
        if len(parts) < 2:
            raise RedactionDriftError(
                f"use {usage} add TEXT or {usage} remove TEXT", code="console_usage"
            )
        action, value = parts[0], parts[1].strip()
        if not value:
            raise RedactionDriftError(f"{label} text must not be empty", code="console_usage")
        # Derivation matches casefolded, so duplicates compare casefolded too;
        # the spelling of the first add is the one kept.
        folded = value.casefold()
        if action == "add":
            if any(existing.casefold() == folded for existing in values):
                self._write(f"That {label[:-1]} is already configured.")
                return
            values.append(value)
            try:
                self._save_config()
            except BaseException:
                values.pop()
                raise
            self._write(self._paint(f"Added {label[:-1]}.", "32"))
            return
        if action == "remove":
            # An exact spelling wins over a case-insensitive one, so a hand
            # edited file holding both "Pin" and "pin" removes the one named.
            index = next(
                (position for position, existing in enumerate(values) if existing == value),
                None,
            )
            if index is None:
                index = next(
                    (
                        position
                        for position, existing in enumerate(values)
                        if existing.casefold() == folded
                    ),
                    None,
                )
            if index is None:
                self._write(f"That {label[:-1]} is not configured.")
                return
            match = values.pop(index)
            try:
                self._save_config()
            except BaseException:
                values.insert(index, match)
                raise
            self._write(self._paint(f"Removed {label[:-1]}.", "33"))
            return
        raise RedactionDriftError(
            f"unknown {label} action: {action}; use {usage} add|list|remove TEXT",
            code="console_usage",
        )

    def remove_policy_entry(self, kind: str, index: int) -> str:
        """Remove one keyword or cue by position and save it.

        The shell removes the row the operator selected, so it does not rely
        on matching text: a term saved with surrounding spaces or a case
        variant of another term is still removed exactly. The entry is put
        back if the save fails.
        """

        values = {
            "keywords": self.config.keywords,
            "start": self.config.start_cues,
            "end": self.config.end_cues,
        }.get(kind)
        if values is None or type(index) is not int or not 0 <= index < len(values):
            raise RedactionDriftError(
                "that policy entry no longer exists", code="console_setting_unknown"
            )
        removed = values.pop(index)
        try:
            self._save_config()
        except BaseException:
            values.insert(index, removed)
            raise
        return removed

    def dispatch(self, line: str) -> bool:
        parts = line.strip().split(maxsplit=1)
        if not parts:
            return True
        command = parts[0].lower()
        raw_arguments = parts[1] if len(parts) == 2 else ""
        arguments = raw_arguments.split()
        known = {
            "/start",
            "/inspect",
            "/status",
            "/preview",
            "/rebuild",
            "/config",
            "/keywords",
            "/cues",
            "/timeout",
            "/quit",
            "/exit",
            "/help",
        }
        # Accept every command with or without the leading slash: a bare
        # "status" or "quit" means the slashed command, not a typo.
        if not command.startswith("/") and f"/{command}" in known:
            command = f"/{command}"
        if command in {"/quit", "/exit"}:
            return False
        if command == "/help":
            self.help()
        elif command == "/start":
            self.start()
        elif command == "/inspect":
            self.inspect()
        elif command == "/status":
            if arguments not in ([], ["json"]):
                raise RedactionDriftError("use /status or /status json", code="console_usage")
            self.status(as_json=arguments == ["json"])
        elif command == "/preview":
            self.preview()
        elif command == "/rebuild":
            self.rebuild()
        elif command == "/config":
            self.show_config()
        elif command == "/keywords":
            self._edit_values(self.config.keywords, raw_arguments, "keywords", "/keywords")
        elif command == "/cues":
            cue_parts = raw_arguments.split(maxsplit=1)
            if not cue_parts or cue_parts == ["list"]:
                # Bare /cues lists both kinds, the way bare /keywords lists.
                self._write("Start cues")
                self._list_command(self.config.start_cues, "start cues")
                self._write("End cues")
                self._list_command(self.config.end_cues, "end cues")
                return True
            if cue_parts[0] not in {"start", "end"}:
                raise RedactionDriftError(
                    "use /cues start|end add|list|remove TEXT", code="console_usage"
                )
            cue_kind = cue_parts[0]
            cue_arguments = cue_parts[1] if len(cue_parts) == 2 else ""
            label = f"{cue_kind} cues"
            values = self.config.start_cues if cue_kind == "start" else self.config.end_cues
            self._edit_values(values, cue_arguments, label, f"/cues {cue_kind}")
        elif command == "/timeout":
            if arguments == ["clear"]:
                previous = self.config.timeout_minutes
                self.config.timeout_minutes = None
                try:
                    self._save_config()
                except BaseException:
                    self.config.timeout_minutes = previous
                    raise
                self._write("Timeout cleared.")
            elif len(arguments) == 2 and arguments[0] == "set":
                if "_" in arguments[1]:
                    # float() accepts underscored digits ("1_0" becomes 10.0);
                    # the id coercers refuse that remapping, so this does too.
                    raise RedactionDriftError(
                        f"timeout must be a number of minutes: {arguments[1]!r}",
                        code="console_timeout_invalid",
                    )
                try:
                    minutes = float(arguments[1])
                except (ValueError, OverflowError):
                    raise RedactionDriftError(
                        f"timeout must be a number of minutes: {arguments[1]!r}",
                        code="console_timeout_invalid",
                    ) from None
                # Validate before touching the config: an assigned bad value
                # would ride along with the next unrelated save.
                if not math.isfinite(minutes) or minutes <= 0:
                    raise RedactionDriftError(
                        "timeout must be a finite number of minutes above zero",
                        code="console_timeout_invalid",
                    )
                previous = self.config.timeout_minutes
                self.config.timeout_minutes = minutes
                try:
                    self._save_config()
                except BaseException:
                    self.config.timeout_minutes = previous
                    raise
                self._write(self._paint("Timeout saved.", "32"))
            else:
                raise RedactionDriftError(
                    "use /timeout set MINUTES or /timeout clear", code="console_usage"
                )
        else:
            raise unknown_command(command, known)
        return True

    def run(self) -> int:
        self.banner()
        self.help()
        while True:
            try:
                line = self.input("jaenys > ")
            except (EOFError, KeyboardInterrupt, OSError, ValueError):
                self._write("\nGoodbye.")
                return 0
            try:
                if not self.dispatch(line):
                    self._write("Goodbye.")
                    return 0
            except RedactionDriftError as exc:
                self._write(self._paint(f"Refused [{exc.code}]: {exc}", "31"))
            except (EOFError, KeyboardInterrupt, OSError, ValueError):
                # A nested prompt (during /start or a /rebuild confirmation)
                # can be interrupted; cancel the command, not the console.
                self._write("\nCancelled.")


def run_console(*, config_path: Path | str | None = None) -> int:
    """Launch the interactive console."""

    return JaenysConsole(config_path=config_path).run()
