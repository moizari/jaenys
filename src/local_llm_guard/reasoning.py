"""Utilities for open-weight reasoning models (Qwen3/Gemma-style).

These models emit ``<think>``/``<reasoning>``/``<analysis>`` blocks ahead of
(or instead of) the actual answer. This module strips those blocks --
including truncated/unclosed ones from a cut-off response -- before display
or JSON parsing.

This module does NOT do retry-with-repair-prompt schema validation; compose
it with a library like Instructor, Guardrails, or Outlines for that.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

__all__ = [
    "ReasoningJSONError",
    "strip_reasoning_blocks",
    "strip_json_wrapper",
    "parse_json_content",
]

_REASONING_TAG_RE = re.compile(
    r"<(?P<closing>/)?(?P<tag>think|thinking|reasoning|analysis)"
    r"(?P<tail>(?:\s[^<>]*)?)>",
    flags=re.IGNORECASE,
)
_QUOTE_PAIRS = (
    ('"', '"'),
    ("'", "'"),
    ("`", "`"),
    ("“", "”"),
    ("‘", "’"),
    ("«", "»"),
    ("‹", "›"),
)
_SENTENCE_ENDINGS = frozenset(".!?)\u2026")
_QUOTE_CHARACTERS = frozenset("\"'`“”‘’«»‹›")


class ReasoningJSONError(RuntimeError):
    """Raised when a model response cannot be parsed as the expected JSON."""


def _reject_json_constant(_value: str) -> None:
    raise ValueError("non-finite JSON number")


def _parse_finite_json_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("non-finite JSON number")
    return parsed


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _load_json_text(text: str) -> Any:
    return json.loads(
        text,
        parse_constant=_reject_json_constant,
        parse_float=_parse_finite_json_float,
        object_pairs_hook=_unique_json_object,
    )


def _reasoning_tag_matches(text: str) -> list[re.Match[str]]:
    return [
        match
        for match in _REASONING_TAG_RE.finditer(text)
        if match.group("closing") or not match.group("tail").rstrip().endswith("/")
    ]


def _backtick_run_end(text: str, start: int) -> int:
    end = start
    while end < len(text) and text[end] == "`":
        end += 1
    return end


def _fence_regions(text: str) -> tuple[tuple[tuple[int, int], ...], int | None]:
    """Return closed backtick-fence spans and an optional unclosed tail."""

    closed: list[tuple[int, int]] = []
    offset = 0
    while True:
        opening = text.find("```", offset)
        if opening < 0:
            return tuple(closed), None
        opening_end = _backtick_run_end(text, opening)
        opening_width = opening_end - opening
        search_from = opening_end
        while True:
            closing = text.find("```", search_from)
            if closing < 0:
                return tuple(closed), opening
            closing_end = _backtick_run_end(text, closing)
            if closing_end - closing >= opening_width:
                closed.append((opening, closing_end))
                offset = closing_end
                break
            search_from = closing_end


def _quote_can_open(text: str, index: int, opener: str) -> bool:
    if opener not in {"'", "‘"}:
        return True
    return index == 0 or not text[index - 1].isalnum()


def _quote_can_close(text: str, index: int, closer: str) -> bool:
    if closer not in {"'", "’"}:
        return True
    return not (
        index > 0
        and index + len(closer) < len(text)
        and text[index - 1].isalnum()
        and text[index + len(closer)].isalnum()
    )


def _scan_all_quote_regions(
    text: str,
    tag_ends: dict[int, int],
    closed_fences: tuple[tuple[int, int], ...],
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Scan every supported quote delimiter in one pass."""

    closed: list[tuple[int, int]] = []
    ambiguous: list[tuple[int, int]] = []
    opening: int | None = None
    active_opener = ""
    active_closer = ""
    saw_tag = False
    first_tag_end: int | None = None
    escaped = False
    index = 0
    delimiters = (("``", "``"), *_QUOTE_PAIRS)
    fence_ends = dict(closed_fences)
    while index < len(text):
        fence_end = fence_ends.get(index)
        if fence_end is not None:
            index = fence_end
            continue

        tag_end = tag_ends.get(index)
        if tag_end is not None:
            if opening is not None:
                saw_tag = True
                if first_tag_end is None:
                    first_tag_end = tag_end
            index = tag_end
            continue

        if opening is None:
            if text.startswith("```", index):
                index += 3
                continue
            delimiter = next(
                (
                    (opener, closer)
                    for opener, closer in delimiters
                    if text.startswith(opener, index) and _quote_can_open(text, index, opener)
                ),
                None,
            )
            if delimiter is None:
                index += 1
                continue
            active_opener, active_closer = delimiter
            opening = index
            saw_tag = False
            first_tag_end = None
            escaped = False
            index += len(active_opener)
            continue

        character = text[index]
        if escaped:
            escaped = False
            index += 1
        elif character == "\\":
            escaped = True
            index += 1
        elif text.startswith(active_closer, index) and _quote_can_close(
            text,
            index,
            active_closer,
        ):
            closed.append((opening, index + len(active_closer)))
            opening = None
            saw_tag = False
            first_tag_end = None
            index += len(active_closer)
            active_opener = ""
            active_closer = ""
        else:
            index += 1

    if opening is not None and saw_tag and first_tag_end is not None:
        boundaries = [
            position for marker in "\r\n{[" if (position := text.find(marker, first_tag_end)) >= 0
        ]
        ambiguous.append((opening, min(boundaries, default=len(text))))
    return closed, ambiguous


def _quote_regions(
    text: str,
    raw_matches: list[re.Match[str]],
    closed_fences: tuple[tuple[int, int], ...],
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Return closed literal spans and ambiguous quote tails containing tags."""

    tag_ends = {match.start(): match.end() for match in raw_matches}
    closed, ambiguous = _scan_all_quote_regions(text, tag_ends, closed_fences)
    return closed, ambiguous


def _match_span_indexes(
    matches: list[re.Match[str]],
    spans: list[tuple[int, int]],
) -> dict[int, int]:
    """Map each tag start inside a span to that span's index."""

    indexes: dict[int, int] = {}
    span_index = 0
    for match in matches:
        while span_index < len(spans) and spans[span_index][1] <= match.start():
            span_index += 1
        if span_index < len(spans) and spans[span_index][0] <= match.start() < spans[span_index][1]:
            indexes[match.start()] = span_index
    return indexes


def _tag_is_attached(text: str, match: re.Match[str]) -> bool:
    if match.start() == 0:
        return False
    return text[match.start() - 1].isalnum()


def _tag_ends_text(text: str, match: re.Match[str]) -> bool:
    """Return whether a tag directly follows a word or a finished sentence.

    A colon or a space before the tag does not count: both can introduce a
    quoted mention of the tag.
    """

    index = match.start() - 1
    while index >= 0 and text[index] in _SENTENCE_ENDINGS:
        index -= 1
    return index >= 0 and text[index].isalnum()


def _attached_quote_prefix_end(text: str, quote_start: int) -> int | None:
    if quote_start == 0 or not text[quote_start - 1].isalnum():
        return None
    end = quote_start
    while end < len(text) and text[end] in _QUOTE_CHARACTERS:
        end += 1
    return end


def _own_line_tag_starts(
    text: str,
    matches: list[re.Match[str]],
) -> set[int]:
    tag_starts = {match.start() for match in matches}
    own_line: set[int] = set()
    saw_line_break = False
    nonspace_on_line = False
    for index, character in enumerate(text):
        if index in tag_starts and saw_line_break and not nonspace_on_line:
            own_line.add(index)
        if character in "\r\n":
            saw_line_break = True
            nonspace_on_line = False
        elif not character.isspace():
            nonspace_on_line = True
    return own_line


def _span_looks_like_json_string(text: str, span: tuple[int, int]) -> bool:
    index = span[0] - 1
    while index >= 0 and text[index].isspace():
        index -= 1
    return index >= 0 and text[index] in ":[,{"


def _span_is_suspicious(text: str, span: tuple[int, int]) -> bool:
    if span[1] >= len(text):
        return False
    following = text[span[1]]
    return following.isalnum() or following in _QUOTE_CHARACTERS or following in "\\{["


def _span_wraps_exact_tag_example(
    text: str,
    span: tuple[int, int],
    events: list[re.Match[str]],
) -> bool:
    if not events or events[0].group("closing") or not events[-1].group("closing"):
        return False
    prefix = text[span[0] : events[0].start()]
    suffix = text[events[-1].end() : span[1]]
    return prefix in {"'", '"', "`", "``", "“", "‘", "«", "‹"} and suffix in {
        "'",
        '"',
        "`",
        "``",
        "”",
        "’",
        "»",
        "›",
    }


def _later_surplus_by_match(
    span_matches: list[list[re.Match[str]]],
) -> dict[int, int]:
    later: dict[int, int] = {}
    for matches in span_matches:
        surplus: dict[str, int] = {}
        for match in reversed(matches):
            tag = match.group("tag").casefold()
            later[match.start()] = surplus.get(tag, 0)
            if match.group("closing"):
                if not match.group("tail").strip():
                    surplus[tag] = surplus.get(tag, 0) + 1
            else:
                surplus[tag] = max(0, surplus.get(tag, 0) - 1)
    return later


def _json_suffix_is_valid(text: str, start: int) -> bool:
    while start < len(text) and text[start].isspace():
        start += 1
    if start == len(text):
        return False

    end = len(text)
    while end > start and text[end - 1].isspace():
        end -= 1
    first = text[start]
    last = text[end - 1]
    if first == '"':
        escaped = False
        closing = -1
        for index in range(start + 1, end):
            character = text[index]
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                closing = index
                break
        if closing != end - 1:
            return False
    elif first == "{" and last != "}":
        return False
    elif first == "[" and last != "]":
        return False
    elif first == "`" and not text.startswith("```", start):
        return False
    elif first not in '{["-0123456789tfn`':
        return False

    return _is_valid_json_text(strip_json_wrapper(text[start:end]))


def _unprotected_tag_matches(text: str) -> list[re.Match[str]]:
    """Return tags that must be treated as reasoning markers."""

    raw_matches = _reasoning_tag_matches(text)
    if not raw_matches:
        return []
    own_line_starts = _own_line_tag_starts(text, raw_matches)

    closed_fences, unclosed_fence_start = _fence_regions(text)
    closed_quotes, ambiguous_quotes = _quote_regions(text, raw_matches, closed_fences)
    attached_quote_prefix_ends = {
        span[0]: _attached_quote_prefix_end(text, span[0])
        for span in (*closed_quotes, *ambiguous_quotes)
    }
    fence_indexes = _match_span_indexes(raw_matches, list(closed_fences))
    closed_quote_indexes = _match_span_indexes(raw_matches, closed_quotes)
    ambiguous_indexes = _match_span_indexes(raw_matches, ambiguous_quotes)

    closed_quote_matches: list[list[re.Match[str]]] = [[] for _span in closed_quotes]
    ambiguous_matches: list[list[re.Match[str]]] = [[] for _span in ambiguous_quotes]
    for match in raw_matches:
        closed_quote_index = closed_quote_indexes.get(match.start())
        if closed_quote_index is not None and match.start() not in fence_indexes:
            closed_quote_matches[closed_quote_index].append(match)
        ambiguous_index = ambiguous_indexes.get(match.start())
        if ambiguous_index is not None:
            ambiguous_matches[ambiguous_index].append(match)

    outside_events = [
        match
        for match in raw_matches
        if match.start() not in fence_indexes
        and match.start() not in closed_quote_indexes
        and (unclosed_fence_start is None or match.start() < unclosed_fence_start)
    ]
    future_outside_surplus: list[dict[str, int]] = [{} for _span in closed_quotes]
    outside_cursor = len(outside_events) - 1
    outside_surplus: dict[str, int] = {}
    for closed_quote_index in reversed(range(len(closed_quotes))):
        span_end = closed_quotes[closed_quote_index][1]
        while outside_cursor >= 0 and outside_events[outside_cursor].start() >= span_end:
            event = outside_events[outside_cursor]
            tag = event.group("tag").casefold()
            if event.group("closing"):
                if not event.group("tail").strip():
                    outside_surplus[tag] = outside_surplus.get(tag, 0) + 1
            else:
                outside_surplus[tag] = max(0, outside_surplus.get(tag, 0) - 1)
            outside_cursor -= 1
        future_outside_surplus[closed_quote_index] = dict(outside_surplus)

    later_in_closed_quote = _later_surplus_by_match(closed_quote_matches)
    later_in_ambiguous_quote = _later_surplus_by_match(ambiguous_matches)
    closed_quote_modes: dict[int, bool] = {}
    json_boundary_closers: set[int] = set()

    active_openings: dict[str, int] = {}
    matches: list[re.Match[str]] = []
    for match in raw_matches:
        start = match.start()
        tag = match.group("tag").casefold()
        closing = bool(match.group("closing"))

        if start in fence_indexes:
            continue
        if (
            unclosed_fence_start is not None
            and start >= unclosed_fence_start
            and any(active_openings.values())
        ):
            continue
        if closing and match.group("tail").strip():
            continue

        closed_quote_index = closed_quote_indexes.get(start)
        uncertain = False
        later_in_container = 0
        quote_start: int | None = None
        if closed_quote_index is not None:
            mode = closed_quote_modes.get(closed_quote_index)
            if mode is None:
                span = closed_quotes[closed_quote_index]
                span_events = closed_quote_matches[closed_quote_index]
                mode = False
                if not _span_looks_like_json_string(text, span):
                    future = future_outside_surplus[closed_quote_index]
                    for event in span_events:
                        if (
                            event.group("closing")
                            and not event.group("tail").strip()
                            and (_tag_ends_text(text, event) or event.start() in own_line_starts)
                        ):
                            event_tag = event.group("tag").casefold()
                            active_count = active_openings.get(event_tag, 0)
                            suffix_is_json = False
                            local_surplus = later_in_closed_quote.get(event.start(), 0)
                            if active_count and (
                                active_count <= future.get(event_tag, 0)
                                or local_surplus >= active_count
                            ):
                                suffix_is_json = _json_suffix_is_valid(text, event.end())
                            if active_count > future.get(event_tag, 0) or (
                                active_count and suffix_is_json
                            ):
                                if suffix_is_json:
                                    json_boundary_closers.add(event.start())
                                mode = True
                                break
                    if (
                        not mode
                        and not any(active_openings.values())
                        and not _span_wraps_exact_tag_example(text, span, span_events)
                        and _span_is_suspicious(text, span)
                    ):
                        has_opening = any(not event.group("closing") for event in span_events)
                        attached_orphan = any(
                            event.group("closing")
                            and not event.group("tail").strip()
                            and (_tag_is_attached(text, event) or event.start() in own_line_starts)
                            for event in span_events
                        )
                        first_opening = next(
                            (event for event in span_events if not event.group("closing")),
                            None,
                        )
                        hidden_pair = (
                            has_opening
                            and attached_orphan
                            and first_opening is not None
                            and first_opening.start() > span[0] + 1
                        )
                        mode = (not has_opening and attached_orphan) or hidden_pair
                closed_quote_modes[closed_quote_index] = mode
            if not mode:
                continue
            uncertain = True
            later_in_container = later_in_closed_quote.get(start, 0)
            quote_start = closed_quotes[closed_quote_index][0]
        else:
            ambiguous_index = ambiguous_indexes.get(start)
            if ambiguous_index is not None:
                uncertain = True
                later_in_container = later_in_ambiguous_quote.get(start, 0)
                quote_start = ambiguous_quotes[ambiguous_index][0]

        if uncertain:
            if closing:
                active_count = active_openings.get(tag, 0)
                clear_marker = (
                    _tag_is_attached(text, match)
                    or (active_count and _tag_ends_text(text, match))
                    or start in own_line_starts
                    or (
                        quote_start is not None
                        and attached_quote_prefix_ends.get(quote_start) == start
                    )
                )
                if (
                    clear_marker
                    and active_count
                    and later_in_container >= active_count
                    and start not in json_boundary_closers
                ):
                    if _json_suffix_is_valid(text, match.end()):
                        json_boundary_closers.add(start)
                if (
                    not (clear_marker or start in json_boundary_closers)
                    or (
                        active_count
                        and later_in_container >= active_count
                        and start not in json_boundary_closers
                    )
                    or (not active_count and later_in_container)
                ):
                    continue
            else:
                active_count = active_openings.get(tag, 0)
                if any(active_openings.values()):
                    if later_in_container <= active_count:
                        continue
                elif later_in_container == 0 and quote_start == start - 1:
                    continue

        matches.append(match)
        if closing:
            if active_openings.get(tag, 0):
                active_openings[tag] -= 1
            if not any(active_openings.values()):
                if _json_suffix_is_valid(text, match.end()):
                    break
        else:
            active_openings[tag] = active_openings.get(tag, 0) + 1
    return matches


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not spans:
        return []
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            previous_start, previous_end = merged[-1]
            merged[-1] = (previous_start, max(previous_end, end))
        else:
            merged.append((start, end))
    return merged


def _remove_spans(text: str, spans: list[tuple[int, int]]) -> str:
    offset = 0
    kept: list[str] = []
    for start, end in _merge_spans(spans):
        kept.append(text[offset:start])
        offset = end
    kept.append(text[offset:])
    return "".join(kept)


def _strip_reasoning_once(text: str) -> str:
    matches = _unprotected_tag_matches(text)
    open_counts: dict[str, int] = {}
    open_total = 0
    active_start: int | None = None
    remove: list[tuple[int, int]] = []
    orphan_cut = 0
    completed_block = False
    for match in matches:
        tag = match.group("tag").casefold()
        if not match.group("closing"):
            if open_total == 0:
                active_start = match.start()
            open_counts[tag] = open_counts.get(tag, 0) + 1
            open_total += 1
            continue
        if open_counts.get(tag, 0) == 0:
            if open_total == 0:
                if orphan_cut == 0 and not completed_block:
                    orphan_cut = match.end()
                else:
                    remove.append((match.start(), match.end()))
            continue
        open_counts[tag] -= 1
        open_total -= 1
        if open_total == 0 and active_start is not None:
            remove.append((active_start, match.end()))
            active_start = None
            completed_block = True

    if open_total and active_start is not None:
        remove.append((active_start, len(text)))
    if orphan_cut:
        remove.insert(0, (0, orphan_cut))
    return _remove_spans(text, remove).strip()


def _is_valid_json_text(text: str) -> bool:
    try:
        _load_json_text(text)
    except (ValueError, RecursionError):
        return False
    return True


def _has_unresolved_json_boundary(text: str) -> bool:
    raw_matches = _reasoning_tag_matches(text)
    if not raw_matches:
        return False

    closed_fences, _ = _fence_regions(text)
    closed_quotes, ambiguous_quotes = _quote_regions(text, raw_matches, closed_fences)
    boundary_spans = [*closed_quotes, *ambiguous_quotes]
    boundary_indexes = _match_span_indexes(raw_matches, boundary_spans)
    fence_indexes = _match_span_indexes(raw_matches, list(closed_fences))

    structured_attempts = 0
    for match in reversed(raw_matches):
        if not match.group("closing") or match.group("tail").strip():
            continue
        if match.start() in fence_indexes or match.start() not in boundary_indexes:
            continue
        suffix_start = match.end()
        while suffix_start < len(text) and text[suffix_start].isspace():
            suffix_start += 1
        if suffix_start == len(text):
            continue
        prefix = text[suffix_start]
        if prefix not in '{["-0123456789tfn`':
            continue
        if prefix != '"':
            structured_attempts += 1
            if structured_attempts > 32:
                return True
        if _json_suffix_is_valid(text, suffix_start):
            return True
    return False


def strip_reasoning_blocks(text: str) -> str:
    """Remove common thinking/reasoning blocks while preserving the answer.

    Paired, nested, crossed, unclosed, and orphan tags are handled. Closed
    quotes, inline code, and fenced examples stay literal. Ambiguous quote or
    fence tails are resolved conservatively so content still inside a
    reasoning block cannot become the answer.
    """

    if type(text) is not str:
        raise ReasoningJSONError("Model response content must be a string.")

    current = text.strip()
    for _pass in range(8):
        if _is_valid_json_text(current):
            return current
        cleaned = _strip_reasoning_once(current)
        if cleaned == current:
            if _has_unresolved_json_boundary(current):
                return ""
            return current
        current = cleaned

    if _is_valid_json_text(current):
        return current
    if _reasoning_tag_matches(current):
        return ""
    return current


def strip_json_wrapper(text: str) -> str:
    """Remove a whole-response JSON code fence if the model added one."""

    if type(text) is not str:
        raise ReasoningJSONError("Model response content must be a string.")
    cleaned = text.strip()
    if cleaned.startswith("```"):
        opening_end = _backtick_run_end(cleaned, 0)
        closing_start = len(cleaned)
        while closing_start > 0 and cleaned[closing_start - 1] == "`":
            closing_start -= 1
        opening_width = opening_end
        closing_width = len(cleaned) - closing_start
        if closing_start < opening_end or closing_width < opening_width:
            return cleaned

        body = cleaned[opening_end:closing_start].lstrip()
        if body[:4].casefold() == "json":
            remainder = body[4:]
            if not remainder or remainder[0].isspace() or remainder[0] in "{[":
                body = remainder
        return body.strip()
    return cleaned


def parse_json_content(content: str, *, require_object: bool = True) -> Any:
    """Parse strict JSON after known model wrapper cleanup.

    The content is tried as JSON before reasoning stripping, so a valid answer
    whose string values merely mention a tag (``{"note": "<think> later"}``)
    is not mangled by the reasoning cleaner. Only if the direct parse fails is
    the content reparsed with reasoning blocks removed, which is what recovers
    the answer from a response that leads with real reasoning.
    """

    if type(content) is not str:
        raise ReasoningJSONError("Model response content must be a string.")
    if type(require_object) is not bool:
        raise ReasoningJSONError("require_object must be a boolean.")

    fenced = strip_json_wrapper(content)
    try:
        parsed = _load_json_text(fenced)
    except (ValueError, RecursionError):
        pass
    else:
        if require_object and not isinstance(parsed, dict):
            raise ReasoningJSONError("Expected a top-level JSON object.")
        return parsed

    reasoned = strip_json_wrapper(strip_reasoning_blocks(content))
    if reasoned == fenced:
        raise ReasoningJSONError("Model response was not valid JSON.") from None
    try:
        parsed = _load_json_text(reasoned)
    except (ValueError, RecursionError):
        raise ReasoningJSONError("Model response was not valid JSON.") from None
    if require_object and not isinstance(parsed, dict):
        raise ReasoningJSONError("Expected a top-level JSON object.")
    return parsed
