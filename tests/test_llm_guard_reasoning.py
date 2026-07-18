"""Reasoning-block stripping and strict JSON parsing behavior."""

from __future__ import annotations

import json
import time

import pytest

import local_llm_guard.reasoning as reasoning_module
from local_llm_guard import (
    ReasoningJSONError,
    parse_json_content,
    strip_json_wrapper,
    strip_reasoning_blocks,
)


def test_parse_json_content_strips_thinking_block_and_code_fence() -> None:
    content = '<think>private chain of thought</think>\n```json\n{"flag": true}\n```'

    assert parse_json_content(content) == {"flag": True}


def test_strip_reasoning_blocks_drops_unterminated_trailing_block() -> None:
    truncated = '{"flag": true}\n<think>this response was cut off mid-reason'

    assert strip_reasoning_blocks(truncated) == '{"flag": true}'


def test_strip_reasoning_blocks_entirely_reasoning_content_is_empty() -> None:
    assert strip_reasoning_blocks("<think>entirely reasoning, no close tag") == ""


def test_parse_json_content_preserves_literal_tag_in_string_value() -> None:
    """A valid answer that merely mentions a tag inside a string must survive."""

    content = '{"summary": "the user said to <think> about it later"}'

    assert parse_json_content(content) == {"summary": "the user said to <think> about it later"}


def test_parse_json_content_fenced_json_with_literal_tag_value() -> None:
    content = '```json\n{"note": "close the block with </think>"}\n```'

    assert parse_json_content(content) == {"note": "close the block with </think>"}


def test_parse_json_content_supports_same_line_object_fence() -> None:
    assert parse_json_content('```json{"ok": true}```') == {"ok": True}


def test_parse_json_content_supports_same_line_array_fence() -> None:
    assert parse_json_content("```json[1, 2]```", require_object=False) == [1, 2]


@pytest.mark.parametrize(
    "content",
    [
        '{"role": "reader", "role": "writer"}',
        '```json\n{"outer": {"flag": false, "flag": true}}\n```',
        '<think>checking</think>{"value": 1, "value": 2}',
    ],
)
def test_parse_json_content_rejects_duplicate_object_keys(content: str) -> None:
    with pytest.raises(ReasoningJSONError, match="not valid JSON"):
        parse_json_content(content)


@pytest.mark.parametrize("fence_body", ["json5", "jsontrue"])
def test_json_prefix_is_not_removed_without_a_label_boundary(fence_body: str) -> None:
    content = f"```{fence_body}```"

    assert strip_json_wrapper(content) == fence_body
    with pytest.raises(ReasoningJSONError):
        parse_json_content(content, require_object=False)


def test_four_backtick_json_fence_can_contain_triple_backticks() -> None:
    content = '````json\n{"code": "```"}\n````'

    assert parse_json_content(content) == {"code": "```"}


def test_valid_fenced_json_does_not_run_reasoning_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_cleanup(_content: str) -> str:
        raise AssertionError("reasoning cleanup should not run")

    monkeypatch.setattr(reasoning_module, "strip_reasoning_blocks", fail_cleanup)

    assert parse_json_content('```json\n{"ok": true}\n```') == {"ok": True}


def test_leading_reasoning_does_not_change_literal_tags_in_json_strings() -> None:
    content = (
        '<think>private planning</think>{"note": "keep <think>literal</think> text", "ok": true}'
    )

    assert parse_json_content(content) == {
        "note": "keep <think>literal</think> text",
        "ok": True,
    }


def test_leading_reasoning_preserves_tags_after_escaped_quotes() -> None:
    content = (
        "<analysis>discard this</analysis>"
        '{"note": "say \\"keep <think>this</think>\\"", "ok": true}'
    )

    assert parse_json_content(content) == {
        "note": 'say "keep <think>this</think>"',
        "ok": True,
    }


def test_unmatched_quote_inside_reasoning_does_not_hide_its_closing_tag() -> None:
    content = '<think>He said "unfinished</think>\n{"ok": true}'

    assert strip_reasoning_blocks(content) == '{"ok": true}'
    assert parse_json_content(content) == {"ok": True}


@pytest.mark.parametrize("before_answer", ["", "\n", "\n\n"])
@pytest.mark.parametrize(
    "reasoning",
    ['a 5" screen.', "use the ` key.", 'say "a" or "b.', 'the 5" one?!', '(5" wide)'],
)
def test_stray_quote_before_a_sentence_end_keeps_the_json_answer(
    reasoning: str, before_answer: str
) -> None:
    answer = '{"answer": 5, "note": "ok"}'
    content = f"<think>{reasoning}</think>{before_answer}{answer}"

    assert strip_reasoning_blocks(content) == answer
    assert parse_json_content(content) == {"answer": 5, "note": "ok"}


@pytest.mark.parametrize("reasoning", ['a 5" screen.', "use the ` key.", 'say "a" or "b!'])
def test_stray_quote_before_a_sentence_end_keeps_the_prose_answer(reasoning: str) -> None:
    content = f"<think>{reasoning}</think>\nThe answer is five."

    assert strip_reasoning_blocks(content) == "The answer is five."


def test_quoted_sentence_with_a_closing_tag_does_not_end_the_block() -> None:
    content = '<think>It says "stop here.</think>" SECRET, then done.</think>answer'

    assert strip_reasoning_blocks(content) == "answer"


def test_many_stray_quotes_before_closing_tags_stay_linear() -> None:
    content = "<think>" + '" x </think>{" ' * 4000 + "}"
    started = time.perf_counter()

    strip_reasoning_blocks(content)

    assert time.perf_counter() - started < 5


def test_quoted_closing_mention_inside_reasoning_does_not_end_the_block() -> None:
    content = '<think>Mention "</think>" here, then finish.</think>{"ok": true}'

    assert strip_reasoning_blocks(content) == '{"ok": true}'
    assert parse_json_content(content) == {"ok": True}


def test_adjacent_independent_quotes_do_not_hide_reasoning_closer() -> None:
    content = '<think>He said "bad"</think>"answer"'

    assert strip_reasoning_blocks(content) == '"answer"'
    assert parse_json_content(content, require_object=False) == "answer"


def test_crossed_nested_tags_inside_an_unmatched_quote_do_not_leak() -> None:
    content = '<think>"<analysis>secret</think>more</analysis>{"ok": true}'

    assert strip_reasoning_blocks(content) == '{"ok": true}'
    assert parse_json_content(content) == {"ok": True}


def test_quoted_nested_tag_example_inside_reasoning_keeps_the_answer() -> None:
    content = '<think>He said "<analysis> tags are neat"</think>{"ok": true}'

    assert strip_reasoning_blocks(content) == '{"ok": true}'
    assert parse_json_content(content) == {"ok": True}


@pytest.mark.parametrize("tag", ["think", "thinking", "reasoning", "analysis"])
@pytest.mark.parametrize(
    ("opening_quote", "closing_quote"),
    [('"', '"'), ("'", "'"), ("`", "`"), ("“", "”"), ("«", "»")],
)
def test_broad_quoted_closing_mention_inside_reasoning_stays_private(
    tag: str,
    opening_quote: str,
    closing_quote: str,
) -> None:
    content = (
        f"<{tag}>He said {opening_quote}use </{tag}> to close{closing_quote} "
        f"then finish.</{tag}>"
        '{"ok": true}'
    )

    assert strip_reasoning_blocks(content) == '{"ok": true}'
    assert parse_json_content(content) == {"ok": True}


def test_json_inside_reasoning_cannot_become_the_answer() -> None:
    content = '<think>He said "mention </think>{"secret": 1}</think>'

    assert strip_reasoning_blocks(content) == ""
    with pytest.raises(ReasoningJSONError):
        parse_json_content(content)


def test_json_inside_reasoning_after_unclosed_fence_cannot_escape() -> None:
    content = '<think>private ```\nliteral </think>{"secret": 1}</think>'

    assert strip_reasoning_blocks(content) == ""
    with pytest.raises(ReasoningJSONError):
        parse_json_content(content)


@pytest.mark.parametrize(
    ("opening_quote", "closing_quote"),
    [('"', '"'), ("'", "'"), ("`", "`"), ("“", "”"), ("‘", "’"), ("«", "»")],
)
def test_truncated_outer_block_cannot_return_private_json_after_a_literal_closer(
    opening_quote: str,
    closing_quote: str,
) -> None:
    content = f'<think>He said {opening_quote}mention </think>{closing_quote}{{"secret": 1}}'

    assert strip_reasoning_blocks(content) == ""
    with pytest.raises(ReasoningJSONError):
        parse_json_content(content)


def test_punctuated_literal_closer_cannot_return_private_json() -> None:
    content = '<think>He wrote "mention:</think>{"secret": 1}'

    assert strip_reasoning_blocks(content) == ""
    with pytest.raises(ReasoningJSONError):
        parse_json_content(content)


def test_unmatched_reasoning_quote_does_not_shift_answer_string_quotes() -> None:
    content = (
        '<think>He said "unfinished</think>{"note": "keep <think>literal</think> text", "ok": true}'
    )

    assert parse_json_content(content) == {
        "note": "keep <think>literal</think> text",
        "ok": True,
    }


def test_unmatched_reasoning_quote_preserves_exact_answer_tag() -> None:
    content = '<think>He said "unfinished</think>{"note": "</think>", "ok": true}'

    assert parse_json_content(content) == {"note": "</think>", "ok": True}


def test_unmatched_quote_does_not_hide_closer_on_its_own_line() -> None:
    content = '<think>He said "unfinished\n</think>\n{"ok": true}'

    assert strip_reasoning_blocks(content) == '{"ok": true}'
    assert parse_json_content(content) == {"ok": True}


def test_unmatched_quote_does_not_hide_orphan_closer_on_its_own_line() -> None:
    content = 'Private reasoning "unfinished\n</think>\n{"ok": true}'

    assert strip_reasoning_blocks(content) == '{"ok": true}'
    assert parse_json_content(content) == {"ok": True}


def test_inline_ambiguous_orphan_closer_refuses_instead_of_leaking_prefix() -> None:
    content = 'Private reasoning "unfinished </think>\n{"ok": true}'

    assert strip_reasoning_blocks(content) == ""
    with pytest.raises(ReasoningJSONError):
        parse_json_content(content)


def test_earlier_valid_boundary_is_not_skipped_after_a_later_invalid_one() -> None:
    content = 'Private “unfinished </think>"abc </think>"'

    assert strip_reasoning_blocks(content) == ""
    with pytest.raises(ReasoningJSONError):
        parse_json_content(content, require_object=False)


def test_shifted_quote_pair_cannot_expose_a_top_level_string_boundary() -> None:
    content = 'Private "unfinished <think>SECRET</think>" answer"'

    assert strip_reasoning_blocks(content) == ""
    with pytest.raises(ReasoningJSONError):
        parse_json_content(content, require_object=False)


def test_many_ambiguous_json_boundaries_refuse_conservatively() -> None:
    content = "Private “unfinished " + "</think>t " * 33

    assert strip_reasoning_blocks(content) == ""


@pytest.mark.parametrize("tag", ["think", "thinking", "reasoning", "analysis"])
@pytest.mark.parametrize(
    ("opening_quote", "closing_quote"),
    [("`", "`"), ("'", "'"), ("“", "”"), ("‘", "’"), ("«", "»")],
)
def test_unmatched_reasoning_quote_does_not_consume_answer_quote_style(
    tag: str,
    opening_quote: str,
    closing_quote: str,
) -> None:
    literal = f"{opening_quote}</{tag}>{closing_quote}"
    content = f"<{tag}>unmatched {opening_quote}tick</{tag}>" + json.dumps(
        {"note": literal, "ok": True}
    )

    assert parse_json_content(content) == {"note": literal, "ok": True}


@pytest.mark.parametrize("tag", ["think", "thinking", "reasoning", "analysis"])
@pytest.mark.parametrize("opening_quote", ["`", "'", "“", "‘", "«"])
def test_mixed_quote_top_level_json_string_keeps_literal_closer(
    tag: str,
    opening_quote: str,
) -> None:
    answer = f"answer </{tag}> text"
    content = f"<{tag}>unmatched {opening_quote}tick</{tag}>" + json.dumps(answer)

    assert parse_json_content(content, require_object=False) == answer


@pytest.mark.parametrize("outer", ["think", "thinking", "reasoning", "analysis"])
@pytest.mark.parametrize("inner", ["think", "thinking", "reasoning", "analysis"])
def test_unmatched_quote_before_nested_closer_keeps_the_answer(
    outer: str,
    inner: str,
) -> None:
    content = f'<{outer}>A<{inner}>B"</{inner}>C</{outer}>\nANSWER'

    assert strip_reasoning_blocks(content) == "ANSWER"


@pytest.mark.parametrize(
    "literal",
    [
        "use </think> {brace}",
        "use </think> [bracket]",
        "use <think> {brace}</think>",
        "use <think> [bracket]</think>",
    ],
)
def test_json_answer_punctuation_does_not_unquote_literal_tags(literal: str) -> None:
    content = "<think>x</think>" + json.dumps({"note": literal, "ok": True})

    assert parse_json_content(content) == {"note": literal, "ok": True}


def test_later_independent_block_does_not_capture_an_earlier_answer() -> None:
    content = '<think>He said "unfinished</think>\nANSWER1<think>x</think>ANSWER2'

    assert strip_reasoning_blocks(content) == "ANSWER1ANSWER2"


def test_later_stray_closer_does_not_capture_an_earlier_answer() -> None:
    content = '<think>He said "unfinished</think>\nANSWER</think>TAIL'

    assert strip_reasoning_blocks(content) == "ANSWERTAIL"


def test_same_line_quote_in_prose_answer_does_not_hide_real_closer() -> None:
    content = '<think>He said "unfinished</think>The answer is "yes".'

    assert strip_reasoning_blocks(content) == 'The answer is "yes".'


def test_same_line_top_level_json_string_answer_is_recovered() -> None:
    content = '<think>He said "unfinished</think>"answer"'

    assert strip_reasoning_blocks(content) == '"answer"'
    assert parse_json_content(content, require_object=False) == "answer"


def test_balanced_prose_quote_with_braces_preserves_literal_tag() -> None:
    content = 'Before "line </think> {brace}" after'

    assert strip_reasoning_blocks(content) == content


def test_balanced_prose_quote_with_braces_preserves_literal_tag_pair() -> None:
    content = 'Before "line <think>x</think> {brace}" after'

    assert strip_reasoning_blocks(content) == content


def test_later_quote_does_not_change_an_earlier_literal_tag_example() -> None:
    content = 'Use "prefix <think>x</think> suffix", then say "done".'

    assert strip_reasoning_blocks(content) == content


def test_apostrophe_inside_single_quoted_prose_does_not_close_quote() -> None:
    content = "He said 'it's </think> literal' after."

    assert strip_reasoning_blocks(content) == content


def test_cleanup_is_idempotent_when_removal_exposes_another_tag() -> None:
    content = '<think>"</think><analysis>"private'

    cleaned = strip_reasoning_blocks(content)

    assert cleaned == ""
    assert strip_reasoning_blocks(cleaned) == cleaned


def test_unmatched_quote_cannot_hide_an_orphan_closer() -> None:
    content = 'Private reasoning "unfinished</think>\n{"ok": true}'

    assert strip_reasoning_blocks(content) == '{"ok": true}'
    assert parse_json_content(content) == {"ok": True}


def test_unmatched_quote_cannot_hide_a_complete_reasoning_block() -> None:
    content = 'Private "unfinished <think>SECRET</think>\n{"ok": true}'

    cleaned = strip_reasoning_blocks(content)

    assert "SECRET" not in cleaned
    assert "<think>" not in cleaned
    assert "</think>" not in cleaned


@pytest.mark.parametrize(
    "text",
    [
        "Use “</think>” to close the block.",
        "Use ‘</think>’ to close the block.",
        "Use «</think>» to close the block.",
        "Use ``</think>`` to close the block.",
    ],
)
def test_common_quote_and_inline_code_styles_protect_literal_tags(text: str) -> None:
    assert strip_reasoning_blocks(text) == text


def test_unclosed_fence_inside_reasoning_drops_the_private_tail() -> None:
    content = "<think>private start ```\nliteral </think>\nstill private"

    assert strip_reasoning_blocks(content) == ""


def test_truncated_json_fence_cleanup_is_linear_shape() -> None:
    content = "```json\n" + " " * 100_000 + "x"

    assert strip_json_wrapper(content) == content.strip()


def test_many_unterminated_tag_prefixes_are_plain_text() -> None:
    content = "<think " * 20_000

    assert strip_reasoning_blocks(content) == content.strip()


def test_many_ambiguous_closers_do_not_rescan_the_quote_prefix() -> None:
    content = 'x"' + " </think>" * 10_000

    assert strip_reasoning_blocks(content) == content


def test_parse_json_content_raises_on_non_json() -> None:
    with pytest.raises(ReasoningJSONError):
        parse_json_content("not json at all")


def test_parse_json_content_raises_on_non_object_when_require_object() -> None:
    with pytest.raises(ReasoningJSONError):
        parse_json_content("[1, 2, 3]", require_object=True)


def test_parse_json_content_allows_json_list_when_require_object_false() -> None:
    assert parse_json_content("[1, 2, 3]", require_object=False) == [1, 2, 3]


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_parse_json_content_rejects_non_finite_numbers(constant: str) -> None:
    with pytest.raises(ReasoningJSONError):
        parse_json_content(f'{{"value": {constant}}}')


@pytest.mark.parametrize("number", ["1e400", "-1e400", "1e999999"])
def test_parse_json_content_rejects_float_overflow(number: str) -> None:
    with pytest.raises(ReasoningJSONError):
        parse_json_content(f'{{"value": {number}}}')


def test_parse_json_content_accepts_a_large_finite_float() -> None:
    assert parse_json_content('{"value": 1e308}') == {"value": 1e308}


def test_parse_json_content_wraps_recursion_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_parse(_content: str, **_kwargs: object) -> object:
        raise RecursionError("synthetic nesting failure")

    monkeypatch.setattr(reasoning_module.json, "loads", fail_parse)
    with pytest.raises(ReasoningJSONError):
        parse_json_content("{}")


def test_parse_json_content_wraps_integer_limit_errors() -> None:
    content = '{"value": ' + "9" * 10000 + "}"

    with pytest.raises(ReasoningJSONError):
        parse_json_content(content)


def test_parse_json_content_handles_nested_and_multiple_think_blocks() -> None:
    content = (
        "<think>outer <reasoning>nested</reasoning> still thinking</think>"
        '{"a": 1}'
        "<analysis>trailing analysis block</analysis>"
    )

    assert parse_json_content(content) == {"a": 1}


def test_parse_json_content_case_insensitive_tags() -> None:
    content = '<THINK>upper case reasoning tag</THINK>\n{"ok": true}'

    assert parse_json_content(content) == {"ok": True}


def test_opening_tag_attributes_are_supported() -> None:
    content = '<think data-source="local">discard this</think>{"ok": true}'

    assert parse_json_content(content) == {"ok": True}


@pytest.mark.parametrize(
    "text",
    [
        "Keep <think-more>this</think-more> text.",
        "Keep <thinking.out-loud>this</thinking.out-loud> text.",
        "Keep <analysis_result>this</analysis_result> text.",
        "Keep <reasoning/example>this</reasoning/example> text.",
    ],
)
def test_longer_tag_names_are_not_reasoning_markers(text: str) -> None:
    assert strip_reasoning_blocks(text) == text


def test_strip_reasoning_blocks_nested_blocks() -> None:
    nested = "<think>a<think>b</think>c</think>ANSWER"

    assert strip_reasoning_blocks(nested) == "ANSWER"


def test_strip_reasoning_blocks_three_nested_same_name_blocks() -> None:
    nested = "<think>a<think>b<think>c</think>d</think>e</think>ANSWER"

    assert strip_reasoning_blocks(nested) == "ANSWER"


def test_strip_reasoning_blocks_unclosed_outer_with_closed_inner() -> None:
    truncated = "<think>outer<think>inner</think>still outer reasoning"

    assert strip_reasoning_blocks(truncated) == ""


def test_strip_reasoning_blocks_mixed_nested_tags() -> None:
    nested = "<think>a<analysis>b</analysis>c</think>ANSWER"

    assert strip_reasoning_blocks(nested) == "ANSWER"


def test_strip_reasoning_blocks_crossed_tags_does_not_leak_inner_text() -> None:
    crossed = "<think>a<analysis>b</think>c</analysis>ANSWER"

    assert strip_reasoning_blocks(crossed) == "ANSWER"


def test_many_unmatched_closers_do_not_change_unclosed_block_behavior() -> None:
    content = "<think>" * 2000 + "</analysis>" * 2000

    assert strip_reasoning_blocks(content) == ""


def test_many_single_quoted_tag_examples_are_preserved() -> None:
    content = " ".join(["'<think>x</think>'"] * 2000)

    assert strip_reasoning_blocks(content) == content


def test_possessive_apostrophe_does_not_shield_an_unclosed_block() -> None:
    content = "users'<think>hidden reasoning"

    assert strip_reasoning_blocks(content) == "users'"


def test_strip_reasoning_blocks_orphan_closing_tag() -> None:
    orphan = 'some reasoning</think>{"ok": true}'

    result = strip_reasoning_blocks(orphan)
    # The orphan closing tag is removed along with everything before it.
    assert result == '{"ok": true}'

    # Verify JSON parsing works on the cleaned result.
    assert parse_json_content(orphan) == {"ok": True}


def test_strip_reasoning_blocks_normal_answer_untouched() -> None:
    normal = '{"answer": "hello"}'

    assert strip_reasoning_blocks(normal) == normal


def test_quoted_closing_tag_mention_is_answer_text() -> None:
    """Answer text that MENTIONS the tag must survive: it is not a marker."""

    text = 'The literal tag "</think>" marks the end of reasoning.'

    assert strip_reasoning_blocks(text) == text


def test_quoted_opening_tag_mention_is_answer_text() -> None:
    text = 'Wrap chain-of-thought in "<think>" before answering.'

    assert strip_reasoning_blocks(text) == text


def test_backtick_wrapped_tag_mention_is_answer_text() -> None:
    text = "Use `</think>` to close the block."

    assert strip_reasoning_blocks(text) == text


def test_quoted_paired_block_mention_is_answer_text() -> None:
    text = 'The pattern "<think>x</think>" is removed by the cleaner.'

    assert strip_reasoning_blocks(text) == text


def test_real_orphan_after_quoted_mention_still_strips() -> None:
    """Quote awareness must not weaken real stripping: the bare tag still wins."""

    orphan = 'reasoning that mentions "</think>" in passing</think>{"ok": true}'

    assert strip_reasoning_blocks(orphan) == '{"ok": true}'
    assert parse_json_content(orphan) == {"ok": True}


def test_later_orphan_closing_tags_do_not_delete_the_answer() -> None:
    content = 'preamble</think>{"ok": true}</analysis>'

    assert strip_reasoning_blocks(content) == '{"ok": true}'
    assert parse_json_content(content) == {"ok": True}


def test_stray_closing_tag_after_paired_block_keeps_the_answer() -> None:
    content = '<think>x</think>{"answer": 42}</think>'

    assert strip_reasoning_blocks(content) == '{"answer": 42}'
    assert parse_json_content(content) == {"answer": 42}


def test_quoted_opening_tag_with_explanatory_text_is_preserved() -> None:
    text = 'He said "<think> tags are neat" and moved on.'

    assert strip_reasoning_blocks(text) == text


def test_unclosed_quoted_opening_tag_with_explanatory_text_is_preserved() -> None:
    text = 'He said "<think> tags are neat.'

    assert strip_reasoning_blocks(text) == text


def test_closing_quote_before_unclosed_tag_does_not_protect_it() -> None:
    """A quote that closes an earlier phrase must not shield an unclosed block."""

    truncated = 'he finished "the phrase"<think>secret reasoning'

    assert strip_reasoning_blocks(truncated) == 'he finished "the phrase"'


def test_closing_backtick_before_unclosed_tag_does_not_protect_it() -> None:
    truncated = "run `cmd`<think>hidden reasoning here"

    assert strip_reasoning_blocks(truncated) == "run `cmd`"


def test_contraction_before_unclosed_tag_does_not_protect_it() -> None:
    """An apostrophe in a leading word must not shield an unclosed block."""

    truncated = "Here's the summary. <think>Okay, the request is about beta features and"

    assert strip_reasoning_blocks(truncated) == "Here's the summary."


def test_contraction_before_paired_block_keeps_leading_answer() -> None:
    text = "Here's what I found. <think>the note looks off</think>The answer is 42."

    assert strip_reasoning_blocks(text) == "Here's what I found. The answer is 42."


def test_two_contractions_around_paired_block_still_strips() -> None:
    text = "It's done. <think>they're wrong</think>Final."

    assert strip_reasoning_blocks(text) == "It's done. Final."


@pytest.mark.parametrize("content", [None, 7, {"ok": True}])
def test_parse_json_content_rejects_non_string_content(content: object) -> None:
    with pytest.raises(ReasoningJSONError, match="must be a string"):
        parse_json_content(content)  # type: ignore[arg-type]


def test_fenced_literal_tag_is_answer_text() -> None:
    """A tag shown inside a code fence is example text, not a reasoning marker."""

    text = "```\n<think>\n```\nThe answer is 42."

    assert strip_reasoning_blocks(text) == text


def test_fenced_paired_block_is_answer_text() -> None:
    text = "Example: ```<think>x</think>``` shows the format.\nThe answer is 42."

    assert strip_reasoning_blocks(text) == text


def test_longer_fence_protects_a_triple_backtick_example() -> None:
    text = "````\n```\n<think>example</think>\n```\n````"

    assert strip_reasoning_blocks(text) == text


def test_quote_inside_fence_does_not_capture_a_later_reasoning_block() -> None:
    text = '```\n"\n```\n<think>discard this </think>ANSWER'

    assert strip_reasoning_blocks(text) == '```\n"\n```\nANSWER'


def test_real_reasoning_block_containing_a_fence_still_strips() -> None:
    """A fence nested inside a real reasoning block does not shield it."""

    text = "<think>reasoning with ```code``` inside</think>ANSWER"

    assert strip_reasoning_blocks(text) == "ANSWER"


def test_self_closing_reasoning_tag_does_not_consume_the_answer() -> None:
    text = "<think />The answer is 42."

    assert strip_reasoning_blocks(text) == text


@pytest.mark.parametrize("content", [None, 7, {"value": "text"}])
def test_direct_cleanup_helpers_reject_non_string_content(content: object) -> None:
    with pytest.raises(ReasoningJSONError, match="must be a string"):
        strip_reasoning_blocks(content)  # type: ignore[arg-type]


@pytest.mark.parametrize("require_object", [None, 0, 1, "true"])
def test_parse_json_content_requires_a_boolean_object_option(
    require_object: object,
) -> None:
    with pytest.raises(ReasoningJSONError, match="must be a boolean"):
        parse_json_content("{}", require_object=require_object)  # type: ignore[arg-type]
