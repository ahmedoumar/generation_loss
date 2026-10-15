"""Regression tests for robust count parsing and finite-answer decoding."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from genloss.constrained_decoding import build_count_constraint
from genloss.parsing import (
    PARSER_VERSION,
    TAGGED_PARSER_VERSION,
    CountParseResult,
    ParseStatus,
    answer_token_index_from_generated_ids,
    parse_count,
    parse_count_result,
    parse_count_result_from_row,
    parse_tagged_count_result,
)


def test_exact_formats_and_bounds():
    braced = parse_count_result("{17}", low=1, high=30)
    assert braced.value == 17
    assert braced.status == ParseStatus.VALID
    assert braced.rule == "exact_braced"
    assert braced.format_compliant
    assert braced.span == (1, 3)

    bare = parse_count_result(" 17 ", low=1, high=30)
    assert bare.value == 17
    assert bare.rule == "exact_bare"
    assert not bare.format_compliant

    out_of_range = parse_count_result("{40}", low=1, high=30)
    assert out_of_range.value == 40
    assert out_of_range.status == ParseStatus.OUT_OF_RANGE
    assert parse_count("{40}", low=1, high=30) == 40
    assert parse_count("{40}", low=1, high=30, valid_only=True) is None


def test_explicit_final_field_overrides_incidental_numbers_and_corrections():
    result = parse_count_result("Final answer: 18 (confidence: 90%).", low=1, high=30)
    assert result.value == 18
    assert result.status == ParseStatus.VALID
    assert result.rule == "explicit_final_integer"

    corrected = parse_count_result("Answer {17}; correction: {18}", low=1, high=30)
    assert corrected.value == 18
    assert corrected.candidates == (17, 18)


def test_conflicting_or_nonintegral_free_form_answers_are_not_guessed():
    for response, candidates in (
        ("There are 17 objects in row 2.", (17, 2)),
        ("The valid range is 1-30.", (1, 30)),
        ("It is one or two.", (1, 2)),
    ):
        result = parse_count_result(response, low=1, high=30)
        assert result.status == ParseStatus.AMBIGUOUS
        assert result.value is None
        assert result.candidates == candidates

    decimal = parse_count_result("About 12.5 objects.", low=1, high=30)
    assert decimal.status == ParseStatus.MISSING
    assert decimal.value is None


def test_number_words_cover_out_of_range_and_unicode_hyphens():
    result = parse_count_result("The answer is thirty‑one.", low=1, high=30)
    assert result.value == 31
    assert result.status == ParseStatus.OUT_OF_RANGE
    assert result.rule == "sole_number_word"

    negative = parse_count_result("{-1}", low=1, high=30)
    assert negative.value == -1
    assert negative.status == ParseStatus.OUT_OF_RANGE


def test_strict_tagged_parser_ignores_rationale_numbers_without_redefining_count_v2():
    text = "I found 2 groups, then counted 3 and 4 objects. <final>7</final>"
    tagged = parse_tagged_count_result(text, low=1, high=20)
    assert tagged.value == 7
    assert tagged.status == ParseStatus.VALID
    assert tagged.rule == "tagged_final_integer"
    assert tagged.format_compliant
    assert tagged.parser_version == TAGGED_PARSER_VERSION

    legacy = parse_count_result(text, low=1, high=20)
    assert legacy.status == ParseStatus.AMBIGUOUS
    assert legacy.parser_version == PARSER_VERSION


def test_strict_tagged_parser_rejects_multiple_and_malformed_tags():
    multiple = parse_tagged_count_result(
        "<final>7</final> revised <final>8</final>", low=1, high=20
    )
    assert multiple.status == ParseStatus.AMBIGUOUS
    assert multiple.value is None
    assert multiple.candidates == (7, 8)

    for text in (
        "<FINAL>7</FINAL>",
        "<final>7",
        "<final>seven</final>",
        "<final>7</final><final>",
        "<final><final>7</final></final>",
    ):
        result = parse_tagged_count_result(text, low=1, high=20)
        assert result.status == ParseStatus.MALFORMED
        assert result.value is None


def test_strict_tagged_parser_bounds_and_terminal_format_are_separate():
    trailing = parse_tagged_count_result(
        "Reasoning first. <final>12</final> extra", low=1, high=20
    )
    assert trailing.status == ParseStatus.VALID
    assert trailing.value == 12
    assert not trailing.format_compliant

    out_of_range = parse_tagged_count_result("<final>21</final>", low=1, high=20)
    assert out_of_range.status == ParseStatus.OUT_OF_RANGE
    assert out_of_range.value == 21
    assert out_of_range.format_compliant

    missing = parse_tagged_count_result("I counted 12 objects.", low=1, high=20)
    assert missing.status == ParseStatus.MISSING
    assert missing.value is None


def test_parse_result_round_trip_and_row_reuse():
    original = parse_count_result("{23}", low=1, high=30)
    restored = CountParseResult.from_dict(original.to_dict())
    assert restored == original
    row = {"model_response": "{23}", "count_parse": original.to_dict()}
    reused = parse_count_result_from_row(row, low=1, high=30)
    assert reused == original
    assert reused.parser_version == PARSER_VERSION

    reparsed = parse_count_result_from_row(
        {**row, "model_response": "{24}"},
        low=1,
        high=30,
    )
    assert reparsed.value == 24


class OffsetTokenizer:
    pieces = {10: "{", 11: "17", 12: "}"}

    def decode(self, ids, **_kwargs):
        return "".join(self.pieces[int(token_id)] for token_id in ids)

    def __call__(self, text, **_kwargs):
        assert text == "{17}"
        return {
            "input_ids": [10, 11, 12],
            "offset_mapping": [(0, 1), (1, 3), (3, 4)],
        }


class PrefixDecodeTokenizer:
    pieces = {10: "{", 11: "17", 12: "}"}

    def decode(self, ids, **_kwargs):
        return "".join(self.pieces[int(token_id)] for token_id in ids)


def test_answer_token_index_uses_offsets_then_compositional_prefix_fallback():
    assert answer_token_index_from_generated_ids([10, 11, 12], OffsetTokenizer()) == (
        1,
        (1, 3),
    )
    assert answer_token_index_from_generated_ids(
        [10, 11, 12],
        PrefixDecodeTokenizer(),
    ) == (1, (1, 3))


class CountTokenizer:
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        mapping = {"{1}": [10, 1, 11], "{2}": [10, 2, 11]}
        return mapping[text]


def test_finite_answer_constraint_follows_candidate_trie():
    constraint = build_count_constraint(CountTokenizer(), [1, 2], prompt_length=2)
    assert constraint.max_answer_tokens == 3
    assert constraint(0, [8, 9]) == [10]
    assert constraint(0, [8, 9, 10]) == [1, 2]
    assert constraint(0, [8, 9, 10, 1]) == [11]
    assert constraint(0, [8, 9, 10, 1, 11]) == [0]
    assert constraint(0, [8, 9, 99]) == [0]
