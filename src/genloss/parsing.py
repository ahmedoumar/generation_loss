"""Robust, versioned parsing helpers for count-style model outputs."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Sequence

PARSER_VERSION = "count-v2"
TAGGED_PARSER_VERSION = "tagged-count-v1"


def _build_word_to_int() -> dict[str, int]:
    values = {
        "zero": 0,
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
        "eleven": 11,
        "twelve": 12,
        "thirteen": 13,
        "fourteen": 14,
        "fifteen": 15,
        "sixteen": 16,
        "seventeen": 17,
        "eighteen": 18,
        "nineteen": 19,
    }
    ones = list(values.items())[1:10]
    for tens_word, tens_value in (
        ("twenty", 20),
        ("thirty", 30),
        ("forty", 40),
        ("fifty", 50),
        ("sixty", 60),
        ("seventy", 70),
        ("eighty", 80),
        ("ninety", 90),
    ):
        values[tens_word] = tens_value
        for one_word, one_value in ones:
            values[f"{tens_word} {one_word}"] = tens_value + one_value
            values[f"{tens_word}-{one_word}"] = tens_value + one_value
    return values


WORD_TO_INT = _build_word_to_int()
_WORD_ALTERNATION = "|".join(
    re.escape(word) for word in sorted(WORD_TO_INT, key=len, reverse=True)
)
_WORD_RE = re.compile(
    rf"(?<![A-Za-z])(?:{_WORD_ALTERNATION})(?![A-Za-z])", re.IGNORECASE
)
_INTEGER_RE = re.compile(r"(?<![\w.])[+-]?\d+(?!\w)(?!\.\d)")
_BRACED_RE = re.compile(r"\{\s*([+-]?\d+)\s*\}")
_EXACT_BRACED_RE = re.compile(r"\s*\{\s*([+-]?\d+)\s*\}\s*")
_EXACT_BARE_RE = re.compile(r"\s*([+-]?\d+)\s*")
_EXACT_BOXED_RE = re.compile(r"\s*\\boxed\s*\{\s*([+-]?\d+)\s*\}\s*")
_FINAL_LABEL = (
    r"(?:\bfinal\s+(?:answer|count)\b|\bcorrected\s+(?:answer|count)\b|"
    r"\bcorrection\b|(?:^|\n)\s*answer\b)"
)
_FINAL_INTEGER_RE = re.compile(
    rf"{_FINAL_LABEL}\s*(?:is\b|:|=)?\s*(?:\\boxed\s*)?\{{?\s*([+-]?\d+)\s*\}}?",
    re.IGNORECASE | re.MULTILINE,
)
_FINAL_WORD_RE = re.compile(
    rf"{_FINAL_LABEL}\s*(?:is\b|:|=)?\s*({_WORD_ALTERNATION})(?![A-Za-z])",
    re.IGNORECASE | re.MULTILINE,
)
_DASH_TRANSLATION = str.maketrans(
    {"‐": "-", "‑": "-", "–": "-", "—": "-", "−": "-"}
)
_TAGGED_FINAL_RE = re.compile(r"<final>\s*([+-]?\d+)\s*</final>")
_FINAL_TAG_FRAGMENT_RE = re.compile(r"<\s*/?\s*final\b", re.IGNORECASE)


class ParseStatus(str, Enum):
    """Outcome of count parsing, separated from the extracted numeric value."""

    VALID = "valid"
    OUT_OF_RANGE = "out_of_range"
    AMBIGUOUS = "ambiguous"
    MISSING = "missing"
    INVALID_TYPE = "invalid_type"
    MALFORMED = "malformed"


@dataclass(frozen=True)
class CountParseResult:
    """Auditable result of extracting one count from a response."""

    value: int | None
    status: ParseStatus
    rule: str
    span: tuple[int, int] | None
    candidates: tuple[int, ...]
    raw_text: str | None
    low: int | None = None
    high: int | None = None
    format_compliant: bool = False
    parser_version: str = PARSER_VERSION

    @property
    def is_valid(self) -> bool:
        return self.status == ParseStatus.VALID

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "status": self.status.value,
            "rule": self.rule,
            "span": list(self.span) if self.span is not None else None,
            "candidates": list(self.candidates),
            "raw_text": self.raw_text,
            "low": self.low,
            "high": self.high,
            "format_compliant": self.format_compliant,
            "parser_version": self.parser_version,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CountParseResult":
        span_value = value.get("span")
        span = (
            tuple(int(item) for item in span_value)
            if span_value is not None
            else None
        )
        if span is not None and len(span) != 2:
            raise ValueError(f"Expected a two-element parse span, got {span!r}")
        return cls(
            value=int(value["value"]) if value.get("value") is not None else None,
            status=ParseStatus(str(value["status"])),
            rule=str(value.get("rule", "stored")),
            span=span,
            candidates=tuple(int(item) for item in value.get("candidates", ())),
            raw_text=value.get("raw_text"),
            low=int(value["low"]) if value.get("low") is not None else None,
            high=int(value["high"]) if value.get("high") is not None else None,
            format_compliant=bool(value.get("format_compliant", False)),
            parser_version=str(value.get("parser_version", "unknown")),
        )


def _unique(values: Sequence[int]) -> tuple[int, ...]:
    return tuple(dict.fromkeys(int(value) for value in values))


def _result_for_value(
    *,
    value: int,
    text: str,
    rule: str,
    span: tuple[int, int],
    candidates: Sequence[int] | None = None,
    low: int | None,
    high: int | None,
    format_compliant: bool = False,
) -> CountParseResult:
    in_range = (low is None or value >= low) and (high is None or value <= high)
    return CountParseResult(
        value=value,
        status=ParseStatus.VALID if in_range else ParseStatus.OUT_OF_RANGE,
        rule=rule,
        span=span,
        candidates=_unique(candidates or (value,)),
        raw_text=text,
        low=low,
        high=high,
        format_compliant=format_compliant,
    )


def _word_matches(text: str) -> list[tuple[int, tuple[int, int]]]:
    normalized = text.translate(_DASH_TRANSLATION)
    matches: list[tuple[int, tuple[int, int]]] = []
    for match in _WORD_RE.finditer(normalized):
        word = match.group(0).lower()
        matches.append((WORD_TO_INT[word], match.span(0)))
    return matches


def parse_count_result(
    response: object,
    *,
    low: int | None = None,
    high: int | None = None,
) -> CountParseResult:
    """Extract a count without silently resolving conflicting candidates.

    Exact canonical answers and explicit final-answer fields take precedence.
    Free-form responses are accepted only when every detected number denotes
    the same value. Bounds affect the status, not the retained numeric value.
    """

    if low is not None and high is not None and low > high:
        raise ValueError(f"low must not exceed high: {low} > {high}")
    if not isinstance(response, str):
        return CountParseResult(
            value=None,
            status=ParseStatus.INVALID_TYPE,
            rule="invalid_type",
            span=None,
            candidates=(),
            raw_text=None,
            low=low,
            high=high,
        )
    text = response
    if not text.strip():
        return CountParseResult(
            value=None,
            status=ParseStatus.MISSING,
            rule="empty",
            span=None,
            candidates=(),
            raw_text=text,
            low=low,
            high=high,
        )

    for pattern, rule, compliant in (
        (_EXACT_BRACED_RE, "exact_braced", True),
        (_EXACT_BOXED_RE, "exact_boxed", True),
        (_EXACT_BARE_RE, "exact_bare", False),
    ):
        match = pattern.fullmatch(text)
        if match:
            return _result_for_value(
                value=int(match.group(1)),
                text=text,
                rule=rule,
                span=match.span(1),
                low=low,
                high=high,
                format_compliant=compliant,
            )

    final_matches: list[tuple[int, int, tuple[int, int], str]] = []
    for match in _FINAL_INTEGER_RE.finditer(text):
        final_matches.append(
            (
                match.start(),
                int(match.group(1)),
                match.span(1),
                "explicit_final_integer",
            )
        )
    normalized = text.translate(_DASH_TRANSLATION)
    for match in _FINAL_WORD_RE.finditer(normalized):
        final_matches.append(
            (
                match.start(),
                WORD_TO_INT[match.group(1).lower()],
                match.span(1),
                "explicit_final_word",
            )
        )
    if final_matches:
        _start, value, span, rule = max(final_matches, key=lambda item: item[0])
        return _result_for_value(
            value=value,
            text=text,
            rule=rule,
            span=span,
            candidates=[item[1] for item in final_matches],
            low=low,
            high=high,
        )

    braced_matches = list(_BRACED_RE.finditer(text))
    if braced_matches:
        candidates = _unique([int(match.group(1)) for match in braced_matches])
        if len(candidates) == 1:
            match = braced_matches[-1]
            return _result_for_value(
                value=candidates[0],
                text=text,
                rule="unique_braced",
                span=match.span(1),
                candidates=candidates,
                low=low,
                high=high,
            )
        return CountParseResult(
            value=None,
            status=ParseStatus.AMBIGUOUS,
            rule="conflicting_braced",
            span=None,
            candidates=candidates,
            raw_text=text,
            low=low,
            high=high,
        )

    detected: list[tuple[int, tuple[int, int], str]] = []
    for match in _INTEGER_RE.finditer(text):
        detected.append((int(match.group(0)), match.span(0), "sole_integer"))
    for value, span in _word_matches(text):
        detected.append((value, span, "sole_number_word"))
    detected.sort(key=lambda item: item[1][0])
    candidates = _unique([item[0] for item in detected])
    if len(candidates) == 1:
        value = candidates[0]
        selected = next(item for item in reversed(detected) if item[0] == value)
        return _result_for_value(
            value=value,
            text=text,
            rule=selected[2],
            span=selected[1],
            candidates=candidates,
            low=low,
            high=high,
        )
    if candidates:
        return CountParseResult(
            value=None,
            status=ParseStatus.AMBIGUOUS,
            rule="conflicting_candidates",
            span=None,
            candidates=candidates,
            raw_text=text,
            low=low,
            high=high,
        )
    return CountParseResult(
        value=None,
        status=ParseStatus.MISSING,
        rule="no_candidate",
        span=None,
        candidates=(),
        raw_text=text,
        low=low,
        high=high,
    )


def parse_tagged_count_result(
    response: object,
    *,
    low: int | None = None,
    high: int | None = None,
) -> CountParseResult:
    """Parse one strict ``<final>N</final>`` field without changing count-v2.

    Rationale text, including incidental numbers, is ignored. The tag names
    are deliberately case-sensitive and exactly one well-formed field is
    required. A valid field remains parseable when followed by other text,
    but such trailing non-whitespace makes the response format-noncompliant.
    Extra or malformed final-tag fragments reject the whole response.
    """

    if low is not None and high is not None and low > high:
        raise ValueError(f"low must not exceed high: {low} > {high}")

    def result(
        *,
        value: int | None,
        status: ParseStatus,
        rule: str,
        text: str | None,
        span: tuple[int, int] | None = None,
        candidates: Sequence[int] = (),
        format_compliant: bool = False,
    ) -> CountParseResult:
        return CountParseResult(
            value=value,
            status=status,
            rule=rule,
            span=span,
            candidates=_unique(candidates),
            raw_text=text,
            low=low,
            high=high,
            format_compliant=format_compliant,
            parser_version=TAGGED_PARSER_VERSION,
        )

    if not isinstance(response, str):
        return result(
            value=None,
            status=ParseStatus.INVALID_TYPE,
            rule="invalid_type",
            text=None,
        )
    text = response
    if not text.strip():
        return result(
            value=None,
            status=ParseStatus.MISSING,
            rule="empty",
            text=text,
        )

    matches = list(_TAGGED_FINAL_RE.finditer(text))
    if len(matches) > 1:
        return result(
            value=None,
            status=ParseStatus.AMBIGUOUS,
            rule="multiple_tagged_finals",
            text=text,
            candidates=[int(match.group(1)) for match in matches],
        )
    if not matches:
        if _FINAL_TAG_FRAGMENT_RE.search(text):
            return result(
                value=None,
                status=ParseStatus.MALFORMED,
                rule="malformed_tagged_final",
                text=text,
            )
        return result(
            value=None,
            status=ParseStatus.MISSING,
            rule="missing_tagged_final",
            text=text,
        )

    match = matches[0]
    remainder = text[: match.start()] + text[match.end() :]
    if _FINAL_TAG_FRAGMENT_RE.search(remainder):
        return result(
            value=None,
            status=ParseStatus.MALFORMED,
            rule="extra_or_malformed_final_tag",
            text=text,
            candidates=[int(match.group(1))],
        )

    value = int(match.group(1))
    in_range = (low is None or value >= low) and (high is None or value <= high)
    return result(
        value=value,
        status=ParseStatus.VALID if in_range else ParseStatus.OUT_OF_RANGE,
        rule="tagged_final_integer",
        text=text,
        span=match.span(1),
        candidates=[value],
        format_compliant=not text[match.end() :].strip(),
    )


def parse_count_result_from_row(
    row: Mapping[str, Any],
    *,
    response_key: str = "model_response",
    result_key: str = "count_parse",
    low: int | None = None,
    high: int | None = None,
    reparse: bool = False,
) -> CountParseResult:
    """Load a compatible persisted result or parse the row's raw response."""

    stored = row.get(result_key)
    if not reparse and isinstance(stored, Mapping):
        result = CountParseResult.from_dict(stored)
        if (
            result.parser_version == PARSER_VERSION
            and result.low == low
            and result.high == high
            and result.raw_text == row.get(response_key)
        ):
            return result
    return parse_count_result(row.get(response_key), low=low, high=high)


def parse_count(
    response: object,
    *,
    default: int | None = None,
    low: int | None = None,
    high: int | None = None,
    valid_only: bool = False,
) -> int | None:
    """Compatibility wrapper returning only the extracted count.

    Ambiguous and missing responses return the default. When valid_only is
    true, an out-of-range result also returns the default; it is never clamped.
    """

    result = parse_count_result(response, low=low, high=high)
    if result.value is None or (valid_only and not result.is_valid):
        return default
    return result.value


def clamp_count(value: int | None, low: int, high: int) -> int:
    """Clamp a count for explicitly non-evaluative operational use only."""

    if value is None:
        return low
    return max(low, min(int(value), high))


def parse_count_with_span(
    response: object,
    *,
    default: int | None = None,
    low: int | None = None,
    high: int | None = None,
    valid_only: bool = False,
) -> tuple[int | None, tuple[int, int] | None]:
    """Compatibility wrapper returning the parsed value and character span."""

    result = parse_count_result(response, low=low, high=high)
    if result.value is None or (valid_only and not result.is_valid):
        return default, None
    return result.value, result.span


def _as_token_id_list(value: Any) -> list[int] | None:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, tuple):
        value = list(value)
    if isinstance(value, list) and value and isinstance(value[0], list):
        value = value[0]
    if not isinstance(value, list):
        return None
    return [int(item) for item in value]


def _tokenizer_offsets(
    tokenizer: object,
    text: str,
    generated_ids: Sequence[int],
) -> list[tuple[int, int]] | None:
    if not callable(tokenizer):
        return None
    try:
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        encoded_ids = _as_token_id_list(encoded["input_ids"])
        offsets_value = encoded["offset_mapping"]
        if hasattr(offsets_value, "tolist"):
            offsets_value = offsets_value.tolist()
        if (
            offsets_value
            and isinstance(offsets_value[0], list)
            and offsets_value[0]
            and isinstance(offsets_value[0][0], list)
        ):
            offsets_value = offsets_value[0]
        offsets = [(int(start), int(end)) for start, end in offsets_value]
    except (KeyError, TypeError, ValueError, NotImplementedError, AttributeError):
        return None
    if (
        encoded_ids != [int(item) for item in generated_ids]
        or len(offsets) != len(generated_ids)
    ):
        return None
    return offsets


def answer_token_index_from_generated_ids(
    generated_ids: list[int],
    tokenizer: object,
    *,
    parsed_count: int | None = None,
) -> tuple[int | None, tuple[int, int] | None]:
    """Locate the generated token overlapping the parsed answer span.

    Fast-tokenizer offsets are preferred. The fallback decodes cumulative
    prefixes, which is compositional; independently decoded token pieces and
    substring digit matching are intentionally avoided.
    """

    decode = getattr(tokenizer, "decode")
    decode_kwargs = {
        "skip_special_tokens": True,
        "clean_up_tokenization_spaces": False,
    }
    text = decode(generated_ids, **decode_kwargs)
    result = parse_count_result(text)
    span = result.span
    if parsed_count is not None and result.value != parsed_count:
        matches = [
            match.span(0)
            for match in _INTEGER_RE.finditer(text)
            if int(match.group(0)) == int(parsed_count)
        ]
        span = matches[0] if len(matches) == 1 else None
    if span is None:
        return None, None

    offsets = _tokenizer_offsets(tokenizer, text, generated_ids)
    if offsets is not None:
        for idx, (start, end) in enumerate(offsets):
            if start < span[1] and end > span[0]:
                return idx, span
        return None, span

    boundaries = [0]
    for end in range(1, len(generated_ids) + 1):
        prefix = decode(generated_ids[:end], **decode_kwargs)
        boundaries.append(len(prefix))
    for idx, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        if start < span[1] and end > span[0]:
            return idx, span
    return None, span
