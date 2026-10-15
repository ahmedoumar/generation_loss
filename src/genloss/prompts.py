"""Canonical prompts for the counting-bias study."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

SYSTEM_BARE_COUNT_ONLY = (
    "You are a helpful assistant. Respond with only the final integer count, "
    "with no words or punctuation."
)
CANONICAL_COUNTING_PROTOCOL = "counting_bias_bare_integer"
BARE_INTEGER_RESPONSE_CONTRACT_NAME = "bare_decimal_integer"
BARE_INTEGER_RESPONSE_CONTRACT_REGEX = r"^[0-9]+$"
BASE_COUNT_QUESTION = "How many objects are in this image?"


@dataclass(frozen=True)
class PromptSpec:
    """One registered user-message template in the canonical protocol."""

    name: str
    question: str
    description: str


COUNTING_PROMPTS: tuple[PromptSpec, ...] = (
    PromptSpec(
        name="count_answer",
        question=f"{BASE_COUNT_QUESTION} Answer: ",
        description=(
            "Canonical direct Q/A continuation under the bare-integer response contract."
        ),
    ),
    PromptSpec(
        name="count_with_one_reference",
        question=(
            "One correct same-image color-count Q/A reference followed by an incomplete "
            "target-color Q/A continuation."
        ),
        description=(
            "Canonical one-reference Q/A continuation under the bare-integer response contract."
        ),
    ),
    PromptSpec(
        name="count_with_two_references",
        question=(
            "Two correct same-image color-count Q/A references followed by an incomplete "
            "target-color Q/A continuation."
        ),
        description=(
            "Canonical two-reference Q/A continuation under the bare-integer response contract."
        ),
    ),
)

COUNTING_PROMPT_BY_NAME = {prompt.name: prompt for prompt in COUNTING_PROMPTS}
CANONICAL_COUNTING_PROMPTS = frozenset(COUNTING_PROMPT_BY_NAME)


def counting_prompt_names() -> tuple[str, ...]:
    """Return the complete canonical prompt registry in stable order."""

    return tuple(prompt.name for prompt in COUNTING_PROMPTS)


def resolve_counting_prompt(prompt_name: str) -> PromptSpec:
    """Resolve one canonical prompt identifier; aliases are intentionally unsupported."""

    try:
        return COUNTING_PROMPT_BY_NAME[prompt_name]
    except KeyError as exc:
        valid = ", ".join(counting_prompt_names())
        raise ValueError(
            f"Unknown counting prompt {prompt_name!r}. Valid prompts: {valid}"
        ) from exc


def _row_question(row: dict[str, Any]) -> str:
    question = str(row.get("question") or BASE_COUNT_QUESTION).strip()
    if row.get("count_semantics") == "all_objects" and question != BASE_COUNT_QUESTION:
        raise ValueError(
            "Rows with count_semantics='all_objects' must use the exact all-object question "
            f"{BASE_COUNT_QUESTION!r}; got {question!r}"
        )
    return question


def _reference_statements(
    prompt_name: str,
    row: dict[str, Any],
    *,
    expected_references: int,
) -> list[str]:
    if row.get("count_semantics") != "target_color":
        raise ValueError(f"{prompt_name} requires count_semantics='target_color'")

    target_color = str(row.get("target_color") or "").strip().lower()
    if not target_color:
        raise ValueError(f"{prompt_name} requires a nonempty target_color")

    reference_order = row.get("reference_order")
    expected_word = "one" if expected_references == 1 else "two"
    if not isinstance(reference_order, list) or len(reference_order) != expected_references:
        raise ValueError(
            f"{prompt_name} requires exactly {expected_word} colors in reference_order"
        )

    normalized_colors = [str(color).strip().lower() for color in reference_order]
    if (
        any(not color for color in normalized_colors)
        or len(set(normalized_colors)) != expected_references
        or target_color in normalized_colors
    ):
        raise ValueError(
            f"{prompt_name} reference colors must be distinct and exclude target_color"
        )

    color_counts = row.get("color_counts")
    if not isinstance(color_counts, dict):
        raise ValueError(f"{prompt_name} requires a color_counts mapping")

    statements: list[str] = []
    for color in normalized_colors:
        if color not in color_counts:
            raise ValueError(f"{prompt_name} is missing the count for color {color!r}")
        count = int(color_counts[color])
        statements.append(f"How many {color} squares are in this image? Answer: {count}.")
    return statements


def render_counting_prompt(
    prompt_name: str,
    row: dict[str, Any] | None = None,
) -> str:
    """Render the exact canonical user message for one dataset row."""

    resolve_counting_prompt(prompt_name)
    row = row or {}
    question = _row_question(row)

    if prompt_name == "count_answer":
        return f"{question} Answer: "

    expected_references = 1 if prompt_name == "count_with_one_reference" else 2
    statements = _reference_statements(
        prompt_name,
        row,
        expected_references=expected_references,
    )
    return " ".join([*statements, f"{question} Answer: "])


def counting_system_prompt(prompt_name: str) -> str:
    """Return the one system instruction shared by every canonical prompt."""

    resolve_counting_prompt(prompt_name)
    return SYSTEM_BARE_COUNT_ONLY
