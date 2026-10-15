from __future__ import annotations

import random
import sys
from collections import Counter
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for candidate in (REPO_ROOT, REPO_ROOT / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from genloss.prompts import render_counting_prompt
from scripts.generate_three_color_reference_data import (
    sample_color_layout,
    sample_reference_pairs,
    target_mask_from_color_layout,
    valid_reference_pair,
)


def test_reference_pairs_cover_requested_range_without_easy_shortcuts():
    pairs = sample_reference_pairs(
        target_count=7,
        num_pairs=30,
        count_min=1,
        count_max=20,
        rng=random.Random(42),
    )
    assert len(pairs) == len(set(pairs)) == 30
    assert all(
        valid_reference_pair(7, first, second, count_min=1, count_max=20)
        for first, second in pairs
    )
    assert not valid_reference_pair(7, 3, 4, count_min=1, count_max=20)
    assert not valid_reference_pair(7, 7, 9, count_min=1, count_max=20)
    assert not valid_reference_pair(7, 10, 3, count_min=1, count_max=20)
    assert not valid_reference_pair(7, 5, 5, count_min=1, count_max=20)


def test_reference_count_marginals_are_balanced_across_the_full_design():
    usage: Counter[int] = Counter()
    rng = random.Random(42)
    for _target_color in range(3):
        for target_count in range(1, 21):
            sample_reference_pairs(
                target_count=target_count,
                num_pairs=30,
                count_min=1,
                count_max=20,
                rng=rng,
                usage=usage,
            )

    assert set(usage) == set(range(1, 21))
    assert sum(usage.values()) == 3 * 20 * 30 * 2
    assert max(usage.values()) - min(usage.values()) <= 4


def test_three_color_layout_and_target_mask_preserve_color_counts():
    color_to_char = {"red": "A", "blue": "B", "black": "C"}
    layout = sample_color_layout(
        {"red": 3, "blue": 8, "black": 7},
        color_to_char=color_to_char,
        grid_rows=10,
        grid_cols=10,
        rng=random.Random(7),
        seen_layouts=set(),
    )
    assert len(layout) == 100
    assert layout.count("A") == 3
    assert layout.count("B") == 8
    assert layout.count("C") == 7
    assert layout.count(".") == 82

    target_mask = target_mask_from_color_layout(
        layout,
        target_color="black",
        color_to_char=color_to_char,
    )
    assert target_mask.count("T") == 7
    assert target_mask.count("D") == 11
    assert target_mask.count(".") == 82


def test_zero_and_two_reference_prompts_are_paired_on_the_same_question():
    row = {
        "count_semantics": "target_color",
        "target_color": "black",
        "question": "How many black squares are in this image?",
        "color_counts": {"red": 3, "blue": 8, "black": 7},
        "reference_order": ["red", "blue"],
    }
    zero = render_counting_prompt("count_answer", row)
    two_reference = render_counting_prompt("count_with_two_references", row)

    assert zero == "How many black squares are in this image? Answer: "
    assert two_reference == (
        "How many red squares are in this image? Answer: 3. "
        "How many blue squares are in this image? Answer: 8. "
        + zero
    )
    assert two_reference.endswith(zero)


def test_two_reference_prompt_handles_singular_and_rejects_incomplete_rows():
    row = {
        "count_semantics": "target_color",
        "target_color": "black",
        "question": "How many black squares are in this image?",
        "color_counts": {"red": 1, "blue": 8, "black": 7},
        "reference_order": ["red", "blue"],
    }
    prompt = render_counting_prompt("count_with_two_references", row)
    assert prompt.startswith("How many red squares are in this image? Answer: 1.")

    with pytest.raises(ValueError, match="exactly two colors"):
        render_counting_prompt(
            "count_with_two_references",
            {
                "count_semantics": "target_color",
                "target_color": "black",
                "question": row["question"],
                "color_counts": row["color_counts"],
                "reference_order": ["red"],
            },
        )
