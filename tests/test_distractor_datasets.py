from __future__ import annotations

from scripts.derive_distractor_count_datasets import ablate_color_layout, target_mask
from genloss.prompts import render_counting_prompt


def source_row() -> dict:
    return {
        "count_semantics": "target_color",
        "question": "How many red squares are in this image?",
        "target_color": "red",
        "color_counts": {"red": 3, "blue": 4, "black": 7},
        "reference_order": ["blue"],
    }


def test_one_reference_prompt_is_exact():
    row = source_row()
    assert render_counting_prompt("count_with_one_reference", row) == (
        "How many blue squares are in this image? Answer: 4. "
        "How many red squares are in this image? Answer: "
    )


def test_one_reference_rejects_zero_or_two_references():
    for references in ([], ["blue", "black"]):
        row = source_row()
        row["reference_order"] = references
        try:
            render_counting_prompt("count_with_one_reference", row)
        except ValueError as exc:
            assert "exactly one" in str(exc)
        else:
            raise AssertionError("count_with_one_reference accepted the wrong number of references")


def test_layout_ablation_preserves_target_and_retained_cells():
    mapping = {"red": "A", "blue": "B", "black": "C"}
    source = "A.BC.CAB."
    zero = ablate_color_layout(source, visible_colors=["red"], color_label_map=mapping)
    one = ablate_color_layout(source, visible_colors=["red", "blue"], color_label_map=mapping)
    assert zero == "A.....A.."
    assert one == "A.B...AB."
    assert target_mask(zero, target_color="red", color_label_map=mapping) == "T.....T.."
    assert target_mask(one, target_color="red", color_label_map=mapping) == "T.D...TD."
