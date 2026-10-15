from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest
import torch

from genloss.finetuning import load_counting_examples
from genloss.lora import LoRALinear
from genloss.lora_extension import (
    DOMAIN_ORDER,
    SCHEDULE_NAMES,
    build_presentation_schedule,
    contiguous_layer_thirds,
    schedule_sha256,
    select_count_balanced_examples,
    selection_sha256,
)
from genloss.splits import load_split_file
from scripts.finetuning.evaluate_lora_scaling_layers import (
    Variant,
    set_variant,
    validate_variant_scalings,
)


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads(
    (ROOT / "configs/finetuning/canonical_lora_extension_v1.json").read_text(
        encoding="utf-8"
    )
)


def locked_selection():
    examples = {
        row["name"]: load_counting_examples(
            ROOT / row["data_dir"], prompt_name="count_answer", label_key="count"
        )
        for row in PROTOCOL["domains"]
    }
    split = load_split_file(ROOT / PROTOCOL["split"]["path"])
    return select_count_balanced_examples(
        examples,
        split["train"],
        per_count=PROTOCOL["schedule_training"]["selection"][
            "examples_per_count_per_domain"
        ],
        seed=PROTOCOL["training_seed"],
    )


def test_locked_selection_and_schedule_hashes_are_reproducible():
    selected = locked_selection()
    spec = PROTOCOL["schedule_training"]
    assert selection_sha256(selected) == spec["selection"]["selected_ids_sha256"]
    for domain in DOMAIN_ORDER:
        assert len(selected[domain]) == 360
        assert Counter(example.target_count for example in selected[domain]) == {
            count: 18 for count in range(1, 21)
        }

    schedules = {}
    for name in SCHEDULE_NAMES:
        schedule = build_presentation_schedule(
            selected,
            schedule_name=name,
            repeats=spec["presentations"]["repeats_per_selected_example"],
            seed=PROTOCOL["training_seed"],
        )
        schedules[name] = schedule
        assert len(schedule) == 8640
        assert Counter(tag.domain for tag in schedule) == {
            "d0": 2880,
            "d1": 2880,
            "d2": 2880,
        }
        assert schedule_sha256(schedule) == spec["presentations"]["schedule_sha256"][name]

    easy = schedules["curriculum_easy_to_hard"]
    hard = schedules["curriculum_hard_to_easy"]
    assert {tag.domain for tag in easy[:2880]} == {"d0"}
    assert {tag.domain for tag in easy[-2880:]} == {"d2"}
    assert {tag.domain for tag in hard[:2880]} == {"d2"}
    assert {tag.domain for tag in hard[-2880:]} == {"d0"}


def test_layer_thirds_cover_decoder_once():
    assert contiguous_layer_thirds(range(28)) == {
        "early": tuple(range(10)),
        "middle": tuple(range(10, 19)),
        "late": tuple(range(19, 28)),
    }
    assert contiguous_layer_thirds(range(36)) == {
        "early": tuple(range(12)),
        "middle": tuple(range(12, 24)),
        "late": tuple(range(24, 36)),
    }
    with pytest.raises(ValueError, match="consecutive"):
        contiguous_layer_thirds([0, 2, 3])


def test_intervention_scaling_is_relative_and_family_scoped():
    modules = {}
    for layer in range(3):
        modules[f"model.language_model.layers.{layer}.self_attn.q_proj"] = LoRALinear(
            torch.nn.Linear(2, 2), rank=1, alpha=2.0, dropout=0.0
        )
        modules[f"model.language_model.layers.{layer}.mlp.up_proj"] = LoRALinear(
            torch.nn.Linear(2, 2), rank=1, alpha=2.0, dropout=0.0
        )
    original = {name: module.scaling for name, module in modules.items()}
    thirds = {"early": (0,), "middle": (1,), "late": (2,)}

    scale = Variant("attention_scale_0p5", "scale", "attention", 0.5, None)
    set_variant(modules, original, scale, thirds)
    assert {
        module.scaling / original[name]
        for name, module in modules.items()
        if name.endswith("q_proj")
    } == {0.5}
    assert {
        module.scaling / original[name]
        for name, module in modules.items()
        if name.endswith("up_proj")
    } == {1.0}

    knockout = Variant(
        "attention_early_knockout", "block_knockout", "attention", None, "early"
    )
    set_variant(modules, original, knockout, thirds)
    assert modules["model.language_model.layers.0.self_attn.q_proj"].scaling == 0.0
    assert modules["model.language_model.layers.1.self_attn.q_proj"].scaling == 2.0

    restore = Variant(
        "attention_middle_restore", "block_restore", "attention", None, "middle"
    )
    set_variant(modules, original, restore, thirds)
    audit = validate_variant_scalings(modules, original, restore, thirds)
    assert audit["active_lora_module_count"] == 4
    assert audit["target_family_active_module_count"] == 1
    assert audit["mean_target_family_multiplier"] == pytest.approx(1 / 3)
