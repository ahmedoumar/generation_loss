from __future__ import annotations

import importlib.util
from pathlib import Path

import torch
from torch import nn

from genloss.lora import DEFAULT_TARGET_MODULES, LoRALinear


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = (
    REPO_ROOT
    / "scripts"
    / "finetuning"
    / "evaluate_full_lora_family_interventions.py"
)
SPEC = importlib.util.spec_from_file_location("lora_family_interventions", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
INTERVENTIONS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INTERVENTIONS)


class TinyFullAdapter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.language_model = nn.Module()
        self.language_model.layer = nn.Module()
        for target in DEFAULT_TARGET_MODULES:
            setattr(
                self.language_model.layer,
                target,
                LoRALinear(
                    nn.Linear(4, 4, bias=False),
                    rank=2,
                    alpha=4.0,
                    dropout=0.0,
                ),
            )


def test_component_target_families_are_disjoint_and_exhaustive() -> None:
    attention = set(INTERVENTIONS.FAMILY_TARGETS["attention"])
    mlp = set(INTERVENTIONS.FAMILY_TARGETS["mlp"])
    assert attention.isdisjoint(mlp)
    assert attention | mlp == set(DEFAULT_TARGET_MODULES)


def test_family_intervention_zeroes_only_requested_residuals() -> None:
    model = TinyFullAdapter()
    modules = INTERVENTIONS.collect_lora_modules(model)
    original = {name: module.scaling for name, module in modules.items()}

    INTERVENTIONS.set_disabled_family(modules, original, "attention")
    for name, module in modules.items():
        expected = (
            0.0
            if INTERVENTIONS.projection_name(name)
            in INTERVENTIONS.FAMILY_TARGETS["attention"]
            else original[name]
        )
        assert module.scaling == expected

    INTERVENTIONS.set_disabled_family(modules, original, "mlp")
    for name, module in modules.items():
        expected = (
            0.0
            if INTERVENTIONS.projection_name(name)
            in INTERVENTIONS.FAMILY_TARGETS["mlp"]
            else original[name]
        )
        assert module.scaling == expected

    INTERVENTIONS.set_disabled_family(modules, original, None)
    assert all(module.scaling == original[name] for name, module in modules.items())


def test_full_adapter_scope_audit_rejects_vision_lora() -> None:
    model = TinyFullAdapter()
    modules = INTERVENTIONS.collect_lora_modules(model)
    audit = INTERVENTIONS.validate_full_decoder_adapter(
        modules,
        set(DEFAULT_TARGET_MODULES),
    )
    assert audit["vision_lora_module_count"] == 0
    assert audit["lm_head_lora_module_count"] == 0

    model.visual = nn.Module()
    model.visual.q_proj = LoRALinear(
        nn.Linear(4, 4, bias=False),
        rank=2,
        alpha=4.0,
        dropout=0.0,
    )
    with torch.no_grad():
        bad_modules = INTERVENTIONS.collect_lora_modules(model)
    try:
        INTERVENTIONS.validate_full_decoder_adapter(
            bad_modules,
            set(DEFAULT_TARGET_MODULES),
        )
    except RuntimeError as error:
        assert "non-decoder" in str(error)
    else:
        raise AssertionError("Vision LoRA should fail the decoder-only scope audit.")
