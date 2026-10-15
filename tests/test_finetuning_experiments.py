from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from genloss.lora import (
    LoRAConfig,
    count_trainable_parameters,
    freeze_base_model,
    inject_lora,
    lora_state_dict,
)
from scripts.finetuning import analyze_counting_finetuning as analysis


class TinyDecoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = torch.nn.Linear(4, 4, bias=False)
        self.up_proj = torch.nn.Linear(4, 8, bias=False)
        self.unrelated = torch.nn.Linear(4, 4, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.q_proj(x), self.up_proj(x)


def test_fresh_lora_is_an_exact_identity_and_only_adapters_train() -> None:
    torch.manual_seed(4)
    model = TinyDecoder()
    x = torch.randn(3, 4)
    before = tuple(value.detach().clone() for value in model(x))

    injected = inject_lora(
        model,
        LoRAConfig(
            rank=2,
            alpha=4.0,
            dropout=0.0,
            target_modules=("q_proj", "up_proj"),
        ),
    )
    freeze_base_model(model)
    after = model(x)

    assert injected == ["q_proj", "up_proj"]
    assert all(torch.equal(left, right) for left, right in zip(before, after))
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert trainable == {
        "q_proj.lora_a",
        "q_proj.lora_b",
        "up_proj.lora_a",
        "up_proj.lora_b",
    }
    assert count_trainable_parameters(model) == sum(
        parameter.numel() for name, parameter in model.named_parameters() if name in trainable
    )
    assert set(lora_state_dict(model)) == trainable


def test_stratified_bootstrap_preserves_every_stratum_size() -> None:
    strata = np.asarray([1, 1, 1, 2, 2, 3])
    indices = analysis.stratified_bootstrap_indices(strata, samples=50, seed=42)
    assert indices.shape == (50, len(strata))
    sampled = strata[indices]
    for row in sampled:
        assert np.sum(row == 1) == 3
        assert np.sum(row == 2) == 2
        assert np.sum(row == 3) == 1


def test_prediction_validation_rejects_reordered_or_duplicate_ids(tmp_path: Path) -> None:
    expected = [f"{index:06d}.png" for index in range(analysis.N_TEST)]
    rows = [{"id": sample_id} for sample_id in expected]
    analysis.validate_ids(rows, expected, tmp_path / "predictions.csv")

    reordered = list(rows)
    reordered[0], reordered[1] = reordered[1], reordered[0]
    with pytest.raises(ValueError, match="registered split order"):
        analysis.validate_ids(reordered, expected, tmp_path / "predictions.csv")

    duplicated = list(rows)
    duplicated[-1] = {"id": expected[0]}
    with pytest.raises(ValueError, match="duplicate"):
        analysis.validate_ids(duplicated, expected, tmp_path / "predictions.csv")


def test_summary_uses_paired_stratified_draws() -> None:
    truth = np.repeat(np.arange(1, 21), 2)
    raw = np.tile([0, 1], 20).astype(np.int8)
    arrays = {
        "raw": raw,
        "logistic_probe": np.ones_like(raw),
        "mlp_probe": np.ones_like(raw),
        "lora": 1 - raw,
        "output_layer": raw.copy(),
    }
    summary, paired, examples = analysis.summarize_model(
        analysis.MODELS[0],
        truth,
        arrays,
        bootstrap_samples=1_000,
        seed=42,
    )
    assert len(summary) == len(analysis.METHODS)
    assert len(paired) == len(analysis.METHODS) - 1
    assert len(examples) == len(truth)
    output_effect = next(row for row in paired if row["method"] == "output_layer")
    assert output_effect["accuracy_delta"] == 0.0
    assert output_effect["ci_low"] == 0.0
    assert output_effect["ci_high"] == 0.0
