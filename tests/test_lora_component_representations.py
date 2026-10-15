from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = (
    REPO_ROOT
    / "scripts"
    / "finetuning"
    / "analyze_lora_component_representations.py"
)
SPEC = importlib.util.spec_from_file_location("component_representations", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
ANALYSIS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ANALYSIS)


def test_active_metrics_exclude_svcca_and_use_logistic_probe() -> None:
    assert tuple(ANALYSIS.METRIC_LABELS) == (
        "linear_cka",
        "normalized_drift",
        "logistic_probe_accuracy",
    )
    assert "ridge" not in ANALYSIS.SCHEMA
    assert "logistic" in ANALYSIS.SCHEMA


def test_linear_cka_is_one_for_orthogonally_rotated_representation() -> None:
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(24, 5, generator=generator)
    q, _ = torch.linalg.qr(torch.randn(5, 5, generator=generator))
    value = ANALYSIS.cka(
        ANALYSIS.centered_gram(x),
        ANALYSIS.centered_gram(x @ q),
    )
    assert abs(value - 1.0) < 1e-5


def test_normalized_drift_uses_aligned_coordinates() -> None:
    x = torch.arange(1, 13, dtype=torch.float32).reshape(4, 3)
    assert ANALYSIS.drift(x, x) == 0.0
    assert abs(ANALYSIS.drift(x, 2 * x) - 1.0) < 1e-6


def test_class_indices_reject_target_domain_only_label() -> None:
    classes = torch.arange(1, 21)
    with pytest.raises(ValueError, match="outside"):
        ANALYSIS.class_indices(torch.tensor([1, 21]), classes)


def test_multinomial_logistic_probe_separates_twenty_classes_without_refit() -> None:
    labels = torch.arange(1, 21).repeat_interleave(4)
    one_hot = F.one_hot(labels - 1, num_classes=20).float()
    states = torch.stack((one_hot, 2.0 * one_hot), dim=1)
    fit = ANALYSIS.fit_multinomial_logistic_layers(
        states,
        labels,
        device=torch.device("cpu"),
        l2_strength=1e-4,
        max_iter=80,
        max_eval=100,
        history_size=10,
        tolerance_grad=1e-7,
        tolerance_change=1e-10,
    )
    original_weight = fit["weight"].clone()
    result = ANALYSIS.evaluate_multinomial_logistic_layers(
        fit,
        states.clone(),
        labels.clone(),
        device=torch.device("cpu"),
    )
    assert torch.all(result["accuracy"] == 1.0)
    assert torch.all(result["nll"] < 0.1)
    assert torch.equal(fit["weight"], original_weight)
