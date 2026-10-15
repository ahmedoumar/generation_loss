from __future__ import annotations

import importlib.util
from pathlib import Path

import torch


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


def test_capped_pca_svcca_is_one_for_identical_subspaces() -> None:
    generator = torch.Generator().manual_seed(11)
    x = torch.randn(30, 8, generator=generator)
    gram = ANALYSIS.centered_gram(x)
    subspace, retained, variance, reached = ANALYSIS.pca_subspace(
        gram,
        variance_threshold=0.90,
        cap=8,
    )
    mean, median, count = ANALYSIS.svcca(subspace, subspace)
    assert retained <= 8
    assert 0 < variance <= 1
    assert isinstance(reached, bool)
    assert count == retained
    assert abs(mean - 1.0) < 1e-5
    assert abs(median - 1.0) < 1e-5


def test_degenerate_centered_representation_has_undefined_svcca() -> None:
    gram = ANALYSIS.centered_gram(torch.ones(12, 4))
    subspace, retained, variance, reached = ANALYSIS.pca_subspace(
        gram, variance_threshold=0.99, cap=4
    )
    mean, median, count = ANALYSIS.svcca(subspace, subspace)
    assert retained == 0 and variance == 0.0 and not reached
    assert count == 0 and torch.isnan(torch.tensor(mean))
    assert torch.isnan(torch.tensor(median))


def test_source_ridge_probe_does_not_need_target_refitting() -> None:
    counts = torch.arange(1, 9, dtype=torch.float32)
    train = torch.stack((counts, counts.square(), torch.ones_like(counts)), dim=1)
    results = ANALYSIS.ridge_probe(
        train,
        counts,
        [(2, train.clone(), counts.clone())],
        ridge_fraction=1e-6,
    )
    assert len(results) == 1
    assert results[0]["test_distractor_groups"] == 2
    assert results[0]["accuracy"] == 1.0
