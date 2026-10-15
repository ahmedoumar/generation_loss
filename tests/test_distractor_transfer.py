from __future__ import annotations

import numpy as np
import pytest

from scripts.finetuning import analyze_distractor_transfer as analysis


def test_holm_adjustment_is_monotone_in_rank_and_restores_order() -> None:
    raw = [0.04, 0.001, 0.02, 0.2]
    adjusted = analysis.holm_adjusted_pvalues(raw)
    assert adjusted == pytest.approx([0.08, 0.004, 0.06, 0.2])


def test_stratified_bootstrap_preserves_target_count_sizes() -> None:
    labels = np.asarray([1, 1, 2, 2, 2, 3])
    indices = analysis.stratified_bootstrap_indices(labels, samples=100, seed=17)
    sampled = labels[indices]
    assert indices.shape == (100, 6)
    assert np.all(np.sum(sampled == 1, axis=1) == 2)
    assert np.all(np.sum(sampled == 2, axis=1) == 3)
    assert np.all(np.sum(sampled == 3, axis=1) == 1)
