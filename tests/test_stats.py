from __future__ import annotations

import math

import pytest

from genloss.stats import (
    bh_fdr,
    mcnemar_exact,
    paired_bootstrap_delta,
    paired_bootstrap_mean_delta,
    wilson_ci,
)


def test_mcnemar_exact_matches_scipy_binomtest() -> None:
    # n01 = 2, n10 = 5 discordant pairs.
    a = [1, 1, 1, 1, 1, 0, 0, 1, 0, 1]
    b = [0, 0, 0, 0, 0, 1, 1, 1, 0, 1]
    try:
        from scipy.stats import binomtest
    except ImportError:
        expected = 0.453125
    else:
        expected = binomtest(2, n=7, p=0.5, alternative="two-sided").pvalue
    assert math.isclose(mcnemar_exact(a, b), expected)


def test_mcnemar_no_discordance_is_one() -> None:
    assert mcnemar_exact([1, 0, 1], [1, 0, 1]) == 1.0


def test_paired_bootstrap_delta_center() -> None:
    delta, lo, hi = paired_bootstrap_delta([1, 1, 0, 0], [1, 0, 0, 0], n_boot=500, seed=1)
    assert delta == 0.25
    assert lo <= delta <= hi


def test_paired_bootstrap_mean_delta_preserves_continuous_values() -> None:
    delta, lo, hi = paired_bootstrap_mean_delta(
        [0.2, 0.4, -0.1], [0.1, 0.1, -0.2], n_boot=500, seed=1
    )
    assert delta == pytest.approx(1.0 / 6.0)
    assert lo <= delta <= hi


def test_wilson_ci_bounds() -> None:
    lo, hi = wilson_ci(8, 10)
    assert 0.0 <= lo < 0.8 < hi <= 1.0


def test_bh_fdr_step_up() -> None:
    assert bh_fdr([0.001, 0.02, 0.03, 0.2], alpha=0.05) == [True, True, True, False]
