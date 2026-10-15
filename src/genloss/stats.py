"""Statistical helpers for paired probe/model comparisons."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def _as_bool_array(values: Sequence[bool | int]) -> np.ndarray:
    arr = np.asarray(values, dtype=bool)
    if arr.ndim != 1:
        raise ValueError("Expected a one-dimensional sequence.")
    return arr


def paired_bootstrap_delta(
    correct_a: Sequence[bool | int],
    correct_b: Sequence[bool | int],
    n_boot: int = 10000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Return mean(correct_a - correct_b) and a paired bootstrap 95% CI."""

    a = _as_bool_array(correct_a).astype(np.float64)
    b = _as_bool_array(correct_b).astype(np.float64)
    if len(a) != len(b):
        raise ValueError("correct_a and correct_b must have equal length.")
    if len(a) == 0:
        raise ValueError("Cannot bootstrap an empty sample.")
    if n_boot <= 0:
        raise ValueError("n_boot must be positive.")

    diffs = a - b
    delta = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    samples = diffs[indices].mean(axis=1)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return delta, float(lo), float(hi)


def paired_bootstrap_mean_delta(
    values_a: Sequence[float],
    values_b: Sequence[float],
    n_boot: int = 10000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Return mean(values_a - values_b) and its paired bootstrap 95% CI."""

    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("Expected one-dimensional sequences.")
    if len(a) != len(b):
        raise ValueError("values_a and values_b must have equal length.")
    if len(a) == 0:
        raise ValueError("Cannot bootstrap an empty sample.")
    if n_boot <= 0:
        raise ValueError("n_boot must be positive.")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("Bootstrap inputs must be finite.")

    diffs = a - b
    delta = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    samples = diffs[indices].mean(axis=1)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return delta, float(lo), float(hi)


def _binomtest_two_sided(k: int, n: int, p: float) -> float:
    try:
        from scipy.stats import binomtest

        return float(binomtest(k, n=n, p=p, alternative="two-sided").pvalue)
    except ImportError:
        observed = math.comb(n, k) * (p**k) * ((1.0 - p) ** (n - k))
        prob = 0.0
        for i in range(n + 1):
            pi = math.comb(n, i) * (p**i) * ((1.0 - p) ** (n - i))
            if pi <= observed + 1e-15:
                prob += pi
        return min(1.0, float(prob))


def mcnemar_exact(correct_a: Sequence[bool | int], correct_b: Sequence[bool | int]) -> float:
    """Two-sided exact McNemar p-value for paired correctness arrays."""

    a = _as_bool_array(correct_a)
    b = _as_bool_array(correct_b)
    if len(a) != len(b):
        raise ValueError("correct_a and correct_b must have equal length.")
    n01 = int(np.sum((~a) & b))
    n10 = int(np.sum(a & (~b)))
    discordant = n01 + n10
    if discordant == 0:
        return 1.0
    return _binomtest_two_sided(min(n01, n10), discordant, 0.5)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score confidence interval for a binomial proportion."""

    if n <= 0:
        raise ValueError("n must be positive.")
    if k < 0 or k > n:
        raise ValueError("k must be in [0, n].")
    phat = k / n
    denom = 1.0 + (z * z) / n
    center = (phat + (z * z) / (2.0 * n)) / denom
    half = z * math.sqrt((phat * (1.0 - phat) / n) + (z * z) / (4.0 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def bh_fdr(pvals: Sequence[float], alpha: float = 0.05) -> list[bool]:
    """Benjamini-Hochberg FDR rejection mask in original order."""

    if alpha <= 0 or alpha > 1:
        raise ValueError("alpha must be in (0, 1].")
    p = np.asarray(pvals, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError("Expected one-dimensional p-values.")
    if len(p) == 0:
        return []
    if np.any((p < 0) | (p > 1) | ~np.isfinite(p)):
        raise ValueError("p-values must be finite values in [0, 1].")

    order = np.argsort(p)
    ranked = p[order]
    thresholds = alpha * (np.arange(1, len(p) + 1) / len(p))
    passing = ranked <= thresholds
    rejected = np.zeros(len(p), dtype=bool)
    if np.any(passing):
        max_rank = int(np.max(np.nonzero(passing)[0]))
        rejected[order[: max_rank + 1]] = True
    return rejected.tolist()


def bh_adjusted_pvalues(pvals: Sequence[float]) -> list[float]:
    """Return Benjamini-Hochberg adjusted p-values in original order."""

    p = np.asarray(pvals, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError("Expected one-dimensional p-values.")
    if len(p) == 0:
        return []
    if np.any((p < 0) | (p > 1) | ~np.isfinite(p)):
        raise ValueError("p-values must be finite values in [0, 1].")

    order = np.argsort(p)
    ranked = p[order]
    adjusted_ranked = np.empty_like(ranked)
    running = 1.0
    m = len(p)
    for idx in range(m - 1, -1, -1):
        running = min(running, ranked[idx] * m / (idx + 1))
        adjusted_ranked[idx] = running
    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = adjusted_ranked
    return [float(min(1.0, value)) for value in adjusted]
