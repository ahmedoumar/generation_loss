"""Paired linear CKA and rank-controlled SVCCA, calculated in float64.

Rows are matched examples, columns are features. CKA uses centered Gram
matrices. SVCCA is CCA after separately truncating the two centered PCA
representations: singular values of U_x.T @ U_y are canonical correlations.
No labels, feature-wise standardization, ridge penalty, or learned probe is used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh, svdvals


def centered_gram(features: np.ndarray) -> np.ndarray:
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or len(x) < 4 or not np.isfinite(x).all():
        raise ValueError("Expected finite [examples >= 4, features] activations")
    x = x - x.mean(axis=0, keepdims=True)
    return x @ x.T


def linear_cka(left: np.ndarray, right: np.ndarray) -> float:
    if left.shape != right.shape:
        raise ValueError("Paired Gram matrices must have the same shape")
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    if denominator == 0:
        return float("nan")
    value = float(np.sum(left * right) / denominator)
    if not -1e-10 <= value <= 1 + 1e-10:
        raise ValueError(f"Invalid CKA {value}")
    return float(np.clip(value, 0, 1))


def u_center(gram: np.ndarray) -> np.ndarray:
    """Unbiased-HSIC Gram centering; the normalized ratio may still be biased."""
    n = len(gram)
    if n < 4:
        raise ValueError("Unbiased HSIC requires at least four examples")
    k = np.array(gram, dtype=np.float64, copy=True)
    np.fill_diagonal(k, 0)
    row = k.sum(axis=1)
    k -= (row[:, None] + row[None, :]) / (n - 2)
    k += row.sum() / ((n - 1) * (n - 2))
    np.fill_diagonal(k, 0)
    return k


def hsic_corrected_cka(left: np.ndarray, right: np.ndarray) -> float:
    k, l = u_center(left), u_center(right)
    denominator = np.linalg.norm(k) * np.linalg.norm(l)
    return float(np.sum(k * l) / denominator) if denominator else float("nan")


@dataclass
class PCASpectrum:
    values: np.ndarray
    vectors: np.ndarray
    required_rank: int
    numerical_rank: int
    total_variance: float


def pca_spectrum(gram: np.ndarray, variance_threshold: float = 0.99) -> PCASpectrum:
    if not 0 < variance_threshold <= 1:
        raise ValueError("variance_threshold must be in (0, 1]")
    values, vectors = eigh(gram, check_finite=True, driver="evr")
    values, vectors = values[::-1], vectors[:, ::-1]
    largest = max(float(values[0]), 0.0)
    tolerance = largest * len(gram) * np.finfo(np.float64).eps
    if values[-1] < -max(tolerance * 10, 1e-12):
        raise ValueError("Gram matrix is not positive semidefinite")
    keep = values > tolerance
    values, vectors = values[keep], vectors[:, keep]
    total = float(values.sum())
    required = (
        min(int(np.searchsorted(np.cumsum(values) / total, variance_threshold)) + 1,
            len(values))
        if total > 0 else 0
    )
    return PCASpectrum(values, vectors, required, len(values), total)


def retained_basis(spectrum: PCASpectrum, cap: int) -> tuple[np.ndarray, float]:
    if cap < 1:
        raise ValueError("PCA cap must be positive")
    rank = min(spectrum.required_rank, cap, spectrum.numerical_rank)
    variance = float(spectrum.values[:rank].sum() / spectrum.total_variance) if rank else 0.0
    return spectrum.vectors[:, :rank], variance


def canonical_correlations(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    if left.shape[0] != right.shape[0]:
        raise ValueError("CCA example counts differ")
    if min(left.shape[1], right.shape[1]) == 0:
        return np.empty(0, dtype=np.float64)
    rho = svdvals(left.T @ right, check_finite=True)
    if np.any(rho > 1 + 1e-8):
        raise ValueError("CCA bases are not orthonormal")
    return np.clip(rho, 0, 1)


def svcca(left: PCASpectrum, right: PCASpectrum, cap: int = 64) -> dict:
    ux, vx = retained_basis(left, cap)
    uy, vy = retained_basis(right, cap)
    rho = canonical_correlations(ux, uy)
    return {
        "svcca_mean": float(rho.mean()) if len(rho) else float("nan"),
        "svcca_median": float(np.median(rho)) if len(rho) else float("nan"),
        "raw_pca_rank": ux.shape[1],
        "adapted_pca_rank": uy.shape[1],
        "raw_retained_variance": vx,
        "adapted_retained_variance": vy,
        "raw_required_rank": left.required_rank,
        "adapted_required_rank": right.required_rank,
        "raw_numerical_rank": left.numerical_rank,
        "adapted_numerical_rank": right.numerical_rank,
        "variance_target_met": left.required_rank <= cap and right.required_rank <= cap,
        "forced_unit_correlations": max(0, ux.shape[1] + uy.shape[1] - (ux.shape[0] - 1)),
        "canonical_correlations": rho.tolist(),
    }


def permutation_reference(
    left_gram: np.ndarray,
    right_gram: np.ndarray,
    left_pca: PCASpectrum,
    right_pca: PCASpectrum,
    permutations: list[np.ndarray],
    cap: int = 64,
) -> dict[str, float]:
    """Example-pairing null; deliberately not interpreted as a zero baseline."""
    ux, _ = retained_basis(left_pca, cap)
    uy, _ = retained_basis(right_pca, cap)
    if not ux.shape[1] or not uy.shape[1]:
        return {f"{name}_shuffle_{stat}": float("nan")
                for name in ("cka", "svcca") for stat in ("mean", "q025", "q975")}
    ck, sv = [], []
    for perm in permutations:
        ck.append(linear_cka(left_gram, right_gram[np.ix_(perm, perm)]))
        sv.append(float(canonical_correlations(ux, uy[perm]).mean()))
    result = {}
    for name, values in (("cka", ck), ("svcca", sv)):
        result[f"{name}_shuffle_mean"] = float(np.mean(values))
        result[f"{name}_shuffle_q025"] = float(np.quantile(values, 0.025))
        result[f"{name}_shuffle_q975"] = float(np.quantile(values, 0.975))
    return result
