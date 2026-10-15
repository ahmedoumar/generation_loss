"""Probe-subspace geometry and KAPPA-style realignment utilities.

Implements the geometric analyses of Park, Pyun & Jo (2025), "Bridging the
Knowledge-Prediction Gap in LLMs on Multiple-Choice Questions"
(arXiv:2509.23782), adapted to this repo's paired counting probes: principal
angles and linear CKA between knowledge-probe (P_gt) and prediction-probe
(P_out) subspaces, agreement/KL alignment metrics, the closed-form
minimal-norm KAPPA hidden-state edit, and the validation-based
layer-selection recipe.

Probes are trained on standardized features; all geometry here is computed in
raw hidden space after de-standardization so subspaces are comparable across
probes, layers, and datasets that used different normalizers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import torch


def destandardize_probe(
    weight: np.ndarray,
    bias: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Map probe parameters from standardized to raw hidden space.

    The probe computes ``logits = W (h - mu) / sigma + b``; the returned pair
    ``(w_raw, b_raw)`` satisfies ``logits = w_raw h + b_raw`` exactly.
    """

    weight = np.asarray(weight, dtype=np.float64)
    bias = np.asarray(bias, dtype=np.float64).reshape(-1)
    mean = np.asarray(mean, dtype=np.float64).reshape(-1)
    std = np.asarray(std, dtype=np.float64).reshape(-1)
    if weight.ndim != 2:
        raise ValueError("weight must be [num_classes, hidden_dim]")
    if weight.shape[0] != bias.shape[0]:
        raise ValueError("bias length must match the number of classes")
    if weight.shape[1] != mean.shape[0] or weight.shape[1] != std.shape[0]:
        raise ValueError("mean/std length must match hidden_dim")
    if np.any(std <= 0):
        raise ValueError("std entries must be positive")
    w_raw = weight / std[None, :]
    b_raw = bias - w_raw @ mean
    return w_raw, b_raw


def center_class_rows(weight: np.ndarray) -> np.ndarray:
    """Remove the softmax gauge by centering class-weight rows."""

    weight = np.asarray(weight, dtype=np.float64)
    if weight.ndim != 2:
        raise ValueError("weight must be [num_classes, hidden_dim]")
    return weight - weight.mean(axis=0, keepdims=True)


def orthonormal_rowspace(mat: np.ndarray, *, rtol: float = 1e-8) -> np.ndarray:
    """Return an orthonormal basis ``[rank, dim]`` for the row space of mat."""

    mat = np.asarray(mat, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError("mat must be two-dimensional")
    _, svals, vt = np.linalg.svd(mat, full_matrices=False)
    if svals.size == 0 or svals[0] == 0.0:
        return np.zeros((0, mat.shape[1]))
    rank = int(np.sum(svals > rtol * svals[0]))
    return vt[:rank]


def probe_subspace(
    weight: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    *,
    center: bool = True,
    rtol: float = 1e-8,
) -> np.ndarray:
    """Orthonormal raw-space basis of a probe's class-discriminative subspace."""

    w_raw, _ = destandardize_probe(weight, np.zeros(weight.shape[0]), mean, std)
    if center:
        w_raw = center_class_rows(w_raw)
    return orthonormal_rowspace(w_raw, rtol=rtol)


def principal_angles_deg(basis_a: np.ndarray, basis_b: np.ndarray) -> np.ndarray:
    """Principal angles (degrees, ascending) between two orthonormal bases."""

    basis_a = np.asarray(basis_a, dtype=np.float64)
    basis_b = np.asarray(basis_b, dtype=np.float64)
    if basis_a.ndim != 2 or basis_b.ndim != 2:
        raise ValueError("bases must be two-dimensional [rank, dim]")
    if basis_a.shape[1] != basis_b.shape[1]:
        raise ValueError("bases must live in the same ambient dimension")
    if basis_a.shape[0] == 0 or basis_b.shape[0] == 0:
        return np.zeros(0)
    cosines = np.linalg.svd(basis_a @ basis_b.T, compute_uv=False)
    cosines = np.clip(cosines, -1.0, 1.0)
    return np.sort(np.degrees(np.arccos(cosines)))


def mean_principal_angle_deg(basis_a: np.ndarray, basis_b: np.ndarray) -> float:
    """Mean principal angle in degrees; NaN when either subspace is empty."""

    angles = principal_angles_deg(basis_a, basis_b)
    if angles.size == 0:
        return float("nan")
    return float(np.mean(angles))


def random_mean_angle_baseline(
    dim: int,
    rank_a: int,
    rank_b: int,
    *,
    n_draws: int = 200,
    seed: int = 0,
) -> np.ndarray:
    """Mean principal angles between random subspaces of matched dimensions."""

    if rank_a <= 0 or rank_b <= 0 or dim <= 0:
        raise ValueError("dim, rank_a, and rank_b must be positive")
    if rank_a > dim or rank_b > dim:
        raise ValueError("ranks cannot exceed the ambient dimension")
    rng = np.random.default_rng(seed)
    out = np.empty(n_draws, dtype=np.float64)
    for i in range(n_draws):
        qa = orthonormal_rowspace(rng.standard_normal((rank_a, dim)))
        qb = orthonormal_rowspace(rng.standard_normal((rank_b, dim)))
        out[i] = mean_principal_angle_deg(qa, qb)
    return out


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear CKA between two feature matrices ``[n, d1]`` and ``[n, d2]``."""

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("inputs must be two-dimensional [n, features]")
    if x.shape[0] != y.shape[0]:
        raise ValueError("inputs must share the sample dimension")
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    cross = np.linalg.norm(x.T @ y, "fro") ** 2
    norm_x = np.linalg.norm(x.T @ x, "fro")
    norm_y = np.linalg.norm(y.T @ y, "fro")
    if norm_x == 0.0 or norm_y == 0.0:
        return float("nan")
    return float(cross / (norm_x * norm_y))


def agreement_rate(a: Sequence[int], b: Sequence[int]) -> float:
    """Fraction of paired positions where the two label sequences agree."""

    if len(a) != len(b):
        raise ValueError("sequences must have equal length")
    if not a:
        return float("nan")
    return sum(int(x == y) for x, y in zip(a, b)) / len(a)


def renormalize_log_distribution(log_scores: np.ndarray) -> np.ndarray:
    """Renormalize rows of log scores into log probabilities via logsumexp."""

    log_scores = np.asarray(log_scores, dtype=np.float64)
    if log_scores.ndim != 2:
        raise ValueError("log_scores must be [n, num_classes]")
    max_score = log_scores.max(axis=1, keepdims=True)
    log_norm = max_score + np.log(np.exp(log_scores - max_score).sum(axis=1, keepdims=True))
    return log_scores - log_norm


def kl_divergence_from_logs(log_p: np.ndarray, log_q: np.ndarray) -> np.ndarray:
    """Per-example ``KL(p || q)`` from row-wise log probabilities."""

    log_p = np.asarray(log_p, dtype=np.float64)
    log_q = np.asarray(log_q, dtype=np.float64)
    if log_p.shape != log_q.shape or log_p.ndim != 2:
        raise ValueError("log_p and log_q must be matching [n, num_classes] arrays")
    p = np.exp(log_p)
    return np.sum(p * (log_p - log_q), axis=1)


def select_kappa_layers(
    pred_val_acc: Mapping[int, float],
    know_val_acc: Mapping[int, float],
    *,
    min_pred_acc: float = 0.85,
    window: int = 3,
) -> list[int]:
    """Validation-based layer selection following Park et al. (2025).

    Layers are eligible when the prediction probe's validation accuracy
    reaches ``min_pred_acc``. Among runs of consecutive eligible layers, the
    width-``window`` run segment with the highest mean knowledge-probe
    validation accuracy is selected, ties broken toward the shallower start.
    When no run is at least ``window`` wide, the longest run is used with the
    same rule; with no eligible layers the selection is empty.
    """

    if window <= 0:
        raise ValueError("window must be positive")
    eligible = sorted(layer for layer, acc in pred_val_acc.items() if acc >= min_pred_acc)
    if not eligible:
        return []
    runs: list[list[int]] = [[eligible[0]]]
    for layer in eligible[1:]:
        if layer == runs[-1][-1] + 1:
            runs[-1].append(layer)
        else:
            runs.append([layer])
    width = min(window, max(len(run) for run in runs))
    best_start: list[int] | None = None
    best_score = -np.inf
    for run in runs:
        if len(run) < width:
            continue
        for start in range(len(run) - width + 1):
            segment = run[start : start + width]
            score = float(np.mean([know_val_acc[layer] for layer in segment]))
            if score > best_score:
                best_score = score
                best_start = segment
    if best_start is None:
        raise RuntimeError("Layer selection failed despite eligible layers.")
    return list(best_start)


class KappaEditor:
    """Closed-form minimal-norm realignment of prediction-subspace coordinates.

    Given raw-space probe parameters, ``apply`` maps hidden states ``h`` to the
    nearest ``h'`` whose centered prediction-probe logits equal
    ``alpha *`` the centered knowledge-probe logits of ``h``:

        minimize ||h' - h||^2  s.t.  C W_out h' + C b_out = alpha (C W_gt h + C b_gt)

    where ``C`` centers logits across classes (softmax gauge). ``h' - h``
    stays inside the row space of ``C W_out``; orthogonal components are
    untouched. With ``center_logits=False`` the constraint binds raw logits.
    """

    def __init__(
        self,
        w_out: torch.Tensor,
        b_out: torch.Tensor,
        w_gt: torch.Tensor,
        b_gt: torch.Tensor,
        *,
        alpha: float = 1.0,
        center_logits: bool = True,
    ) -> None:
        w_out = torch.as_tensor(w_out, dtype=torch.float64)
        w_gt = torch.as_tensor(w_gt, dtype=torch.float64)
        b_out = torch.as_tensor(b_out, dtype=torch.float64).reshape(-1)
        b_gt = torch.as_tensor(b_gt, dtype=torch.float64).reshape(-1)
        if w_out.shape != w_gt.shape:
            raise ValueError("w_out and w_gt must have matching shapes")
        if b_out.shape[0] != w_out.shape[0] or b_gt.shape[0] != w_gt.shape[0]:
            raise ValueError("bias shapes must match the number of classes")
        if center_logits:
            w_out_c = w_out - w_out.mean(dim=0, keepdim=True)
            b_out_c = b_out - b_out.mean()
            w_gt_c = w_gt - w_gt.mean(dim=0, keepdim=True)
            b_gt_c = b_gt - b_gt.mean()
        else:
            w_out_c, b_out_c, w_gt_c, b_gt_c = w_out, b_out, w_gt, b_gt
        self.alpha = float(alpha)
        self.center_logits = bool(center_logits)
        self.constraint_matrix = w_out_c
        self.constraint_bias = b_out_c
        self.target_matrix = w_gt_c
        self.target_bias = b_gt_c
        self.constraint_pinv = torch.linalg.pinv(w_out_c)

    def to(self, device: torch.device | str) -> "KappaEditor":
        for name in ("constraint_matrix", "constraint_bias", "target_matrix", "target_bias", "constraint_pinv"):
            setattr(self, name, getattr(self, name).to(device))
        return self

    def apply(self, hidden: torch.Tensor) -> torch.Tensor:
        """Edit hidden states shaped ``[..., hidden_dim]``; dtype is preserved."""

        original_dtype = hidden.dtype
        h = hidden.to(dtype=torch.float64)
        target = self.alpha * (h @ self.target_matrix.T + self.target_bias)
        current = h @ self.constraint_matrix.T + self.constraint_bias
        edited = h + (target - current) @ self.constraint_pinv.T
        return edited.to(dtype=original_dtype)
