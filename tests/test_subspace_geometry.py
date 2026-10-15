from __future__ import annotations

import numpy as np
import torch

from genloss.subspace_geometry import (
    KappaEditor,
    agreement_rate,
    center_class_rows,
    destandardize_probe,
    kl_divergence_from_logs,
    linear_cka,
    mean_principal_angle_deg,
    orthonormal_rowspace,
    principal_angles_deg,
    probe_subspace,
    random_mean_angle_baseline,
    renormalize_log_distribution,
    select_kappa_layers,
)


def test_destandardize_probe_preserves_logits() -> None:
    rng = np.random.default_rng(0)
    weight = rng.standard_normal((5, 12))
    bias = rng.standard_normal(5)
    mean = rng.standard_normal(12)
    std = rng.uniform(0.5, 2.0, 12)
    h = rng.standard_normal((7, 12))
    logits_std = (h - mean) / std @ weight.T + bias
    w_raw, b_raw = destandardize_probe(weight, bias, mean, std)
    logits_raw = h @ w_raw.T + b_raw
    assert np.allclose(logits_std, logits_raw)


def test_center_class_rows_removes_row_mean() -> None:
    weight = np.arange(12, dtype=np.float64).reshape(3, 4)
    centered = center_class_rows(weight)
    assert np.allclose(centered.mean(axis=0), 0.0)


def test_orthonormal_rowspace_rank_deficient() -> None:
    base = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    stacked = np.vstack([base, base.sum(axis=0, keepdims=True)])
    basis = orthonormal_rowspace(stacked)
    assert basis.shape == (2, 3)
    assert np.allclose(basis @ basis.T, np.eye(2))


def test_principal_angles_identical_and_orthogonal() -> None:
    a = orthonormal_rowspace(np.random.default_rng(1).standard_normal((3, 10)))
    assert np.allclose(principal_angles_deg(a, a), 0.0, atol=1e-8)
    e12 = np.eye(10)[:2]
    e34 = np.eye(10)[2:4]
    assert np.allclose(principal_angles_deg(e12, e34), 90.0)


def test_principal_angles_known_45_degrees() -> None:
    a = np.array([[1.0, 0.0, 0.0]])
    b = np.array([[1.0, 1.0, 0.0]]) / np.sqrt(2.0)
    angles = principal_angles_deg(a, b)
    assert np.allclose(angles, [45.0])


def test_principal_angles_basis_invariance() -> None:
    rng = np.random.default_rng(2)
    raw_a = rng.standard_normal((4, 16))
    raw_b = rng.standard_normal((4, 16))
    mix = rng.standard_normal((4, 4)) + 4.0 * np.eye(4)
    angles = principal_angles_deg(orthonormal_rowspace(raw_a), orthonormal_rowspace(raw_b))
    angles_mixed = principal_angles_deg(orthonormal_rowspace(mix @ raw_a), orthonormal_rowspace(raw_b))
    assert np.allclose(angles, angles_mixed, atol=1e-6)


def test_probe_subspace_rank_after_centering() -> None:
    rng = np.random.default_rng(3)
    weight = rng.standard_normal((6, 20))
    mean = np.zeros(20)
    std = np.ones(20)
    basis = probe_subspace(weight, mean, std, center=True)
    assert basis.shape[0] == 5


def test_random_baseline_near_ninety_in_high_dim() -> None:
    draws = random_mean_angle_baseline(2048, 19, 19, n_draws=20, seed=0)
    assert draws.shape == (20,)
    assert 80.0 < float(np.mean(draws)) <= 90.0


def test_linear_cka_invariances() -> None:
    rng = np.random.default_rng(4)
    x = rng.standard_normal((50, 6))
    rotation = np.linalg.qr(rng.standard_normal((6, 6)))[0]
    assert np.isclose(linear_cka(x, 3.0 * x @ rotation), 1.0)
    y = rng.standard_normal((50, 6))
    assert linear_cka(x, y) < 0.4


def test_linear_cka_is_undefined_for_zero_centered_gram_norm() -> None:
    constant = np.ones((12, 4), dtype=np.float64)
    varying = np.arange(48, dtype=np.float64).reshape(12, 4)
    assert np.isnan(linear_cka(constant, constant))
    assert np.isnan(linear_cka(constant, varying))
    assert np.isnan(linear_cka(varying, constant))


def test_agreement_rate() -> None:
    assert agreement_rate([1, 2, 3, 4], [1, 2, 0, 4]) == 0.75


def test_renormalize_and_kl_roundtrip() -> None:
    rng = np.random.default_rng(5)
    log_scores = rng.standard_normal((8, 20))
    log_p = renormalize_log_distribution(log_scores)
    assert np.allclose(np.exp(log_p).sum(axis=1), 1.0)
    assert np.allclose(kl_divergence_from_logs(log_p, log_p), 0.0, atol=1e-12)
    log_q = renormalize_log_distribution(rng.standard_normal((8, 20)))
    assert np.all(kl_divergence_from_logs(log_p, log_q) > 0.0)


def test_select_kappa_layers_window_and_ties() -> None:
    pred = {layer: (0.9 if 4 <= layer <= 12 else 0.2) for layer in range(20)}
    know = {layer: 0.5 for layer in range(20)}
    know[6], know[7], know[8] = 0.9, 0.95, 0.9
    assert select_kappa_layers(pred, know, min_pred_acc=0.85, window=3) == [6, 7, 8]
    # Tie: identical scores must resolve to the shallower start.
    flat_know = {layer: 0.5 for layer in range(20)}
    assert select_kappa_layers(pred, flat_know, min_pred_acc=0.85, window=3) == [4, 5, 6]


def test_select_kappa_layers_short_run_and_empty() -> None:
    pred = {0: 0.1, 1: 0.9, 2: 0.9, 3: 0.1, 4: 0.9}
    know = {0: 0.0, 1: 0.6, 2: 0.7, 3: 0.0, 4: 0.9}
    assert select_kappa_layers(pred, know, min_pred_acc=0.85, window=3) == [1, 2]
    assert select_kappa_layers({0: 0.1}, {0: 0.5}, min_pred_acc=0.85, window=3) == []


def _random_editor(seed: int, *, alpha: float = 1.0, center: bool = True) -> tuple[KappaEditor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    w_out = torch.randn(9, 32, generator=gen, dtype=torch.float64)
    b_out = torch.randn(9, generator=gen, dtype=torch.float64)
    w_gt = torch.randn(9, 32, generator=gen, dtype=torch.float64)
    b_gt = torch.randn(9, generator=gen, dtype=torch.float64)
    h = torch.randn(5, 32, generator=gen, dtype=torch.float64)
    return KappaEditor(w_out, b_out, w_gt, b_gt, alpha=alpha, center_logits=center), h


def test_kappa_edit_satisfies_constraint() -> None:
    editor, h = _random_editor(0)
    edited = editor.apply(h)
    achieved = edited @ editor.constraint_matrix.T + editor.constraint_bias
    target = editor.alpha * (h @ editor.target_matrix.T + editor.target_bias)
    assert torch.allclose(achieved, target, atol=1e-8)


def test_kappa_edit_is_minimal_and_in_row_space() -> None:
    editor, h = _random_editor(1)
    delta = editor.apply(h) - h
    basis = orthonormal_rowspace(editor.constraint_matrix.numpy())
    projected = delta.numpy() @ basis.T @ basis
    assert np.allclose(delta.numpy(), projected, atol=1e-8)


def test_kappa_edit_noop_when_aligned() -> None:
    gen = torch.Generator().manual_seed(2)
    w = torch.randn(9, 32, generator=gen, dtype=torch.float64)
    b = torch.randn(9, generator=gen, dtype=torch.float64)
    h = torch.randn(5, 32, generator=gen, dtype=torch.float64)
    editor = KappaEditor(w, b, w, b, alpha=1.0, center_logits=True)
    assert torch.allclose(editor.apply(h), h, atol=1e-8)


def test_kappa_edit_centered_gauge_matches_softmax() -> None:
    editor, h = _random_editor(3, center=True)
    edited = editor.apply(h)
    # After the edit, the prediction probe's softmax equals the knowledge
    # probe's softmax on the original state (the gauge cancels in softmax).
    logits_out = edited @ editor.constraint_matrix.T + editor.constraint_bias
    logits_gt = h @ editor.target_matrix.T + editor.target_bias
    assert torch.allclose(torch.softmax(logits_out, dim=1), torch.softmax(logits_gt, dim=1), atol=1e-8)


def test_kappa_edit_preserves_dtype_and_shape() -> None:
    editor, h = _random_editor(4)
    h16 = h.to(torch.bfloat16)
    edited = editor.apply(h16)
    assert edited.dtype == torch.bfloat16
    assert edited.shape == h16.shape
