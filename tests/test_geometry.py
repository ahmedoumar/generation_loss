"""The geometry estimators recover planted ground truth.

States are simulated as h = t b_t + k b_k + colour mean + isotropic noise, with t, k drawn independently as in the
load test set, so the true S = b_k . b_t / |b_t|^2 and cos(b_t, b_k) are known.
"""
import numpy as np
import pytest

from genloss.geometry import (bin_index, centroids, crossfit, plane, quarters, ratio, residualizer, rsa, ve, whiten,
                              zscore)

T_BINS = [(1, 4), (5, 8), (9, 12), (13, 16), (17, 20)]
K_BINS = [(1, 8), (9, 16), (17, 24), (25, 32), (33, 40)]


def simulate(S, cos, n=2000, D=128, seed=0):
    rng = np.random.default_rng(seed)
    t = rng.integers(1, 21, n).astype(float)
    k = rng.integers(1, 41, n).astype(float)
    colour = np.array(["red", "blue", "black"])[rng.integers(0, 3, n)]
    u = rng.standard_normal(D)
    u /= np.linalg.norm(u)
    w = rng.standard_normal(D)
    w -= (w @ u) * u
    w /= np.linalg.norm(w)
    bt = 0.3 * u
    bk = (S / cos) * 0.3 * (cos * u + np.sqrt(1 - cos ** 2) * w)
    means = {c: 3 * rng.standard_normal(D) for c in ("red", "blue", "black")}
    H = t[:, None] * bt + k[:, None] * bk + np.array([means[c] for c in colour]) + rng.standard_normal((n, D))
    return H, t, k, colour, rng


@pytest.mark.parametrize("S,cos", [(0.0, 0.5), (0.5, 0.5), (1.0, 1.0), (-0.2, -0.4)])
def test_crossfit_recovers_planted_S_and_cosine(S, cos):
    H, t, k, colour, rng = simulate(S if S else 1e-9, cos)
    res = residualizer(colour)
    X, Z = np.nan_to_num(zscore(res(H))), res(np.c_[t, k])
    est = np.nanmean([crossfit(X, Z, rng.random(len(t)) < 0.5)[:2] for _ in range(10)], 0)
    assert est[0] == pytest.approx(S, abs=0.05)
    if S:
        assert est[1] == pytest.approx(cos, abs=0.05)


def test_axis_free_and_whitened_estimates_agree_with_planted_values():
    H, t, k, colour, rng = simulate(0.5, 0.5)
    res = residualizer(colour)
    X, Z = np.nan_to_num(zscore(res(H))), res(np.c_[t, k])
    Xw = whiten(X, Z)
    r = rsa(Xw, t, k, T_BINS, K_BINS, rng)
    assert r["S_rsa"] == pytest.approx(0.5, abs=0.06)
    assert r["cos_rsa"] == pytest.approx(0.5, abs=0.06)
    assert r["r2_linear"] > 0.95 > r["r2_total"]
    cos_white = np.nanmean([crossfit(Xw, Z, rng.random(len(t)) < 0.5)[1] for _ in range(10)])
    assert cos_white == pytest.approx(0.5, abs=0.06)


def test_residualizer_removes_colour_means_and_ratio_recovers_behavioural_S():
    H, t, k, colour, rng = simulate(0.5, 0.5)
    res = residualizer(colour)
    R = res(H)
    for c in ("red", "blue", "black"):
        assert np.abs(R[colour == c].mean(0)).max() < 1e-9
    answers = t + 0.3 * k + 2.0 * (colour == "red") + rng.standard_normal(len(t))
    S_beh, gain_t, _ = ratio(res(answers[:, None])[:, 0], res(np.c_[t, k]))
    assert S_beh == pytest.approx(0.3, abs=0.02) and gain_t == pytest.approx(1.0, abs=0.02)


def test_plane_holds_a_linear_code_as_well_as_the_best_two_dimensional_plane():
    H, t, k, colour, rng = simulate(0.5, 0.5)
    res = residualizer(colour)
    X, Z = np.nan_to_num(zscore(res(H))), res(np.c_[t, k])
    cell = bin_index(t, T_BINS) * len(K_BINS) + bin_index(k, K_BINS)
    half = rng.random(len(t)) < 0.5
    A, B = np.flatnonzero(half), np.flatnonzero(~half)
    P, _, _ = plane(X[A], Z[A])
    B1, B2 = quarters(cell, B, rng)
    C1, C2 = centroids(X, cell, B1), centroids(X, cell, B2)
    CA = centroids(X, cell, A)
    pc2 = np.linalg.svd(CA - CA.mean(0), full_matrices=False)[2][:2].T
    assert ve(P, C1, C2) > 0.9
    assert ve(P, C1, C2) == pytest.approx(ve(pc2, C1, C2), abs=0.05)


def test_bin_index_marks_out_of_range_values():
    assert bin_index(np.array([1, 4, 5, 20, 21, 0]), T_BINS).tolist() == [0, 0, 1, 4, -1, -1]
