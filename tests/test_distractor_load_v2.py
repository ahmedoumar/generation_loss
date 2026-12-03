"""Unit checks for the v2 study helpers and its new estimators (planted geometries)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from genloss import distractor_load_v2 as dl  # noqa: E402
from genloss.geometry import crossfit, residualizer, zscore  # noqa: E402


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_windows_are_contiguous_thirds_and_match_v1_for_28_layers():
    w = dl.thirds(28)
    assert (w["early"][0], w["early"][-1], w["middle"][0], w["middle"][-1], w["late"][-1]) == (0, 8, 9, 17, 27)
    w36 = dl.thirds(36)
    assert w36["early"] == list(range(0, 12)) and w36["middle"] == list(range(12, 24)) and w36["late"] == list(range(24, 36))
    for n in (28, 36):
        w = dl.thirds(n)
        assert w["early"] + w["middle"] + w["late"] == w["all"] == list(range(n))


def test_edit_layers_follow_v1_convention():
    assert dl.edit_layers(28, (0.25, 0.4, 0.5, 0.6, 0.75, 0.9)) == [6, 10, 13, 16, 20, 24]  # v1 interventions
    assert dl.edit_layers(36, (0.75,)) == [26]


def test_condition_helpers():
    assert dl.CONDITIONS[0] == "raw" and len(dl.DOSES) == 11
    assert dl.source_of("p000") == "none" and dl.source_of("d2_p025") == "d2" and dl.dose_of("d1_p005") == 0.05


def test_crossfit3_recovers_planted_per_colour_shortcut():
    geo = _load("analyze_geometry_v2", "scripts/distractor_load_v2/analyze_geometry.py")
    rng = np.random.default_rng(0)
    n, D = 4000, 64
    t = rng.integers(0, 10, n).astype(float)
    k = rng.integers(2, 31, n).astype(float)
    k2 = np.array([rng.integers(1, kk) for kk in k], float)
    k1 = k - k2
    colour = rng.choice(["red", "blue", "black"], n)
    bt = rng.standard_normal(D)
    other = rng.standard_normal(D)
    other -= (other @ bt) / (bt @ bt) * bt
    b1 = 0.6 * bt + 0.3 * other       # colour-1 distractors move the state 0.6 targets along the target axis
    b2 = 0.2 * bt - 0.5 * other       # colour-2 distractors only 0.2
    H = t[:, None] * bt + k1[:, None] * b1 + k2[:, None] * b2 + 0.5 * rng.standard_normal((n, D))
    H += {"red": 1.0, "blue": -1.0, "black": 0.0}["red"] * (colour == "red")[:, None]
    res = residualizer(colour)
    X = np.nan_to_num(zscore(res(H)))
    Z3 = res(np.c_[t, k1, k2])
    est = np.nanmean([geo.crossfit3(X, Z3, rng.random(n) < 0.5) for _ in range(10)], 0)
    # z-scoring rescales dimensions, so compare with the same estimator on unscaled states as the reference
    ref = np.nanmean([geo.crossfit3(res(H), Z3, rng.random(n) < 0.5) for _ in range(10)], 0)
    assert np.allclose(ref, [0.6, 0.2], atol=0.02)
    assert abs(est[0] - est[1]) > 0.2  # the two colours stay separable after z-scoring


def test_total_k_shortcut_on_d2_matches_d1_when_colours_are_coded_alike():
    rng = np.random.default_rng(1)
    n, D = 4000, 32
    t = rng.integers(0, 10, n).astype(float)
    k = rng.integers(2, 31, n).astype(float)
    colour = rng.choice(["red", "blue", "black"], n)
    bt, bk = rng.standard_normal(D), rng.standard_normal(D)
    bk = 0.4 * bt + 0.2 * bk
    H = t[:, None] * bt + k[:, None] * bk + rng.standard_normal((n, D))
    res = residualizer(colour)
    S = np.mean([crossfit(res(H), res(np.c_[t, k]), rng.random(n) < 0.5)[0] for _ in range(10)])
    assert abs(S - (bk @ bt) / (bt @ bt)) < 0.02
