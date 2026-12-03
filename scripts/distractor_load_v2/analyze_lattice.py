#!/usr/bin/env python3
"""Accounting for the target/distractor plane (v2; method of scripts/distractor_load/analyze_lattice.py), per model x
seed x condition x layer on the d1 test set. Conditions: raw, p000, d1_p025, d2_p025, d1_p100, d2_p100.

Same preprocessing as analyze_dose_geometry.py (colour partialled out, z-scored states, 5 x 5 (t, k) bins). For each
of N_SPLIT random image halves A/B the plane is fitted on A (e1 = b_t / |b_t|, e2 = b_k orthogonalised) and evaluated
on B only.

  lattice     held-out bin centroids in the plane, in units of one target, averaged over splits (plus every split)
  cos_tk      cross-fitted cosine between b_t and b_k (unorthogonalised), bootstrap CI over images;
              S = cos_tk * gain_kt with gain_kt = |b_k| / |b_t|
  ve_plane    share of held-out between-bin signal variance inside the plane. Unbiased: B is split into two
              bin-balanced quarters and variance is the inner product of their centred centroid matrices (noise in
              one quarter is independent of the other), so ve = <P C1, P C2> / <C1, C2>; ve_t / ve_k for e1 / e2 alone.
              The plane holds only the linear t and k effects, so 1 - ve is curvature and t x k interaction.
  ve_pc2      the same for the top-2 PCs of A's centroids: the best any 2-D plane fitted on A does (ceiling)
  ve_null     ve_plane when the plane is fitted on A with (t, k) labels permuted (N_PERM per split); 95th percentile.
              Not near zero: shuffled-label regression weights are random image mixtures, so they lean toward the
              high-variance directions, which here are count-dominated.
  shuffled    held-out lattice in a plane fitted on permuted labels (first split only; averaging over splits would
              cancel the arbitrary orientations), in the real plane's target units
  shared      every condition's held-out centroids in the raw model's plane (raw z-scoring, raw |b_t| units), and the
              angles between each condition's b_t / b_k and the raw model's, with the raw split-half angle as baseline

Writes analysis/lattice_stats.csv and analysis/lattice_plane_<model>_seed<s>.npz.
Usage: python scripts/distractor_load_v2/analyze_lattice.py [n_boot]
"""
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from genloss.distractor_load_v2 import ANALYSIS as OUT, K_BINS, MODELS, SEEDS, T_BINS, bin_index, load_cell, model_spec, write_csv  # noqa: E402
from genloss.geometry import angle, betas, centroids, crossfit, plane, quarters, residualizer, ve, zscore  # noqa: E402

N_SPLIT, N_PERM = 20, 5
CONDITIONS = ["raw", "p000", "d1_p025", "d2_p025", "d1_p100", "d2_p100"]


def cell_model(job):
    model_key, seed, n_boot = job
    m = model_spec(model_key)
    rng = np.random.default_rng(2718 + seed)
    D = {c: load_cell(m["model_tag"], c, "d1", None if c == "raw" else seed) for c in CONDITIONS}
    x = D["raw"]
    assert all(np.array_equal(D[c]["t"], x["t"]) and np.array_equal(D[c]["k"], x["k"]) for c in CONDITIONS)
    n = len(x["t"])
    res = residualizer(x["colour"])
    Z = res(np.c_[x["t"], x["k"]])
    cell = bin_index(x["t"], T_BINS) * len(K_BINS) + bin_index(x["k"], K_BINS)
    shape = (len(T_BINS), len(K_BINS), 2)
    rows, arrays = [], {}
    for layer in x["keys"]:
        Xr = {c: res(D[c]["H"][layer]) for c in CONDITIONS}
        Xz = {c: np.nan_to_num(zscore(Xr[c])) for c in CONDITIONS}
        Xs = {c: np.nan_to_num(zscore(Xr[c], ref=Xr["raw"])) for c in CONDITIONS}  # raw model's coordinates
        halves = [rng.random(n) < 0.5 for _ in range(N_SPLIT)]
        for cond in CONDITIONS:
            X = Xz[cond]
            grids, shuf, shared, acc = [], [], [], {k: [] for k in ("S", "cos", "gain", "ve", "ve_t", "ve_k", "ve_pc2", "ang_t",
                                                                      "ang_k", "ang_t_base", "ang_k_base")}
            nulls = []
            for half in halves:
                A, B = np.flatnonzero(half), np.flatnonzero(~half)
                P, nt, Bt = plane(X[A], Z[A])
                grids.append((centroids(X, cell, B) @ P / nt).reshape(shape))
                B1, B2 = quarters(cell, B, rng)
                C1, C2 = centroids(X, cell, B1), centroids(X, cell, B2)
                acc["ve"].append(ve(P, C1, C2))
                acc["ve_t"].append(ve(P[:, :1], C1, C2))
                acc["ve_k"].append(ve(P[:, 1:], C1, C2))
                CA = centroids(X, cell, A)
                CA = CA[~np.isnan(CA).any(1)]
                acc["ve_pc2"].append(ve(np.linalg.svd(CA - CA.mean(0), full_matrices=False)[2][:2].T, C1, C2))
                for p in range(N_PERM):
                    Pp, _, _ = plane(X[A], Z[A][rng.permutation(len(A))])
                    nulls.append(ve(Pp, C1, C2))
                    if p == 0:
                        shuf.append((centroids(X, cell, B) @ Pp / nt).reshape(shape))
                S, cos, tt, kk = crossfit(X, Z, half)
                acc["S"].append(S)
                acc["cos"].append(cos)
                acc["gain"].append(np.sqrt(kk / tt) if tt > 0 and kk > 0 else np.nan)
                # raw model's frame: raw axes fitted on A, this condition's held-out centroids from B
                Pr, ntr, Br = plane(Xs["raw"][A], Z[A])
                shared.append((centroids(Xs[cond], cell, B) @ Pr / ntr).reshape(shape))
                Bc = betas(Xs[cond][B], Z[B])
                Brb = betas(Xs["raw"][B], Z[B])
                acc["ang_t"].append(angle(Br[0], Bc[0]))
                acc["ang_k"].append(angle(Br[1], Bc[1]))
                acc["ang_t_base"].append(angle(Br[0], Brb[0]))
                acc["ang_k_base"].append(angle(Br[1], Brb[1]))
            boot = []
            for _ in range(n_boot):
                b = rng.integers(0, n, n)
                boot.append(crossfit(X[b], Z[b], (rng.random(n) < 0.5)[b])[1])
            rec = dict(model=model_key, seed=seed, condition=cond, layer=layer, n_images=n,
                       n_per_bin_min=int(np.bincount(cell, minlength=25).min()),
                       n_per_bin_median=float(np.median(np.bincount(cell, minlength=25))))
            rec.update({k: float(np.nanmean(v)) for k, v in acc.items()})
            rec["cos_lo"], rec["cos_hi"] = np.nanpercentile(boot, [2.5, 97.5])
            rec["ve_null95"] = float(np.percentile(nulls, 95))
            rec["ve_null_mean"] = float(np.mean(nulls))
            rows.append(rec)
            arrays[f"{cond}|{layer}|mean"] = np.nanmean(grids, 0)
            arrays[f"{cond}|{layer}|splits"] = np.array(grids)
            arrays[f"{cond}|{layer}|shuffled"] = shuf[0]  # one shuffle: orientations are arbitrary, a mean cancels
            arrays[f"{cond}|{layer}|shared"] = np.nanmean(shared, 0)
        print(model_key, seed, layer, "done", flush=True)
    np.savez_compressed(OUT / f"lattice_plane_{model_key}_seed{seed}.npz", **arrays)
    return rows


def main():
    n_boot = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    jobs = [(mk, s, n_boot) for mk in MODELS for s in SEEDS]
    with ProcessPoolExecutor(len(jobs), mp_context=multiprocessing.get_context("spawn")) as ex:
        results = list(ex.map(cell_model, jobs))
    write_csv(OUT / "lattice_stats.csv", [r for rows in results for r in rows])


if __name__ == "__main__":
    main()
