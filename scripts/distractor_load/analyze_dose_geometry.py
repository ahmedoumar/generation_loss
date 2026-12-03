#!/usr/bin/env python3
"""RQ1-RQ3 geometry of the count code on the distractor-load test sets, per model x condition x layer.

Conditions: raw model and the four training-dose adapters (p000 ... p100). Test domains: clean (k = 0),
load (k = 1-40, independent of t) and fixed_total (t + k fixed at 25 or 35). Target colour is partialled out of
states and labels throughout; states are z-scored per cell unless noted.

  S          (load) cross-fitted encoding index (b_k . b_t)/|b_t|^2: one distractor's movement along the target
             axis in target units (0 = ignored, 1 = coded as a target). Bootstrap CI over images; k-permuted null.
  S_ruler    (load) along this condition's clean-image target axis (fit on clean, d0-style ruler).
  S_fixed    (fixed_total) 1 - slope(projection on clean target axis ~ t | total) / target gain along that axis on
             load images: an independent estimate of S that needs no t/k independence (slope within a fixed total
             = alpha (1 - S), alpha = target gain under clutter). gain_clutter = alpha_load / alpha_clean.
  snr_t      whitened target-axis length per unit count (top-64 PCs, Ledoit-Wolf noise), cross-fitted.
  S_local    S within target ranges 1-7 / 8-14 / 15-20 (curvature check for the global axis), with bootstrap CI.
  S_rsa      axis-free S from crossnobis squared distances between 5 x 5 (t, k) bins (see rsa); r2_linear, r2_total,
             r2_target compare the linear two-variable code with collinear total-only and target-only codes.
  frac_1d    share of between-count variance of target centroids on their leading axis (clean and load).
Behaviour: accuracy, MAE, signed error, S_beh (answer ~ t + k on load), S_beh_fixed (1 - slope of answer on t within
a fixed total / answer gain on load).

Usage: python scripts/distractor_load/analyze_dose_geometry.py [n_boot] [condition ...]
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
from genloss.distractor_load import ANALYSIS as OUT, CONDITIONS, CONTRACT, DOMAINS, K_BINS, T_BINS, bin_index, load_cell, write_csv  # noqa: E402
from genloss.geometry import betas, crossfit, ratio, residualizer, rsa, shape, whiten, zscore  # noqa: E402

LOCAL = [(1, 7), (8, 14), (15, 20)]


def lattice(Xz, Z, t, k, rng):
    """Cross-fitted 2-D target/distractor plane: axes from half A, held-out half-B centroids per (t, k) bin."""
    half = rng.random(len(t)) < 0.5
    Bt = betas(Xz[half], Z[half])
    e1 = Bt[0] / np.linalg.norm(Bt[0])
    e2 = Bt[1] - (Bt[1] @ e1) * e1
    e2 /= np.linalg.norm(e2)
    P = Xz[~half] @ np.c_[e1, e2]
    tb, kb = bin_index(t[~half], T_BINS), bin_index(k[~half], K_BINS)
    grid = np.full((len(T_BINS), len(K_BINS), 2), np.nan)
    for i in range(len(T_BINS)):
        for j in range(len(K_BINS)):
            m = (tb == i) & (kb == j)
            if m.sum() >= 2:
                grid[i, j] = P[m].mean(0)
    return grid / np.linalg.norm(Bt[0])  # in units of one target along e1


def cell(model_key, n_boot, conditions=CONDITIONS, states="states", site="", out=OUT):
    m = next(x for x in CONTRACT["models"] if x["key"] == model_key)
    rng = np.random.default_rng(1729)
    rows, behaviour, lattices = [], [], {}
    for cond in conditions:
        D = {d: load_cell(m["model_tag"], cond, d, states, site) for d in DOMAINS}
        for d, x in D.items():
            ok = ~np.isnan(x["ans"])
            rec = dict(model=model_key, condition=cond, domain=d, n=len(x["t"]), n_unparsed=int((~ok).sum()),
                       accuracy=float(np.mean(x["ans"] == x["t"])), mae=float(np.nanmean(np.abs(x["ans"] - x["t"]))),
                       signed_error=float(np.nanmean(x["ans"] - x["t"])))
            # behaviour uses parsed answers only, residualized among themselves (no unparsed answers occur so far)
            res_ok = residualizer(x["colour"][ok])
            if d == "load":
                Zb = res_ok(np.c_[x["t"], x["k"]][ok])
                yb = res_ok(x["ans"][ok][:, None])[:, 0]
                rec["S_beh"], a_load, _ = ratio(yb, Zb)
                rec["answer_gain"] = a_load  # answer slope per target under clutter (1 = calibrated)
                bs = []
                for _ in range(n_boot):
                    b = rng.integers(0, ok.sum(), ok.sum())
                    bs.append(ratio(yb[b], Zb[b])[0])
                rec["S_beh_lo"], rec["S_beh_hi"] = np.percentile(bs, [2.5, 97.5])
            if d == "fixed_total":
                T = x["t"] + x["k"]
                Zf = res_ok(np.c_[x["t"], T == T.max()][ok])
                slope = np.linalg.lstsq(Zf, res_ok(x["ans"][ok][:, None])[:, 0], rcond=None)[0][0]
                rec["S_beh_fixed"] = 1 - slope / a_load  # slope within a fixed total = a (1 - S)
            behaviour.append(rec)
        for layer in D["clean"]["keys"]:
            c0 = D["clean"]
            res0 = residualizer(c0["colour"])
            X0 = res0(c0["H"][layer])
            X0z = zscore(X0)
            u = betas(X0z, res0(c0["t"][:, None]))[0]
            u /= np.linalg.norm(u)
            slope_clean = np.linalg.lstsq(res0(c0["t"][:, None]), X0z @ u, rcond=None)[0][0]
            sd0 = np.where(X0.std(0) < 1e-8, np.inf, X0.std(0))
            rec = dict(model=model_key, condition=cond, layer=layer)
            rec["frac_1d_clean"] = shape(np.nan_to_num(X0z), c0["t"], rng)["frac_1d"]
            # load: encoding geometry
            x = D["load"]
            res = residualizer(x["colour"])
            Xr = res(x["H"][layer])
            Xz = np.nan_to_num(zscore(Xr))
            Z = res(np.c_[x["t"], x["k"]])
            Xw = whiten(Xz, Z)
            pts = []
            for _ in range(20):
                half = rng.random(len(x["t"])) < 0.5
                S, cos, _, _ = crossfit(Xz, Z, half)
                _, cosw, ttw, kkw = crossfit(Xw, Z, half)
                pts.append((S, cos, cosw, np.sqrt(max(ttw, 0)), np.sqrt(max(kkw, 0))))
            rec.update(zip(["S", "cos_tk", "cos_tk_white", "snr_t", "snr_k"], np.nanmean(pts, 0)))
            proj = np.nan_to_num((Xr - X0.mean(0)) / sd0) @ u
            rec["S_ruler"], alpha_load, _ = ratio(res(proj[:, None])[:, 0], Z)
            rec["gain_clutter"] = alpha_load / slope_clean  # target gain along the ruler under clutter vs clean
            rec["S_null"] = crossfit(Xz, res(np.c_[x["t"], rng.permutation(x["k"])]), rng.random(len(x["t"])) < 0.5)[0]
            bs = []
            for _ in range(n_boot):
                b = rng.integers(0, len(x["t"]), len(x["t"]))
                half = (rng.random(len(x["t"])) < 0.5)[b]
                bs.append((crossfit(Xz[b], Z[b], half)[0], ratio(res(proj[:, None])[b, 0], Z[b])[0]))
            bs = np.array(bs)
            rec["S_lo"], rec["S_hi"] = np.nanpercentile(bs[:, 0], [2.5, 97.5])
            rec["S_ruler_lo"], rec["S_ruler_hi"] = np.nanpercentile(bs[:, 1], [2.5, 97.5])
            for lo, hi in LOCAL:
                mloc = (x["t"] >= lo) & (x["t"] <= hi)
                Zl = residualizer(x["colour"][mloc])(np.c_[x["t"], x["k"]][mloc])
                Xl = np.nan_to_num(zscore(residualizer(x["colour"][mloc])(x["H"][layer][mloc])))
                rec[f"S_local_{lo}_{hi}"] = np.nanmean([crossfit(Xl, Zl, rng.random(mloc.sum()) < 0.5)[0] for _ in range(20)])
                bs = []
                for _ in range(n_boot):
                    b = rng.integers(0, mloc.sum(), mloc.sum())
                    bs.append(crossfit(Xl[b], Zl[b], (rng.random(mloc.sum()) < 0.5)[b])[0])
                rec[f"S_local_{lo}_{hi}_lo"], rec[f"S_local_{lo}_{hi}_hi"] = np.nanpercentile(bs, [2.5, 97.5])
            rec["frac_1d_load"] = shape(Xz, x["t"], rng)["frac_1d"]
            rec.update(rsa(Xw, x["t"], x["k"], T_BINS, K_BINS, rng))
            # fixed total: slope along the clean target axis within a fixed total
            f = D["fixed_total"]
            resf = residualizer(f["colour"])
            projf = np.nan_to_num((resf(f["H"][layer]) - X0.mean(0)) / sd0) @ u
            T = f["t"] + f["k"]
            Zf = resf(np.c_[f["t"], T == T.max()])
            slope_f = np.linalg.lstsq(Zf, resf(projf[:, None])[:, 0], rcond=None)[0][0]
            # within a fixed total the slope is alpha (1 - S), with alpha the target gain under clutter (from load)
            rec["S_fixed"] = 1 - slope_f / alpha_load
            bs = []
            for _ in range(n_boot):
                b = rng.integers(0, len(f["t"]), len(f["t"]))
                bl = rng.integers(0, len(x["t"]), len(x["t"]))
                a_b = ratio(res(proj[:, None])[bl, 0], Z[bl])[1]
                bs.append(1 - np.linalg.lstsq(Zf[b], resf(projf[:, None])[b, 0], rcond=None)[0][0] / a_b)
            rec["S_fixed_lo"], rec["S_fixed_hi"] = np.percentile(bs, [2.5, 97.5])
            rows.append(rec)
            lattices[f"{cond}|{layer}"] = lattice(Xz, Z, x["t"], x["k"], rng)
        print(model_key, cond, "done", flush=True)
    np.savez_compressed(out / f"lattice_{model_key}.npz", **lattices)
    return rows, behaviour


def main():
    n_boot = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    conditions = sys.argv[2:] or CONDITIONS
    OUT.mkdir(parents=True, exist_ok=True)
    keys = [m["key"] for m in CONTRACT["models"]]
    with ProcessPoolExecutor(len(keys), mp_context=multiprocessing.get_context("spawn")) as ex:
        results = list(ex.map(cell, keys, [n_boot] * len(keys), [conditions] * len(keys)))
    write_csv(OUT / "geometry_layers.csv", [r for res in results for r in res[0]])
    write_csv(OUT / "behaviour.csv", [r for res in results for r in res[1]])


if __name__ == "__main__":
    main()
