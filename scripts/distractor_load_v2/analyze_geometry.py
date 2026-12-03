#!/usr/bin/env python3
"""Behaviour and count-code geometry for the v2 study, per model x condition x seed (x layer).

Estimators are those of v1 (scripts/distractor_load/analyze_dose_geometry.py, genloss.geometry), applied to the v2
test sets (1,000 ids; t = 0..9). Target colour is partialled out of states and labels throughout; states are
z-scored per cell unless noted. The raw model has no training seed (seed = "raw").

Behaviour (behaviour.csv, one row per model x condition x seed x domain):
  accuracy, MAE, signed error, n_unparsed; acc_t0 / mean_ans_t0 / p_pos_t0 on the t = 0 images (d0 = presupposition
  baseline; d1, d2, fixed_total = pure distractor leakage); accuracy on t >= 1.
  d1, d2       S_beh = b_k / b_t from answer ~ t + k + colour, bootstrap 95% CI; answer_gain = b_t.
  d2           S_beh_k1, S_beh_k2 from answer ~ t + k1 + k2 + colour (k1 = d1-colour squares kept, k2 = recoloured).
  d2 - d1      dS_beh_d2_d1: paired difference on the same ids (joint bootstrap over ids).
  fixed_total  S_beh_fixed = 1 - slope(answer ~ t | total) / answer gain on d1.
Geometry (geometry_layers.csv, one row per model x condition x seed x layer), on d1 unless noted:
  S, cos_tk, cos_tk_white, snr_t, snr_k, S_null, S CI; S_ruler, gain_clutter (clean target axis); S_fixed;
  S_local_<lo>_<hi> for t in 0-3 / 4-6 / 7-9; frac_1d_clean / frac_1d_load; S_rsa, cos_rsa, r2_linear, r2_total,
  r2_target, rsa_reliability (5 x 5 (t, k) bins);
  d2: S_d2 (total k) with CI, snr_t_d2, S_d2_k1 / S_d2_k2 (h = b_t t + b_1 k1 + b_2 k2), and dS_d2_d1 = S_d2 - S on
  the same ids with a joint bootstrap CI.
Lattices (cross-fitted d1 plane per layer) go to lattice_<model>_seed<s>.npz.

Usage: python scripts/distractor_load_v2/analyze_geometry.py [n_boot] [--models ...] [--jobs N]
"""
import argparse
import multiprocessing
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from genloss.distractor_load_v2 import ANALYSIS, CONDITIONS, DOMAINS, K_BINS, LOCAL, MODELS, SEEDS, T_BINS, bin_index, load_cell, model_spec, states_dir, write_csv  # noqa: E402
from genloss.geometry import betas, crossfit, ratio, residualizer, rsa, shape, whiten, zscore  # noqa: E402


def crossfit3(X, Z3, half):
    """Cross-fitted per-colour S on d2: Z3 = [t, k1, k2]; returns (S_1, S_2)."""
    A, B = betas(X[half], Z3[half]), betas(X[~half], Z3[~half])
    tt = A[0] @ B[0]
    if tt <= 0:
        return np.nan, np.nan
    return tuple(0.5 * (A[0] @ B[j] + A[j] @ B[0]) / tt for j in (1, 2))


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
    return grid / np.linalg.norm(Bt[0])


def s_beh(ans, t, kcols, colour):
    """Answer ~ t + k-columns + colour on parsed answers: (ratios b_k / b_t ..., b_t)."""
    ok = ~np.isnan(ans)
    res = residualizer(colour[ok])
    Z = res(np.c_[t, *kcols][ok])
    b = np.linalg.lstsq(Z, res(ans[ok][:, None])[:, 0], rcond=None)[0]
    return [bj / b[0] for bj in b[1:]], b[0]


def zero_target(x):
    m = x["t"] == 0
    a = x["ans"][m]
    return dict(n_t0=int(m.sum()), acc_t0=float(np.mean(a == 0)), mean_ans_t0=float(np.nanmean(a)),
                p_pos_t0=float(np.nanmean(a > 0)), acc_t_ge1=float(np.mean(x["ans"][~m] == x["t"][~m])))


def behaviour_rows(model_key, cond, seed, D, n_boot, rng):
    rows = []
    a_load = None
    for d, x in D.items():
        ok = ~np.isnan(x["ans"])
        rec = dict(model=model_key, condition=cond, seed=seed, domain=d, n=len(x["t"]), n_unparsed=int((~ok).sum()),
                   accuracy=float(np.mean(x["ans"] == x["t"])), mae=float(np.nanmean(np.abs(x["ans"] - x["t"]))),
                   signed_error=float(np.nanmean(x["ans"] - x["t"])), **zero_target(x))
        if d in ("d1", "d2"):
            (rec["S_beh"],), rec["answer_gain"] = s_beh(x["ans"], x["t"], [x["k"]], x["colour"])
            bs = []
            for _ in range(n_boot):
                b = rng.integers(0, len(x["t"]), len(x["t"]))
                bs.append(s_beh(x["ans"][b], x["t"][b], [x["k"][b]], x["colour"][b])[0][0])
            rec["S_beh_lo"], rec["S_beh_hi"] = np.percentile(bs, [2.5, 97.5])
            if d == "d1":
                a_load = rec["answer_gain"]
        if d == "d2":
            (rec["S_beh_k1"], rec["S_beh_k2"]), _ = s_beh(x["ans"], x["t"], [x["k1"], x["k2"]], x["colour"])
            x1 = D["d1"]
            assert list(x1["ids"]) == list(x["ids"])
            diff, bs = None, []
            diff = rec["S_beh"] - s_beh(x1["ans"], x1["t"], [x1["k"]], x1["colour"])[0][0]
            for _ in range(n_boot):
                b = rng.integers(0, len(x["t"]), len(x["t"]))
                bs.append(s_beh(x["ans"][b], x["t"][b], [x["k"][b]], x["colour"][b])[0][0]
                          - s_beh(x1["ans"][b], x1["t"][b], [x1["k"][b]], x1["colour"][b])[0][0])
            rec["dS_beh_d2_d1"] = diff
            rec["dS_beh_d2_d1_lo"], rec["dS_beh_d2_d1_hi"] = np.percentile(bs, [2.5, 97.5])
            rec["d_accuracy_d2_d1"] = rec["accuracy"] - float(np.mean(x1["ans"] == x1["t"]))
        if d == "fixed_total":
            res_ok = residualizer(x["colour"][ok])
            T = x["t"] + x["k"]
            Zf = res_ok(np.c_[x["t"], T == T.max()][ok])
            slope = np.linalg.lstsq(Zf, res_ok(x["ans"][ok][:, None])[:, 0], rcond=None)[0][0]
            rec["S_beh_fixed"] = 1 - slope / a_load if a_load else np.nan
        rows.append(rec)
    return rows


def cell(job):
    model_key, cond, seed, n_boot, layers_only = job
    m = model_spec(model_key)
    rng = np.random.default_rng(zlib.crc32(f"{model_key}|{cond}|{seed}".encode()))
    s = None if cond == "raw" else seed
    D = {d: load_cell(m["model_tag"], cond, d, s) for d in DOMAINS}
    for d in DOMAINS[1:]:
        assert list(D[d]["ids"]) == list(D["d0"]["ids"]), "test ids must be in the same order in every domain"
    seed_label = "raw" if cond == "raw" else seed
    behaviour = behaviour_rows(model_key, cond, seed_label, D, n_boot, rng)
    rows, lattices = [], {}
    c0, x, x2, f = D["d0"], D["d1"], D["d2"], D["fixed_total"]
    res0, res, resf = residualizer(c0["colour"]), residualizer(x["colour"]), residualizer(f["colour"])
    Z = res(np.c_[x["t"], x["k"]])
    Z3 = res(np.c_[x2["t"], x2["k1"], x2["k2"]])
    T = f["t"] + f["k"]
    Zf = resf(np.c_[f["t"], T == T.max()])
    n = len(x["t"])
    for layer in (layers_only or x["keys"]):
        X0 = res0(c0["H"][layer])
        X0z = zscore(X0)
        u = betas(X0z, res0(c0["t"][:, None]))[0]
        u /= np.linalg.norm(u)
        slope_clean = np.linalg.lstsq(res0(c0["t"][:, None]), X0z @ u, rcond=None)[0][0]
        sd0 = np.where(X0.std(0) < 1e-8, np.inf, X0.std(0))
        rec = dict(model=model_key, condition=cond, seed=seed_label, layer=layer)
        rec["frac_1d_clean"] = shape(np.nan_to_num(X0z), c0["t"] + 1, rng)["frac_1d"]  # +1: shape() uses log(levels)
        Xr = res(x["H"][layer])
        Xz = np.nan_to_num(zscore(Xr))
        Xw = whiten(Xz, Z)
        X2z = np.nan_to_num(zscore(res(x2["H"][layer])))
        X2w = whiten(X2z, res(np.c_[x2["t"], x2["k"]]))
        Z2 = res(np.c_[x2["t"], x2["k"]])
        pts = []
        for _ in range(20):
            half = rng.random(n) < 0.5
            S, cos, _, _ = crossfit(Xz, Z, half)
            _, cosw, ttw, kkw = crossfit(Xw, Z, half)
            S2, _, _, _ = crossfit(X2z, Z2, half)
            _, _, ttw2, _ = crossfit(X2w, Z2, half)
            S21, S22 = crossfit3(X2z, Z3, half)
            pts.append((S, cos, cosw, np.sqrt(max(ttw, 0)), np.sqrt(max(kkw, 0)), S2, np.sqrt(max(ttw2, 0)), S21, S22))
        rec.update(zip(["S", "cos_tk", "cos_tk_white", "snr_t", "snr_k", "S_d2", "snr_t_d2", "S_d2_k1", "S_d2_k2"],
                       np.nanmean(pts, 0)))
        rec["dS_d2_d1"] = rec["S_d2"] - rec["S"]
        proj = np.nan_to_num((Xr - X0.mean(0)) / sd0) @ u
        rec["S_ruler"], alpha_load, _ = ratio(res(proj[:, None])[:, 0], Z)
        rec["gain_clutter"] = alpha_load / slope_clean
        rec["S_null"] = crossfit(Xz, res(np.c_[x["t"], rng.permutation(x["k"])]), rng.random(n) < 0.5)[0]
        projf = np.nan_to_num((resf(f["H"][layer]) - X0.mean(0)) / sd0) @ u
        slope_f = np.linalg.lstsq(Zf, resf(projf[:, None])[:, 0], rcond=None)[0][0]
        rec["S_fixed"] = 1 - slope_f / alpha_load
        bs = []
        for _ in range(n_boot):
            b = rng.integers(0, n, n)
            half = (rng.random(n) < 0.5)[b]
            s1 = crossfit(Xz[b], Z[b], half)[0]
            s2 = crossfit(X2z[b], Z2[b], half)[0]
            bl = rng.integers(0, len(f["t"]), len(f["t"]))
            a_b = ratio(res(proj[:, None])[b, 0], Z[b])[1]
            sf = 1 - np.linalg.lstsq(Zf[bl], resf(projf[:, None])[bl, 0], rcond=None)[0][0] / a_b
            bs.append((s1, ratio(res(proj[:, None])[b, 0], Z[b])[0], s2, s2 - s1, sf))
        bs = np.array(bs)
        for j, name in enumerate(("S", "S_ruler", "S_d2", "dS_d2_d1", "S_fixed")):
            rec[f"{name}_lo"], rec[f"{name}_hi"] = np.nanpercentile(bs[:, j], [2.5, 97.5])
        for lo, hi in LOCAL:
            mloc = (x["t"] >= lo) & (x["t"] <= hi)
            rl = residualizer(x["colour"][mloc])
            Zl = rl(np.c_[x["t"], x["k"]][mloc])
            Xl = np.nan_to_num(zscore(rl(x["H"][layer][mloc])))
            rec[f"S_local_{lo}_{hi}"] = np.nanmean([crossfit(Xl, Zl, rng.random(mloc.sum()) < 0.5)[0] for _ in range(20)])
            bl = []
            for _ in range(n_boot):
                b = rng.integers(0, mloc.sum(), mloc.sum())
                bl.append(crossfit(Xl[b], Zl[b], (rng.random(mloc.sum()) < 0.5)[b])[0])
            rec[f"S_local_{lo}_{hi}_lo"], rec[f"S_local_{lo}_{hi}_hi"] = np.nanpercentile(bl, [2.5, 97.5])
        rec["frac_1d_load"] = shape(Xz, x["t"] + 1, rng)["frac_1d"]
        rec.update(rsa(Xw, x["t"], x["k"], T_BINS, K_BINS, rng))
        rows.append(rec)
        lattices[f"{cond}|{layer}"] = lattice(Xz, Z, x["t"], x["k"], rng)
    print(model_key, cond, seed_label, "done", flush=True)
    return rows, behaviour, (model_key, seed_label, lattices)


def available(model_key, cond, seed):
    tag = model_spec(model_key)["model_tag"]
    return all((states_dir(tag, cond, None if cond == "raw" else seed) / f"{d}_predictions.csv").exists() for d in DOMAINS)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("n_boot", nargs="?", type=int, default=200)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--allow_missing", action="store_true", help="analyse what exists (interim runs only)")
    args = ap.parse_args()
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    jobs, missing = [], []
    for mk in args.models:
        for cond in CONDITIONS:
            for seed in ([SEEDS[0]] if cond == "raw" else SEEDS):
                (jobs if available(mk, cond, seed) else missing).append((mk, cond, seed, args.n_boot, None))
    if missing and not args.allow_missing:
        raise SystemExit(f"{len(missing)} cells missing, e.g. {missing[:3]}; use --allow_missing for an interim run")
    with ProcessPoolExecutor(args.jobs, mp_context=multiprocessing.get_context("spawn")) as ex:
        results = list(ex.map(cell, jobs, chunksize=1))
    write_csv(ANALYSIS / "geometry_layers.csv", [r for res in results for r in res[0]])
    write_csv(ANALYSIS / "behaviour.csv", [r for res in results for r in res[1]])
    merged = {}
    for _, _, (mk, seed, lat) in results:
        for s in ([*SEEDS] if seed == "raw" else [seed]):  # the raw lattice is shared by both seeds' files
            merged.setdefault((mk, s), {}).update(lat)
    for (mk, s), lat in merged.items():
        np.savez_compressed(ANALYSIS / f"lattice_{mk}_seed{s}.npz", **lat)
    print(f"{len(jobs)} cells analysed, {len(missing)} missing", flush=True)


if __name__ == "__main__":
    main()
