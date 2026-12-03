#!/usr/bin/env python3
"""Information fates (v2; method of scripts/distractor_load/analyze_fates.py): is the target count t and the distractor
count k erased, rerouted or rescaled by fine-tuning?

Per model x condition x seed x layer, on the d1 test cache (prompt-final token, target colour partialled):
  R2_t, R2_k        decodable: out-of-fold R^2 of a ridge probe (RidgeCV, fold-z-scored states, 5 folds by image id).
  share_t, share_k  cross-fitted variance share of the linear t- and k-code in the state, raw units (and _z: z-scored).
  slope_t, slope_k  used: answer ~ t + k + colour on the same images, with bootstrap CIs.
Conditions raw, p000, d1_p025, d2_p025, d1_p100, d2_p100 (contract). Summary sites: the final norm and the RQ4 edit site
at relative depth .75 (cache key block_<l+1> for 0-based decoder layer l = round(.75 n) - 1, the block whose output the
edit changes). v1 measured the block before the edit site and its join of the edit effects matched no rows; both are
fixed here. Fate labels follow the v1 contract's descriptive rules relative to the raw model at the same site.

Usage: python scripts/distractor_load_v2/analyze_fates.py [n_boot] [--models ...]
"""
import argparse
import csv
import multiprocessing
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from genloss.distractor_load_v2 import ANALYSIS, MODELS, RESULTS, SEEDS, edit_layers, load_cell, model_spec, write_csv  # noqa: E402
from genloss.geometry import betas, residualizer, zscore  # noqa: E402

OUT = ANALYSIS / "fates"
CONDS = ("raw", "p000", "d1_p025", "d2_p025", "d1_p100", "d2_p100")
N_FOLD = 5
ALPHAS = np.logspace(-2, 6, 33)


def edit_site(model_key):
    layer = edit_layers(model_spec(model_key)["n_layers"], [0.75])[0]
    return layer, f"block_{layer + 1:02d}"


def folds(n):
    f = np.arange(n) % N_FOLD
    np.random.default_rng(1729).shuffle(f)
    return f


def oof_ridge(X, y, f):
    pred = np.empty(len(y))
    for j in range(N_FOLD):
        tr, te = f != j, f == j
        pred[te] = RidgeCV(alphas=ALPHAS).fit(np.nan_to_num(zscore(X[tr])), y[tr]).predict(np.nan_to_num(zscore(X[te], X[tr])))
    return pred


def r2(pred, y):
    return 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)


def shares(X, Z, rng, n_split=20):
    var_t, var_k, total = Z[:, 0].var(), Z[:, 1].var(), X.var(0).sum()
    out = []
    for _ in range(n_split):
        half = rng.random(len(X)) < 0.5
        A, B = betas(X[half], Z[half]), betas(X[~half], Z[~half])
        out.append((var_t * (A[0] @ B[0]) / total, var_k * (A[1] @ B[1]) / total))
    return np.mean(out, 0)


def layer_row(job):
    model_key, cond, seed, layer, H, t, k, colour, n_boot, sites = job
    rng = np.random.default_rng(zlib.crc32(f"{model_key}|{cond}|{seed}|{layer}".encode()))
    res = residualizer(colour)
    X = res(H)
    Z = res(np.c_[t, k])
    f = folds(len(t))
    pt, pk = oof_ridge(X, t, f), oof_ridge(X, k, f)
    rec = dict(model=model_key, condition=cond, seed=seed, layer=layer, R2_t=r2(pt, t), R2_k=r2(pk, k))
    rec["share_t"], rec["share_k"] = shares(X, Z, rng)
    rec["share_t_z"], rec["share_k_z"] = shares(np.nan_to_num(zscore(X)), Z, rng)
    if layer in sites:
        bs = []
        for _ in range(n_boot):
            b = rng.integers(0, len(t), len(t))
            bs.append((r2(pt[b], t[b]), r2(pk[b], k[b])))
        rec["R2_t_lo"], rec["R2_k_lo"] = np.percentile(bs, 2.5, axis=0)
        rec["R2_t_hi"], rec["R2_k_hi"] = np.percentile(bs, 97.5, axis=0)
        bs = []
        for _ in range(n_boot):
            b = rng.integers(0, len(t), len(t))
            bs.append(shares(X[b], Z[b], rng, 4))
        rec["share_t_lo"], rec["share_k_lo"] = np.percentile(bs, 2.5, axis=0)
        rec["share_t_hi"], rec["share_k_hi"] = np.percentile(bs, 97.5, axis=0)
    return rec


def slopes(x, n_boot, rng):
    ok = ~np.isnan(x["ans"])
    res = residualizer(x["colour"][ok])
    Z, y = res(np.c_[x["t"], x["k"]][ok]), res(x["ans"][ok][:, None])[:, 0]
    b = np.linalg.lstsq(Z, y, rcond=None)[0]
    bs = [np.linalg.lstsq(Z[i], y[i], rcond=None)[0] for i in (rng.integers(0, len(y), len(y)) for _ in range(n_boot))]
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    return dict(slope_t=b[0], slope_t_lo=lo[0], slope_t_hi=hi[0], slope_k=b[1], slope_k_lo=lo[1], slope_k_hi=hi[1],
                accuracy=float(np.mean(x["ans"] == x["t"])))


def label(row, raw):
    out = {}
    for info in ("t", "k"):
        kept = row[f"R2_{info}"] >= 0.5 * raw[f"R2_{info}"]
        lo, hi = row[f"slope_{info}_lo"], row[f"slope_{info}_hi"]
        used = (lo > 0 or hi < 0) and (info == "t" or abs(row["slope_k"]) > 0.05)
        ratio = row[f"share_{info}"] / raw[f"share_{info}"]
        scale = "up" if ratio > 2 else "down" if ratio < 0.5 else ""
        out[f"fate_{info}"] = ("erased" if not kept else "used" if used else "not used") + (f", rescaled {scale}" if scale else "")
        out[f"share_ratio_{info}"] = ratio
    return out


def edits():
    """(model, seed, condition) -> edit Delta S_beh [lo, hi] at the depth-.75 edit site (remove in p000, add in *_p100)."""
    rows = {}
    for mk in MODELS:
        layer, _ = edit_site(mk)
        for seed in SEEDS:
            path = RESULTS / model_spec(mk)["model_tag"] / f"interventions/seed_{seed}/d1.csv"
            if not path.exists():
                continue
            for r in csv.DictReader(open(path)):
                if r["mode"] in ("remove", "add") and int(r["layer"]) == layer:
                    rows[(mk, seed, r["condition"])] = (float(r["dS_beh"]), float(r["dS_beh_lo"]), float(r["dS_beh_hi"]))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("n_boot", nargs="?", type=int, default=200)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--jobs", type=int, default=24)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs, behav = [], {}
    for mk in args.models:
        sites = (edit_site(mk)[1], "final_norm")
        for seed in SEEDS:
            for cond in CONDS:
                x = load_cell(model_spec(mk)["model_tag"], cond, "d1", None if cond == "raw" else seed)
                behav[(mk, seed, cond)] = slopes(x, args.n_boot, np.random.default_rng(zlib.crc32(f"{mk}|{seed}|{cond}".encode())))
                for layer in x["keys"]:
                    jobs.append((mk, cond, seed, layer, x["H"][layer], x["t"], x["k"], x["colour"], args.n_boot, sites))
            print(mk, seed, "loaded", flush=True)
    with ProcessPoolExecutor(args.jobs, mp_context=multiprocessing.get_context("spawn")) as ex:
        rows = list(ex.map(layer_row, jobs, chunksize=1))
    write_csv(OUT / "fates_layers.csv", rows)
    ed = edits()
    summary = []
    for mk in args.models:
        for site in (edit_site(mk)[1], "final_norm"):
            for seed in SEEDS:
                at = {r["condition"]: r for r in rows if r["model"] == mk and r["seed"] == seed and r["layer"] == site}
                raw = dict(at["raw"], **behav[(mk, seed, "raw")])
                for cond, r in at.items():
                    rec = dict(r, site="edit_site" if site != "final_norm" else "final_norm", **behav[(mk, seed, cond)])
                    rec.update(label(rec, raw))
                    if (mk, seed, cond) in ed:
                        rec["edit_dS_beh"], rec["edit_dS_beh_lo"], rec["edit_dS_beh_hi"] = ed[(mk, seed, cond)]
                    summary.append(rec)
    write_csv(OUT / "fates_summary.csv", summary)
    for r in summary:
        print(r["model"], r["seed"], r["condition"], r["layer"], f"R2 t {r['R2_t']:.2f} k {r['R2_k']:.2f} | share t {r['share_t']:.4f} "
              f"k {r['share_k']:.4f} | slope t {r['slope_t']:.2f} k {r['slope_k']:.2f} | {r['fate_t']} / {r['fate_k']}")


if __name__ == "__main__":
    main()
