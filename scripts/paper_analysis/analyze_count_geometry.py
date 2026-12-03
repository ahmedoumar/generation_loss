#!/usr/bin/env python3
"""How training-time and test-time distractors shape the geometry of the count code (RQ1, RQ2).

Unit: prompt-final token state per model x training condition x test domain x layer, on the cached held-out
images. Target colour (and intercept) is partialled out of states and counts before every measurement.

Encoding model h = b_t * target + b_k * distractor (+ colour). Target and distractor counts are independent by
design (r ~ 0), so the two axes are separately identifiable without a fixed-total test set.

  S_within  (b_k . b_t) / |b_t|^2 in the test domain's own (z-scored) coordinates: how far one distractor moves
            the state along the target axis, in target units. 1 = the state codes total count, 0 = orthogonal.
            Inner products are cross-fitted between disjoint image halves so noise does not inflate norms.
  cos_tk    cross-fitted cosine between b_t and b_k (z-scored); cos_tk_white the same after whitening by the
            shrunk residual covariance in the top-64 PCs (guards against outlier dimensions).
  S_ruler   project states onto the unit target axis this model uses on distractor-free d0 images (fit on d0,
            scaled with d0 statistics), regress the projection on target and distractor: coef_k / coef_t.
            This is the axis a readout calibrated on the source domain reads; it is fit on other images.
  S_beh     the same ratio for the model's own generated answer.
  snr_t/k   whitened axis length per unit count (linear discriminability), cross-fitted.

Target-curve shape (every domain, including d0): split-half centroids per target count give an unbiased Gram
matrix; frac_1d is the share of between-count variance on its leading axis (1 = straight line, any spacing),
rho_lin / rho_log correlate the leading coordinate with t and log t.

Uncertainty: percentile bootstrap over images (split halves drawn by image within each resample); null: k permuted.

Usage: python scripts/paper_analysis/analyze_count_geometry.py [n_boot]
"""
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np  # noqa: E402
from sklearn.covariance import LedoitWolf  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from analyze_count_probes import OUT_DIR as PROBE_DIR, ROOT, SIM, TAGS, labels, layer_keys, load  # noqa: E402

OUT_DIR = SIM / "count_geometry"
CONDITIONS = ["raw", "canonical/d0/full_r16", "canonical/d1/full_r16", "canonical/d2/full_r16",
              "extension/balanced_mixed", "extension/curriculum_easy_to_hard", "extension/curriculum_hard_to_easy"]
N_PC = 64
COLOURS = ("red", "blue", "black")


def answers(model, condition):
    """Generated test answers keyed by (domain, id); same sources as analyze_readout_subspace.answers."""
    if condition == "raw":
        p = ROOT / "results/canonical_lora_v1" / TAGS[model] / "raw/seed_42/predictions.csv"
    elif condition.startswith("extension/"):
        p = ROOT / "results/canonical_lora_extension_v1/training" / TAGS[model] / condition.split("/")[1] / "seed_42/predictions.csv"
    else:
        _, src, method = condition.split("/")
        p = ROOT / "results/canonical_lora_v1" / TAGS[model] / src / method / "seed_42/predictions.csv"
    out = {}
    for r in csv.DictReader(open(p)):
        if r.get("split", "test") != "test":
            continue
        dom = r.get("domain") or {"0": "d0", "1": "d1", "2": "d2"}[r["test_distractor_groups"]]
        out[(dom, r["id"])] = float(r["predicted_answer"])
    return out


def colour_of(domain):
    path = {"d0": "color_count_0distractor_1800", "d1": "color_count_1distractor_1800", "d2": "three_color_reference_1800"}
    import json
    return {m["id"]: m["target_color"] for m in map(json.loads, open(ROOT / "data" / path[domain] / "metadata.jsonl"))}


def residualizer(colour):
    """Projector removing intercept + target-colour means (Frisch-Waugh)."""
    C = np.stack([colour == c for c in COLOURS], 1).astype(float)
    return lambda A: A - C @ np.linalg.lstsq(C, A, rcond=None)[0]


def zscore(X, ref=None):
    ref = X if ref is None else ref
    mu, sd = ref.mean(0), ref.std(0)
    sd[sd < 1e-8] = np.inf
    return (X - mu) / sd


def betas(X, Z):
    """OLS coefficients of residualized states on residualized [t, k] (2 x D)."""
    return np.linalg.solve(Z.T @ Z, Z.T @ X)


def crossfit(X, Z, half):
    """Cross-fitted S, cosine and squared norms from two disjoint halves."""
    A, B = betas(X[half], Z[half]), betas(X[~half], Z[~half])
    tt = A[0] @ B[0]
    kk = A[1] @ B[1]
    tk = 0.5 * (A[0] @ B[1] + A[1] @ B[0])
    S = tk / tt if tt > 0 else np.nan
    cos = tk / np.sqrt(tt * kk) if tt > 0 and kk > 0 else np.nan
    return S, cos, tt, kk


def ratio(y, Z):
    b = np.linalg.lstsq(Z, y, rcond=None)[0]
    return b[1] / b[0], b[0], b[1]


def shape(X, t, rng):
    """Split-half centroid geometry of the target curve (X already residualized and z-scored)."""
    levels = np.unique(t)
    ca, cb = [], []
    for v in levels:
        idx = rng.permutation(np.flatnonzero(t == v))
        h = len(idx) // 2
        ca.append(X[idx[:h]].mean(0))
        cb.append(X[idx[h:]].mean(0))
    ca, cb = np.array(ca), np.array(cb)
    ca -= ca.mean(0)
    cb -= cb.mean(0)
    G = 0.5 * (ca @ cb.T + cb @ ca.T)
    w, V = np.linalg.eigh(G)
    w, V = w[::-1], V[:, ::-1]
    pos = np.clip(w, 0, None)
    coord = V[:, 0] * np.sign(np.corrcoef(V[:, 0], levels)[0, 1])
    return dict(frac_1d=pos[0] / pos.sum(), frac_2d=pos[:2].sum() / pos.sum(),
                rho_lin=np.corrcoef(coord, levels)[0, 1], rho_log=np.corrcoef(coord, np.log(levels))[0, 1])


def whiten(X, Z):
    """Top-PC projection whitened by the Ledoit-Wolf residual covariance after removing the count effects."""
    U, s, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
    P = X @ Vt[:N_PC].T
    R = P - Z @ betas(P, Z)
    C = LedoitWolf().fit(R).covariance_
    w, V = np.linalg.eigh(C)
    return P @ V @ np.diag(w ** -0.5) @ V.T


def cell(model, cond, n_boot):
    rng = np.random.default_rng(1729)
    keys = layer_keys(model)
    A = answers(model, cond)
    data = {}
    for dom in ("d0", "d1", "d2"):
        ids, H = load(model, cond, dom, keys)
        L, col = labels(dom), colour_of(dom)
        t = np.array([L[i]["target"] for i in ids], float)
        k = np.array([L[i]["distractor"] for i in ids], float)
        colour = np.array([col[i] for i in ids])
        data[dom] = (ids, H, t, k, colour, np.array([A[(dom, i)] for i in ids]))
    rows = []
    for layer in keys:
        # d0 ruler: target axis on distractor-free images, in d0-scaled coordinates
        _, H0, t0, _, c0, _ = data["d0"]
        res0 = residualizer(c0)
        X0 = res0(H0[layer])
        X0z = zscore(X0)
        u = betas(X0z, res0(t0[:, None]))[0]
        u /= np.linalg.norm(u)
        for dom in ("d0", "d1", "d2"):
            ids, H, t, k, colour, ans = data[dom]
            res = residualizer(colour)
            Xr = res(H[layer])
            Xz = np.nan_to_num(zscore(Xr))
            rec = dict(model=model, condition=cond, test_domain=dom, layer=layer, n=len(ids),
                       answer_acc=float(np.mean(ans == t)))
            rec.update(shape(Xz, t, rng))
            if k.std() == 0:
                rows.append(rec)
                continue
            Z = res(np.c_[t, k])
            Xw = whiten(Xz, Z)
            # point estimates averaged over 20 random image splits
            pts = []
            for _ in range(20):
                half = rng.random(len(t)) < 0.5
                S, cos, tt, kk = crossfit(Xz, Z, half)
                _, cosw, ttw, kkw = crossfit(Xw, Z, half)
                pts.append((S, cos, cosw, np.sqrt(max(ttw, 0)), np.sqrt(max(kkw, 0))))
            rec.update(zip(["S_within", "cos_tk", "cos_tk_white", "snr_t", "snr_k"], np.nanmean(pts, 0)))
            Xd0 = np.nan_to_num((Xr - X0.mean(0)) / np.where(X0.std(0) < 1e-8, np.inf, X0.std(0)))
            proj = Xd0 @ u
            rec["S_ruler"], rec["ruler_coef_t"], rec["ruler_coef_k"] = ratio(res(proj[:, None])[:, 0], Z)
            rec["S_beh"], rec["beh_coef_t"], rec["beh_coef_k"] = ratio(res(ans[:, None])[:, 0], Z)
            # null: permute distractor labels
            Zp = res(np.c_[t, rng.permutation(k)])
            rec["S_within_null"] = crossfit(Xz, Zp, rng.random(len(t)) < 0.5)[0]
            rec["S_ruler_null"] = ratio(res(proj[:, None])[:, 0], Zp)[0]
            # bootstrap over images; halves are assigned per unique image so duplicates stay together
            bs = []
            for _ in range(n_boot):
                b = rng.integers(0, len(t), len(t))
                img_half = rng.random(len(t)) < 0.5
                half = img_half[b]
                Xb, Zb = Xz[b], Z[b]
                S_b, cos_b, _, _ = crossfit(Xb, Zb, half)
                bs.append((S_b, cos_b, ratio(res(proj[:, None])[b, 0], Zb)[0], ratio(res(ans[:, None])[b, 0], Zb)[0]))
            bs = np.array(bs)
            for j, name in enumerate(["S_within", "cos_tk", "S_ruler", "S_beh"]):
                rec[f"{name}_lo"], rec[f"{name}_hi"] = np.nanpercentile(bs[:, j], [2.5, 97.5])
            rows.append(rec)
    print(model, cond, "done", flush=True)
    return rows


def main():
    n_boot = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(m, c) for m in ("2B", "8B") for c in CONDITIONS]
    with ProcessPoolExecutor(len(jobs)) as ex:
        results = list(ex.map(cell, *zip(*jobs), [n_boot] * len(jobs)))
    rows = [r for res in results for r in res]
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT_DIR / "geometry.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
