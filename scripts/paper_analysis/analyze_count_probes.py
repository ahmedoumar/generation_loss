#!/usr/bin/env python3
"""Cross-validated linear decoding of target, distractor and total counts from cached final-token states.

Reads the representation-similarity caches and writes one row per model/condition/test domain/layer.
Usage: python scripts/paper_analysis/analyze_count_probes.py [output.csv]
"""
import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from safetensors import safe_open
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ALPHAS = np.logspace(0, 6, 13)
CONDS = ["raw", "canonical/d0/full_r16", "canonical/d1/full_r16", "canonical/d2/full_r16", "extension/balanced_mixed"]

ROOT = Path(__file__).resolve().parents[2]
SIM = ROOT / "results/canonical_representation_similarity_v1"
TAGS = {"2B": "Qwen3-VL-2B-Instruct", "8B": "Qwen3-VL-8B-Instruct"}
OUT_DIR = SIM / "count_probes"
DATA = {"d0": "color_count_0distractor_1800", "d1": "color_count_1distractor_1800", "d2": "three_color_reference_1800"}


def labels(domain):
    meta = {}
    for line in open(ROOT / "data" / DATA[domain] / "metadata.jsonl"):
        m = json.loads(line)
        tgt = m.get("target_count", m["count"])
        total = sum(m["color_counts"].values())
        meta[m["id"]] = {"target": tgt, "distractor": total - tgt, "total": total}
    return meta


def cache_path(model, condition, domain):
    return SIM / TAGS[model] / condition / f"{domain}"


def load(model, condition, domain, keys=None):
    base = cache_path(model, condition, domain)
    info = json.load(open(str(base) + ".json"))
    out = {}
    with safe_open(str(base) + ".safetensors", framework="pt", device="cpu") as f:
        for k in keys or f.keys():
            out[k] = f.get_tensor(k).float().numpy().astype(np.float64)
    return info["ids"], out


def layer_keys(model, condition="raw", domain="d0"):
    info = json.load(open(str(cache_path(model, condition, domain)) + ".json"))
    ks = [k for k in info["keys"] if k != "input"]
    return sorted(ks, key=lambda k: (k == "final_norm", int(k.split("_")[1]) if k.startswith("block") else 0))


class DualRidge:
    """Ridge with intercept on standardized features; alpha per target by exact LOO (same rule as RidgeCV)."""

    def fit(self, X, Y):
        self.sc = StandardScaler().fit(X)
        Z = self.sc.transform(X)
        Z = np.nan_to_num(Z)
        self.Z = Z
        Y = np.atleast_2d(Y.T).T
        self.mu = Y.mean(0)
        Yc = Y - self.mu
        s, U = np.linalg.eigh(Z @ Z.T)
        s = np.clip(s, 0, None)
        UtY = U.T @ Yc
        best = np.full(Y.shape[1], np.inf)
        self.A = np.zeros_like(Yc)
        for a in ALPHAS:
            w = 1.0 / (s + a)
            A = U @ (w[:, None] * UtY)
            # hat diag of centered problem plus 1/n for the intercept
            h = (U ** 2) @ (s * w) + 1.0 / len(Z)
            loo = ((a * A) / (1 - h)[:, None]) ** 2
            mse = loo.mean(0)
            better = mse < best
            best[better] = mse[better]
            self.A[:, better] = A[:, better]
        return self

    def predict(self, X):
        Zt = np.nan_to_num(self.sc.transform(X))
        return Zt @ (self.Z.T @ self.A) + self.mu


def cv_predict(X, Y, strat, seed=0):
    Y = np.atleast_2d(Y.T).T
    pred = np.zeros_like(Y)
    for tr, te in StratifiedKFold(10, shuffle=True, random_state=seed).split(X, strat):
        pred[te] = DualRidge().fit(X[tr], Y[tr]).predict(X[te])
    return pred


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT_DIR / "probes.csv"
    rows = []
    rng = np.random.default_rng(1729)
    for model in ["2B", "8B"]:
        keys = layer_keys(model)
        raw_d0 = None
        for cond in CONDS:
            fitted_d0 = {}
            for dom in ["d0", "d1", "d2"]:
                ids, H = load(model, cond, dom, keys)
                L = labels(dom)
                tgt = np.array([L[i]["target"] for i in ids], float)
                dis = np.array([L[i]["distractor"] for i in ids], float)
                tot = tgt + dis
                for k in keys:
                    X = H[k]
                    rec = dict(model=model, condition=cond, test_domain=dom, layer=k)
                    # within-domain decoding
                    ys = rng.permutation(tgt)
                    Y = np.c_[tgt, dis, tot, ys]
                    P = cv_predict(X, Y, tgt.astype(int))
                    for j, name in enumerate(["target", "distractor", "total", "target_shuffled"]):
                        if Y[:, j].std() > 0:
                            rec[f"r2_{name}"] = r2(Y[:, j], P[:, j])
                    rec["acc_target"] = np.mean(np.clip(np.rint(P[:, 0]), 1, 20) == tgt)
                    rec["mae_target"] = np.mean(np.abs(P[:, 0] - tgt))
                    # readout fitted on d0 states of the same model, applied here
                    if dom == "d0":
                        fitted_d0[k] = DualRidge().fit(X, tgt)
                    else:
                        p = fitted_d0[k].predict(X)[:, 0]
                        b = np.linalg.lstsq(np.c_[np.ones_like(tgt), tgt, dis], p, rcond=None)[0]
                        rec.update(d0probe_acc=np.mean(np.clip(np.rint(p), 1, 20) == tgt),
                                   d0probe_signed_err=np.mean(p - tgt),
                                   d0probe_coef_target=b[1], d0probe_coef_distractor=b[2])
                    rows.append(rec)
                print(model, cond, dom, "done", flush=True)

    fields = sorted({k for r in rows for k in r}, key=lambda f: (f not in ("model", "condition", "test_domain", "layer"), f))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
