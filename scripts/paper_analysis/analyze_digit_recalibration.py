#!/usr/bin/env python3
"""Can the frozen head's first-digit decision be repaired by recalibrating only the ten digit logits?

The first answer token is argmax over the vocabulary of lm_head(final_norm state); for these prompts it is always a
digit. This script recomputes the ten digit logits from the cached state and compares first-digit accuracy under
(i) the model's own argmax, (ii) a per-digit bias fitted on labelled images, and (iii) a multinomial map over the ten
logits. Fits use either target-domain images (k-shot, evaluated on held-out images) or the training domain d0
(evaluated on all target-domain images) to test whether the needed correction depends on distractor load.

Usage: python scripts/paper_analysis/analyze_digit_recalibration.py [output.csv]
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).parent))
from analyze_count_probes import OUT_DIR, labels, load  # noqa: E402
from analyze_readout_subspace import DIGIT_IDS, unembedding  # noqa: E402

CONDS = ["raw", "canonical/d0/full_r16", "canonical/d1/full_r16", "canonical/d2/full_r16", "extension/balanced_mixed"]
SHOTS = [20, 50, 100, 200]
REPEATS = 20
RNG = np.random.default_rng(1729)


def first_digit(n):
    return int(str(int(n))[0])


def fit_bias(Z, y, l2=1e-3):
    """Ten additive biases maximizing the softmax likelihood of the correct first digit (the minimal readout fix)."""
    onehot = np.eye(10)[y]

    def loss(b):
        s = Z + b
        s = s - s.max(1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(1, keepdims=True)
        nll = -np.mean(np.log(p[np.arange(len(y)), y] + 1e-300)) + l2 * b @ b
        return nll, (p - onehot).mean(0) + 2 * l2 * b

    return minimize(loss, np.zeros(10), jac=True, method="L-BFGS-B").x


def fit_map(Z, y):
    sd = Z.std(0) + 1e-9
    clf = LogisticRegression(C=1.0, max_iter=2000).fit(Z / sd, y)
    return lambda X: clf.predict(X / sd)


def acc_bias(b, Z, y):
    return float(np.mean((Z + b).argmax(1) == y))


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT_DIR / "digit_recalibration.csv"
    rows = []
    for model in ("2B", "8B"):
        Wd = unembedding(model)[DIGIT_IDS].double().numpy()
        for cond in CONDS:
            data = {}
            for dom in ("d0", "d1", "d2"):
                ids, H = load(model, cond, dom, ["final_norm"])
                L = labels(dom)
                Z = H["final_norm"] @ Wd.T
                y = np.array([first_digit(L[i]["target"]) for i in ids])
                data[dom] = (Z - Z.mean(1, keepdims=True), y)  # per-image centering leaves the argmax unchanged
            Z0, y0 = data["d0"]
            b0, m0 = fit_bias(Z0, y0), fit_map(Z0, y0)
            for dom in ("d1", "d2"):
                Z, y = data[dom]
                rec = dict(model=model, condition=cond, test_domain=dom,
                           argmax=acc_bias(np.zeros(10), Z, y),
                           bias_fit_on_d0=acc_bias(b0, Z, y),
                           map_fit_on_d0=float(np.mean(m0(Z) == y)))
                for k in SHOTS:
                    bias_accs, map_accs = [], []
                    for _ in range(REPEATS):
                        perm = RNG.permutation(len(y))
                        tr, te = perm[:k], perm[k:]
                        bias_accs.append(acc_bias(fit_bias(Z[tr], y[tr]), Z[te], y[te]))
                        if len(np.unique(y[tr])) > 1:
                            map_accs.append(float(np.mean(fit_map(Z[tr], y[tr])(Z[te]) == y[te])))
                    rec[f"bias_{k}shot"] = float(np.mean(bias_accs))
                    rec[f"bias_{k}shot_sd"] = float(np.std(bias_accs))
                    rec[f"map_{k}shot"] = float(np.mean(map_accs))
                rows.append(rec)
                print(model, cond, dom, {k: round(v, 3) for k, v in rec.items() if isinstance(v, float) and not k.endswith("_sd")}, flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
