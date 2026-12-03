#!/usr/bin/env python3
"""Probe ceiling: how well a linear readout of the prompt-final state decodes the target count, per layer.

Decides whether representation fine-tuning confined to the selection band (depth ~.5-.75) can plausibly reach the
LoRA adapters' Load accuracy: an edit at the prompt-final token cannot use target information that a linear probe of
that state does not find. The bound is soft (downstream layers still attend to the unedited image tokens), see README.

Only the 500-image test caches exist, so probes are cross-validated inside them: 5 folds by image id, shared by Clean,
Load and Fixed-total (the three sets reuse each image's target squares, so a probe never trains on the squares it is
tested on). Per model x condition x layer:

  ridge     RidgeCV (leave-one-out alpha) on fold-z-scored states, then a linear recalibration fitted on inner 5-fold
            held-out predictions of the training fold (ridge shrinks toward the mean, which would understate exact accuracy);
            answer = round, clipped to the target range 1-20.
  logit     multinomial logistic regression on the training fold's top-128 PCs, C chosen by inner 3-fold CV.
  readouts  load->load (the ceiling), clean->load (a clean-trained readout under clutter: the probe analogue of the
            0% adapter), clean->clean (reference), load->fixed_total (ridge only).
  metrics   accuracy, MAE, signed error, S_probe (S_beh's regression, prediction ~ t + k + colour, on load) with
            bootstrap 95% CIs over images; null = ridge load->load with t permuted within the training folds.

Usage: python scripts/distractor_load/analyze_probe_ceiling.py [n_boot]
"""
import multiprocessing
import os
import sys
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.linear_model import LogisticRegressionCV, Ridge, RidgeCV  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from genloss.distractor_load import ANALYSIS, CONDITIONS, CONTRACT, load_cell, write_csv  # noqa: E402
from genloss.geometry import ratio, residualizer, zscore  # noqa: E402

OUT = ANALYSIS / "probe_ceiling"
N_FOLD = 5
ALPHAS = np.logspace(-2, 6, 33)
T_MIN, T_MAX = 1, 20


def folds(n, rng):
    f = np.arange(n) % N_FOLD
    rng.shuffle(f)
    return f


def ridge_fit(X, y):
    m = RidgeCV(alphas=ALPHAS).fit(X, y)
    inner = np.empty(len(y))  # held-out predictions inside the training fold, at the selected alpha
    for j in range(N_FOLD):
        tr = np.arange(len(y)) % N_FOLD != j
        inner[~tr] = Ridge(alpha=m.alpha_).fit(X[tr], y[tr]).predict(X[~tr])
    a, b = np.polyfit(inner, y, 1)  # recalibration: undo ridge's shrinkage toward the mean
    return lambda Xt: a * m.predict(Xt) + b


def logit_fit(X, y):
    pca = PCA(min(128, X.shape[0] - 1), random_state=0).fit(X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", FutureWarning)
        m = LogisticRegressionCV(Cs=np.logspace(-4, 1, 6), cv=3, max_iter=300).fit(pca.transform(X), y)
    return lambda Xt: m.predict(pca.transform(Xt)).astype(float)


def oof(fit, Xtr, ytr, Xte, f):
    """Out-of-fold predictions: for each fold, fit on the other folds of the training set, predict this fold."""
    pred = np.empty(len(Xte))
    for j in range(N_FOLD):
        tr, te = f != j, f == j
        Xa = zscore(Xtr[tr])
        Xb = zscore(Xte[te], Xtr[tr])
        pred[te] = fit(np.nan_to_num(Xa), ytr[tr])(np.nan_to_num(Xb))
    return pred


def metrics(pred, x, rng, n_boot, prefix):
    ans = np.clip(np.rint(pred), T_MIN, T_MAX)
    t = x["t"]
    rec = {f"{prefix}_accuracy": float(np.mean(ans == t)), f"{prefix}_mae": float(np.mean(np.abs(ans - t))),
           f"{prefix}_signed_error": float(np.mean(ans - t))}
    bs = [np.mean((ans == t)[rng.integers(0, len(t), len(t))]) for _ in range(n_boot)]
    rec[f"{prefix}_accuracy_lo"], rec[f"{prefix}_accuracy_hi"] = np.percentile(bs, [2.5, 97.5])
    if x["k"].max() > 0 and len(np.unique(x["t"] + x["k"])) > 2:  # load: S_probe as S_beh, on the raw prediction
        res = residualizer(x["colour"])
        Z, y = res(np.c_[t, x["k"]]), res(pred[:, None])[:, 0]
        rec[f"{prefix}_S"], rec[f"{prefix}_gain"], _ = ratio(y, Z)
        bs = []
        for _ in range(n_boot):
            b = rng.integers(0, len(t), len(t))
            bs.append(ratio(y[b], Z[b])[0])
        rec[f"{prefix}_S_lo"], rec[f"{prefix}_S_hi"] = np.percentile(bs, [2.5, 97.5])
    return rec


def layer_row(args):
    model_key, cond, layer, H, labels, n_boot = args
    rng = np.random.default_rng(zlib.crc32(f"{model_key}|{cond}|{layer}".encode()))
    f = folds(len(labels["load"]["t"]), np.random.default_rng(1729))  # same folds for every cell and domain
    L, C, F = (dict(labels[d], H=H[d]) for d in ("load", "clean", "fixed_total"))
    rec = dict(model=model_key, condition=cond, layer=layer)
    rec.update(metrics(oof(ridge_fit, L["H"], L["t"], L["H"], f), L, rng, n_boot, "ridge_load"))
    rec.update(metrics(oof(logit_fit, L["H"], L["t"], L["H"], f), L, rng, n_boot, "logit_load"))
    rec.update(metrics(oof(ridge_fit, C["H"], C["t"], L["H"], f), L, rng, n_boot, "ridge_clean2load"))
    rec.update(metrics(oof(logit_fit, C["H"], C["t"], L["H"], f), L, rng, n_boot, "logit_clean2load"))
    rec.update(metrics(oof(ridge_fit, C["H"], C["t"], C["H"], f), C, rng, n_boot, "ridge_clean"))
    rec.update(metrics(oof(ridge_fit, L["H"], L["t"], F["H"], f), F, rng, n_boot, "ridge_load2fixed"))
    perm = L["t"].copy()
    for j in range(N_FOLD):  # permute labels within folds so every training set sees shuffled labels
        perm[f == j] = rng.permutation(perm[f == j])
    rec["null_ridge_load_accuracy"] = float(np.mean(np.clip(np.rint(oof(ridge_fit, L["H"], perm, L["H"], f)),
                                                            T_MIN, T_MAX) == L["t"]))
    return rec


def main():
    n_boot = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    OUT.mkdir(parents=True, exist_ok=True)
    jobs, behaviour = [], []
    for m in CONTRACT["models"]:
        for cond in CONDITIONS:
            D = {d: load_cell(m["model_tag"], cond, d) for d in ("load", "clean", "fixed_total")}
            assert all(np.array_equal(D["load"]["t"], D[d]["t"]) for d in D), "test sets must share ids and targets"
            labels = {d: {k: v for k, v in x.items() if k in ("t", "k", "colour")} for d, x in D.items()}
            for d, x in D.items():  # generated-answer reference, same metric code
                ok = ~np.isnan(x["ans"])
                behaviour.append(dict(model=m["key"], condition=cond, domain=d,
                                      accuracy=float(np.mean(x["ans"][ok] == x["t"][ok]))))
            for layer in D["load"]["keys"]:
                jobs.append((m["key"], cond, layer, {d: D[d]["H"][layer] for d in D}, labels, n_boot))
            print(m["key"], cond, "loaded", flush=True)
    with ProcessPoolExecutor(min(48, os.cpu_count()), mp_context=multiprocessing.get_context("spawn")) as ex:
        rows = list(ex.map(layer_row, jobs, chunksize=1))
    write_csv(OUT / "probe_layers.csv", rows)
    write_csv(OUT / "generated_reference.csv", behaviour)


if __name__ == "__main__":
    main()
