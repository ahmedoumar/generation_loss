#!/usr/bin/env python3
"""Fig 5 redrawn as levels: S_beh after each edit, against the unedited adapter and the raw model.

The paper's fig5_edits plots the paired change in S_beh. This version plots the S_beh *level* so that a reader can
see where each edit lands relative to (i) the unedited adapter and (ii) the raw, never-fine-tuned model, and that no
edit drives S_beh below zero (it reduces distractor counting; it does not induce under-counting of distractors).

Everything is recomputed from per-image predictions (no new model runs):
  edited / random / shuffled-k / unedited   results/distractor_load_v1/<model>/interventions/load_predictions.csv
  raw model (same 500 Load images)          results/distractor_load_v1/<model>/states/raw/load_predictions.csv
S_beh = b_k / b_t from answer ~ target colour + t + k, exactly as in intervene.py.

Intervals: 95% percentile bootstrap over the 500 images (2,000 resamples) of each *level*. Level intervals are wider
than the paired intervals on the change used in the paper (tab:interventions); overlapping level intervals here do
not imply a non-significant change.

Caveats for the caption: edits were run at six blocks only (6, 10, 13, 16, 20, 24 of
28; no final-norm edit), one adapter seed per condition, and the raw-model answers come from a separate decoding run
of the same harness.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_figures as pf  # noqa: E402  (shared palette, rcParams, COND styles)

plt = pf.plt
ROOT = pf.ROOT
R = ROOT / "results/distractor_load_v1"
COLOURS = ("red", "blue", "black")
N_BOOT = 2000
META = {json.loads(line)["id"]: json.loads(line)
        for line in open(ROOT / "data/distractor_load_v1/load/metadata.jsonl")}


def num(v):
    return np.nan if v in ("", "None", "nan", None) else float(v)


def design(ids):
    t = np.array([META[i]["target_count"] for i in ids], float)
    k = np.array([META[i]["distractor_count"] for i in ids], float)
    c = np.array([META[i]["target_color"] for i in ids])
    return np.c_[np.stack([c == x for x in COLOURS], 1).astype(float), t, k]


def s_beh(X, y):
    ok = ~np.isnan(y)
    b = np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
    return b[4] / b[3]


def load_model(tag):
    P = list(csv.DictReader(open(R / tag / "interventions/load_predictions.csv")))
    runs = {}
    for r in P:
        runs.setdefault((r["condition"], r["mode"], int(r["layer"])), {})[r["id"]] = num(r["predicted"])
    ids = list(runs[("p000", "none", -1)])
    raw = {r["id"]: num(r["predicted_answer"]) for r in csv.DictReader(open(R / tag / "states/raw/load_predictions.csv"))}
    assert set(ids) == set(raw), "raw predictions must cover the same Load images"
    Y = {key: np.array([v[i] for i in ids]) for key, v in runs.items()}
    Y["raw"] = np.array([raw[i] for i in ids])
    return design(ids), Y


def summarise(X, Y, rng):
    """Point estimate and 95% bootstrap CI of S_beh for every run, on shared image resamples."""
    n = len(X)
    boots = [rng.integers(0, n, n) for _ in range(N_BOOT)]
    out = {}
    for key, y in Y.items():
        bs = np.array([s_beh(X[b], y[b]) for b in boots])
        out[key] = (s_beh(X, y), *np.percentile(bs, [2.5, 97.5]))
    return out, boots


def band(ax, lvl, color, ls, label, z=1):
    est, lo, hi = lvl
    ax.axhspan(lo, hi, color=color, alpha=0.13, lw=0, zorder=z)
    ax.axhline(est, color=color, ls=ls, lw=1.1, zorder=z + 1, label=label)


def main():
    rng = np.random.default_rng(0)
    models = list(pf.TAGS)
    fig, axes = plt.subplots(len(models), 2, figsize=(pf.DOUBLE, 2.15 * len(models)), sharey=True, squeeze=False)
    for i, model in enumerate(models):
        X, Y = load_model(pf.TAGS[model])
        L, _ = summarise(X, Y, rng)
        n_layers = 28
        layers = sorted({k[2] for k in Y if isinstance(k, tuple) and k[2] >= 0})
        for j, (cond, mode, verb) in enumerate((("p000", "remove", "remove from"), ("p100", "add", "add to"))):
            ax = axes[i, j]
            pf.style(ax)
            s = pf.COND[cond]
            ax.axhline(0, color=pf.MUTED, lw=0.6, zorder=0)
            band(ax, L["raw"], pf.INK2, pf.COND["raw"]["ls"], "raw model (no fine-tuning)")
            band(ax, L[(cond, "none", -1)], s["color"], "-", f"unedited {s['short']} adapter")
            x0 = np.array([(l + 1) / (n_layers + 1) for l in layers])
            for off, (tag, col, ls, mk, mfc, lab) in zip(
                    (0.0, -0.011, 0.011),
                    ((mode, s["color"], s["ls"], s["marker"], s["color"], f"edited ({mode} distractor component)"),
                     ("random", pf.INK2, "-", "^", pf.SURFACE, "control: random direction, same norm"),
                     (f"{mode}_shuffled", pf.MUTED, (0, (1, 1.2)), "v", pf.SURFACE, "control: same edit, k shuffled"))):
                est = np.array([L[(cond, tag, l)] for l in layers])
                ax.errorbar(x0 + off, est[:, 0], yerr=[est[:, 0] - est[:, 1], est[:, 2] - est[:, 0]], color=col,
                            ls=ls, marker=mk, ms=3.6, mfc=mfc, mec=col, capsize=1.8, elinewidth=0.8,
                            lw=1.4 if tag == mode else 1.0, zorder=4 if tag == mode else 3, label=lab)
            ax.set_title(f"{pf.MODELS[model]}: {verb} {s['short']} adapter", color=pf.INK, fontsize=7.5)
            ax.set_xticks(x0)
            ax.set_xticklabels([f"{x:.2f}" for x in x0])
            ax.set_xlim(0.15, 0.95)
            if j == 0:
                ax.set_ylabel("S_beh on Load (95% CI)")
    axes[0, 0].set_ylim(-0.06, 0.68)
    # legend: neutral grey for the shared encodings, plus both adapter colours
    h = [plt.Line2D([], [], color=pf.INK2, ls=pf.COND["raw"]["ls"], label="raw model (no fine-tuning)"),
         plt.Line2D([], [], color=pf.COND["p000"]["color"], label="unedited 0% adapter (line)"),
         plt.Line2D([], [], color=pf.COND["p000"]["color"], marker="o", ms=3.6, label="edited 0% adapter (remove)"),
         plt.Line2D([], [], color=pf.COND["p100"]["color"], label="unedited 100% adapter (line)"),
         plt.Line2D([], [], color=pf.COND["p100"]["color"], ls=pf.COND["p100"]["ls"], marker="D", ms=3.6,
                    label="edited 100% adapter (add)"),
         plt.Line2D([], [], color=pf.INK2, marker="^", ms=3.6, mfc=pf.SURFACE, label="control: random direction"),
         plt.Line2D([], [], color=pf.MUTED, ls=(0, (1, 1.2)), marker="v", ms=3.6, mfc=pf.SURFACE,
                    label="control: k shuffled across images")]
    fig.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07))
    fig.supxlabel("relative depth of the edited block", fontsize=7.5, color=pf.INK)
    fig.tight_layout()
    fig.savefig(pf.OUT / "fig5_edits_levels.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
