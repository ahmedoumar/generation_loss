#!/usr/bin/env python3
"""PDF figures for the count-geometry analysis (RQ1, RQ2): shortcut-index layer profiles and geometry vs behaviour."""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from analyze_count_geometry import OUT_DIR  # noqa: E402
from plot_count_probe_figures import COND, GRID, INK, INK2, SURFACE  # noqa: E402

OUT = OUT_DIR / "figures"
OUT.mkdir(parents=True, exist_ok=True)
SHORT = {"raw": "raw", "canonical/d0/full_r16": "d0", "canonical/d1/full_r16": "d1", "canonical/d2/full_r16": "d2",
         "extension/balanced_mixed": "mixed", "extension/curriculum_easy_to_hard": "easy→hard",
         "extension/curriculum_hard_to_easy": "hard→easy"}
EXTRA = {"easy→hard": dict(color="#8a8984", marker="v"), "hard→easy": dict(color="#8a8984", marker="<")}

plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def rows():
    out = []
    for r in csv.DictReader(open(OUT_DIR / "geometry.csv")):
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
        r["cond"] = SHORT[r["condition"]]
        out.append(r)
    return out


def depth(layers):
    idx = [int(l.split("_")[1]) if l.startswith("block") else None for l in layers]
    n = max(i for i in idx if i is not None)
    return np.array([(i if i is not None else n + 1) / (n + 1) for i in idx])


def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def profiles(R, metric, fname, ylabel, ref=(0, 1)):
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.4), sharex=True, sharey=True)
    for i, dom in enumerate(("d1", "d2")):
        for j, model in enumerate(("2B", "8B")):
            ax = axes[i, j]
            style(ax)
            for y in ref:
                ax.axhline(y, color=INK2, lw=0.8, ls=":")
            for c in ("raw", "d0", "d1", "d2", "mixed"):
                sub = [r for r in R if r["model"] == model and r["test_domain"] == dom and r["cond"] == c]
                x = depth([r["layer"] for r in sub])
                y = np.array([r[metric] for r in sub])
                st = COND[c]
                if f"{metric}_lo" in sub[0]:
                    ax.fill_between(x, [r[f"{metric}_lo"] for r in sub], [r[f"{metric}_hi"] for r in sub],
                                    color=st["color"], alpha=0.15, lw=0)
                ax.plot(x, y, color=st["color"], ls=st["ls"], lw=1.6, label=st["label"])
            ax.set_title(f"{model} · test {dom}", color=INK, fontsize=8.5)
            if i == 1:
                ax.set_xlabel("relative depth (final norm = 1)")
            if j == 0:
                ax.set_ylabel(ylabel)
    axes[0, 0].legend(frameon=False, fontsize=7, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / fname)
    plt.close(fig)


def geometry_vs_behaviour(R):
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0), sharey=True)
    for ax, model in zip(axes, ("2B", "8B")):
        style(ax)
        sub = [r for r in R if r["model"] == model and r["layer"] == "final_norm" and r["test_domain"] != "d0"]
        for r in sub:
            st = COND.get(r["cond"], EXTRA.get(r["cond"]))
            ax.plot(r["S_within"], r["S_beh"], st["marker"], ms=8 if r["test_domain"] == "d2" else 6,
                    color=st["color"], mec=SURFACE, mew=1.5, ls="none")
        rho = spearmanr([r["S_within"] for r in sub], [r["S_beh"] for r in sub])[0]
        ax.axhline(0, color=INK2, lw=0.8, ls=":")
        ax.axvline(0, color=INK2, lw=0.8, ls=":")
        ax.set_title(f"{model} · final norm (Spearman ρ = {rho:.2f}, n = {len(sub)})", color=INK, fontsize=8.5)
        ax.set_xlabel("representational shortcut index S_within")
    axes[0].set_ylabel("behavioural shortcut index S_beh")
    handles = [plt.Line2D([], [], marker=(COND.get(c) or EXTRA[c])["marker"], color=(COND.get(c) or EXTRA[c])["color"],
                          ls="none", ms=6, label=c) for c in SHORT.values()]
    axes[1].legend(handles=handles, frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "geometry_vs_behaviour.pdf")
    plt.close(fig)


def main():
    R = rows()
    profiles(R, "S_within", "shortcut_index_within.pdf", "S_within (distractor / target, along target axis)")
    profiles(R, "S_ruler", "shortcut_index_ruler.pdf", "S_ruler (along the d0 target axis)")
    profiles(R, "cos_tk_white", "cos_target_distractor_white.pdf", "cos(target axis, distractor axis), whitened", ref=(0,))
    profiles(R, "snr_t", "target_snr.pdf", "target SNR per count (whitened)", ref=())
    geometry_vs_behaviour(R)


if __name__ == "__main__":
    main()
