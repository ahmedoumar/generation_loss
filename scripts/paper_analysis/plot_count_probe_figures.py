#!/usr/bin/env python3
"""PDF figures for the count-probe follow-up: CKA vs accuracy, distractor leakage, probe vs answer, layer profiles."""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from analyze_count_probes import OUT_DIR, ROOT, SIM, TAGS, cv_predict, labels, load  # noqa: E402

OUT = OUT_DIR / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Validated reference palette (slots 1-4 in fixed order) + neutral reference for the raw model.
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COND = {
    "raw": dict(label="raw", color="#52514e", ls=(0, (1, 1.5)), marker="o"),
    "d0": dict(label="trained d0", color="#2a78d6", ls="-", marker="o"),
    "d1": dict(label="trained d1", color="#eb6834", ls="-", marker="s"),
    "d2": dict(label="trained d2", color="#1baf7a", ls="-", marker="^"),
    "mixed": dict(label="mixed", color="#eda100", ls=(0, (4, 2)), marker="D"),
}
COND_PATH = {"raw": "raw", "d0": "canonical/d0/full_r16", "d1": "canonical/d1/full_r16",
             "d2": "canonical/d2/full_r16", "mixed": "extension/balanced_mixed"}
TEST_MARK = {"d0": "o", "d1": "s", "d2": "^"}
RNG = np.random.default_rng(1729)
N_BOOT = 2000

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "lines.linewidth": 1.6,
    "legend.frameon": False,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def answers(model, cond):
    """Generated test answers keyed by (domain, id)."""
    if cond == "mixed":
        p = ROOT / "results/canonical_lora_extension_v1/training" / TAGS[model] / "balanced_mixed/seed_42/predictions.csv"
    elif cond == "raw":
        p = ROOT / "results/canonical_lora_v1" / TAGS[model] / "raw/seed_42/predictions.csv"
    else:
        p = ROOT / "results/canonical_lora_v1" / TAGS[model] / cond / "full_r16/seed_42/predictions.csv"
    return {(r["domain"], r["id"]): float(r["predicted_answer"])
            for r in csv.DictReader(open(p)) if r["split"] == "test"}


def boot_ci(stat, n, *arrays):
    vals = []
    for _ in range(N_BOOT):
        i = RNG.integers(0, n, n)
        vals.append(stat(*[a[i] for a in arrays]))
    return np.percentile(vals, [2.5, 97.5])


# ---------------------------------------------------------------- Fig 1: final-norm CKA vs accuracy
def fig_cka_vs_accuracy():
    sim = list(csv.DictReader(open(SIM / "analysis/final_norm_summary.csv")))
    acc = list(csv.DictReader(open(ROOT / "results/canonical_lora_v1/analysis/canonical_results.csv")))
    raw_acc = {(a["model_tag"], a["target_domain"]): float(a["accuracy"]) for a in acc if a["method"] == "raw"}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    for ax, model in zip(axes, ["2B", "8B"]):
        pts = []
        for s in sim:
            if s["model"] != model or s["group"] != "canonical" or s["disabled_family"] != "none":
                continue
            a = [x for x in acc if x["model_tag"] == TAGS[model] and x["source_domain"] == s["source_domain"]
                 and x["target_domain"] == s["test_domain"] and x["method"] == s["method"]]
            pts.append((float(s["linear_cka"]), 100 * float(a[0]["accuracy"]), s["source_domain"], s["test_domain"], s["method"]))
        for cka, ac, src, tst, method in pts:
            full = method == "full_r16"
            ax.scatter(cka, ac, s=46 if full else 22, marker=TEST_MARK[tst], color=COND[src]["color"],
                       edgecolor="white", linewidth=0.8, alpha=1.0 if full else 0.55, zorder=3 if full else 2)
        for tst in ["d1", "d2"]:
            sub = [p for p in pts if p[3] == tst]
            rho = spearmanr([p[0] for p in sub], [p[1] for p in sub]).statistic
            ax.text(0.02, 0.97 - 0.07 * (tst == "d2"), f"Spearman ρ, test {tst} (n=12): {rho:+.2f}",
                    transform=ax.transAxes, va="top", fontsize=7, color=INK2)
        raw_d2 = 100 * raw_acc[(TAGS[model], "d2")]
        ax.axhline(raw_d2, color=INK2, lw=0.8, ls=(0, (2, 2)))
        ax.text(0.46, raw_d2 + 1.5, f"raw model on test d2 ({raw_d2:.1f}%)", fontsize=6.5, color=INK2, ha="left")
        hl = [p for p in pts if p[2] == "d0" and p[3] == "d2" and p[4] == "full_r16"][0]
        ax.annotate(f"trained d0 → test d2\nCKA {hl[0]:.2f}, acc {hl[1]:.1f}%", (hl[0], hl[1]),
                    xytext=(0.46, 31) if model == "2B" else (0.60, 7), textcoords="data", fontsize=6.5, color=INK,
                    ha="left", va="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkB=5))
        ax.set_title(f"Qwen3-VL-{model}", loc="left")
        ax.set_xlabel("Final-layer linear CKA to raw model")
        ax.set_xlim(0.45, 1.0)
        ax.set_ylim(-3, 100)
    axes[0].set_ylabel("Generated-answer accuracy (%)")
    h = [plt.Line2D([], [], ls="", marker="o", color=COND[c]["color"], ms=6, label=COND[c]["label"]) for c in ["d0", "d1", "d2"]]
    h += [plt.Line2D([], [], ls="", marker=TEST_MARK[t], color=INK2, mfc="none", ms=6, label=f"test {t}") for t in TEST_MARK]
    fig.legend(handles=h, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.13))
    fig.text(0.5, -0.17, "Large marks: Full LoRA. Small marks: attention-only, MLP-only, parameter-matched attention LoRA. "
             "Single training seed.", ha="center", fontsize=6.5, color=INK2)
    save(fig, "fig1_cka_vs_accuracy")


# ---------------------------------------------------------------- Fig 2: signed error vs distractor load
def fig_signed_error():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    bins = [(0, 0), (1, 5), (6, 10), (11, 15), (16, 20), (21, 25), (26, 30), (31, 40)]
    for ax, model in zip(axes, ["2B", "8B"]):
        for cond in ["raw", "d0", "d2", "mixed"]:
            P = answers(model, cond)
            x, e = [], []
            for dom in ["d0", "d1", "d2"]:
                L = labels(dom)
                for (d, i), y in P.items():
                    if d == dom:
                        x.append(L[i]["distractor"])
                        e.append(y - L[i]["target"])
            x, e = np.array(x), np.array(e)
            centers, means, lo, hi = [], [], [], []
            for a, b in bins:
                m = (x >= a) & (x <= b)
                if m.sum() < 15:
                    continue
                centers.append(x[m].mean())
                means.append(e[m].mean())
                ci = boot_ci(np.mean, m.sum(), e[m])
                lo.append(ci[0]); hi.append(ci[1])
            st = COND[cond]
            ax.fill_between(centers, lo, hi, color=st["color"], alpha=0.15, lw=0)
            ax.plot(centers, means, color=st["color"], ls=st["ls"], marker=st["marker"], ms=4.5,
                    mec="white", mew=0.8, label=st["label"])
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(f"Qwen3-VL-{model}", loc="left")
        ax.set_xlabel("Number of distractor objects in the image")
    axes[0].set_ylabel("Mean signed error (answer − true)")
    axes[1].legend(loc="upper left")
    fig.text(0.5, -0.1, "Pooled over all 1,080 test images (d0, d1, d2); bins of 5 distractors, bins with < 15 images dropped. "
             "Bands: 95% bootstrap CI over images.\nDistractor load is partly confounded with domain: 0 distractors = d0 only; "
             "the highest bins are mostly d2 (two distractor colors).", ha="center", fontsize=6.5, color=INK2)
    save(fig, "fig2_signed_error_vs_distractors")


# ---------------------------------------------------------------- Fig 3: probe vs answer error
def fig_probe_vs_answer():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=False)
    conds = ["raw", "d0", "d1", "d2", "mixed"]
    rows = []
    for ax, model in zip(axes, ["2B", "8B"]):
        ypos = 0
        ticks, ticklabels = [], []
        for dom in ["d1", "d2"]:
            L = labels(dom)
            for cond in conds:
                ids, H = load(model, COND_PATH[cond], dom, ["final_norm"])
                t = np.array([L[i]["target"] for i in ids], float)
                probe = cv_predict(H["final_norm"], t, t.astype(int))[:, 0]
                P = answers(model, cond)
                ans = np.array([P[(dom, i)] for i in ids])
                mae = lambda a, b: np.mean(np.abs(a - b))
                pm, am = mae(probe, t), mae(ans, t)
                pci, aci = boot_ci(mae, len(t), probe, t), boot_ci(mae, len(t), ans, t)
                rows.append(dict(model=model, test=dom, condition=cond, probe_mae=pm, probe_lo=pci[0], probe_hi=pci[1],
                                 answer_mae=am, answer_lo=aci[0], answer_hi=aci[1], answer_acc=np.mean(ans == t)))
                c = COND[cond]["color"]
                ax.plot([pm, am], [ypos, ypos], color=GRID, lw=2.2, zorder=1, solid_capstyle="round")
                ax.errorbar(am, ypos, xerr=[[am - aci[0]], [aci[1] - am]], fmt="o", ms=6, color=c,
                            mec="white", mew=0.8, elinewidth=1, capsize=0, zorder=3)
                ax.errorbar(pm, ypos, xerr=[[pm - pci[0]], [pci[1] - pm]], fmt="o", ms=6, mfc="white",
                            mec=c, mew=1.4, color=c, elinewidth=1, capsize=0, zorder=3)
                ticks.append(ypos)
                ticklabels.append(f"{COND[cond]['label']}  ·  test {dom}")
                ypos -= 1
            ypos -= 0.6
        ax.set_yticks(ticks, ticklabels)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(left=0)
        ax.set_title(f"Qwen3-VL-{model}", loc="left")
        ax.set_xlabel("Mean absolute error in count")
    h = [plt.Line2D([], [], ls="", marker="o", color=INK2, ms=6, label="generated answer"),
         plt.Line2D([], [], ls="", marker="o", mfc="white", mec=INK2, mew=1.4, ms=6,
                    label="linear probe on final-layer state (10-fold CV, in-domain labels)")]
    fig.legend(handles=h, loc="lower center", ncol=2, bbox_to_anchor=(0.55, -0.1))
    fig.text(0.55, -0.15, "Bars: 95% bootstrap CI over the 360 test images (probe-fitting variance not included). "
             "The probe is fitted with target-domain labels, so it bounds what a linear readout could extract.",
             ha="center", fontsize=6.5, color=INK2)
    fig.tight_layout(w_pad=3)
    save(fig, "fig3_probe_vs_answer_error")
    with open(OUT_DIR / "fig3_data.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- Fig 4: layer profiles on d2 images
def fig_layer_profiles():
    cka = list(csv.DictReader(open(SIM / "analysis/layerwise.csv")))
    prb = list(csv.DictReader(open(OUT_DIR / "probes.csv")))
    fig, axes = plt.subplots(3, 2, figsize=(7.0, 6.2), sharex="col")
    rows = [("linear_cka", "CKA to raw model", cka), ("r2_target", "Target count, probe R²", prb),
            ("r2_distractor", "Distractor count, probe R²", prb)]

    def layer_index(k, n_blocks):
        return n_blocks + 1 if k == "final_norm" else int(k.split("_")[1])

    for col, model in enumerate(["2B", "8B"]):
        n_blocks = 28 if model == "2B" else 36
        for row, (field, ylabel, src) in enumerate(rows):
            ax = axes[row, col]
            for cond in ["raw", "d0", "d1", "d2", "mixed"]:
                if field == "linear_cka" and cond == "raw":
                    continue
                pts = [(layer_index(r["layer"] if "layer" in r and not r["layer"].isdigit() else r["capture_point"], n_blocks),
                        float(r[field])) for r in src
                       if r["model"] == model and r["condition"] == COND_PATH[cond] and r["test_domain"] == "d2"
                       and r.get(field) not in ("", None) and r.get("status", "defined") == "defined"
                       and (r.get("capture_point", r.get("layer")) != "input")]
                pts.sort()
                st = COND[cond]
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=st["color"], ls=st["ls"], label=st["label"],
                        lw=1.9 if cond == "raw" else 1.5)
            if model == "8B":
                ax.axvline(13, color=INK2, lw=0.6, ls=(0, (1, 2)))
            ax.set_ylabel(ylabel if col == 0 else "")
            if row == 0:
                ax.set_title(f"Qwen3-VL-{model} · test d2 (two distractor colors)", loc="left")
            if row == 2:
                ax.set_xlabel(f"Decoder block (rightmost point: final norm)")
        axes[0, col].set_ylim(0.3, 1.02)
        for r in (1, 2):
            axes[r, col].set_ylim(0.2, 1.02)
    axes[0, 1].text(12.5, 0.34, "block 13", fontsize=6.5, color=INK2, ha="right")
    axes[1, 0].legend(loc="lower right", ncol=1)
    fig.text(0.5, -0.02, "Prompt-final token only; Full LoRA unless 'mixed'; single training seed. "
             "Probes: ridge, 10-fold CV on 360 images; shuffled-label control R² ≤ 0.024 at every layer.",
             ha="center", fontsize=6.5, color=INK2)
    fig.tight_layout()
    save(fig, "fig4_layer_profiles_d2")


if __name__ == "__main__":
    fig_cka_vs_accuracy()
    fig_signed_error()
    fig_layer_profiles()
    fig_probe_vs_answer()
    print("done")
