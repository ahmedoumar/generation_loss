#!/usr/bin/env python3
"""Mechanism figures for the v2 study; style in style.py, seed conventions as in plot_figures.py.

fig6_swaps                       share of the p000 <-> 25% S_beh gap moved by each swap (d1- and d2-trained 25% adapters,
                                 both directions), per window, per model; one bar per seed
appendix_fig12_swaps_full        attention vs weight swaps by window: S_beh on d1 and accuracy on d0, with baselines
appendix_fig13_fates             decodability, variance share and answer slopes per condition
appendix_fig14_svd_truncation    top-k vs random-k truncation of the LoRA update
appendix_fig15_head_localisation query rows, single blocks, single heads (seed 42), confirmation on fresh images (both seeds)

Usage: python scripts/distractor_load_v2/plot_mechanism.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from style import A, DOUBLE, GRID, INK, INK2, MODEL_LABEL, MODEL_ORDER, MUTED, ROOT, SURFACE, cond_style, pct, plt, read, save, style  # noqa: E402
from plot_figures import cond_handles, depth_lines  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))
from genloss.distractor_load_v2 import RESULTS, SEEDS, model_spec, thirds  # noqa: E402

FATE_CONDS = ["raw", "p000", "d1_p025", "d2_p025", "d1_p100", "d2_p100"]


def where(R, **kw):
    return [r for r in R if all(r.get(k) == v for k, v in kw.items())]


def load_all(sub, file):
    out = {}
    for m in MODEL_ORDER:
        rows = []
        for s in SEEDS:
            p = RESULTS / model_spec(m)["model_tag"] / sub / f"seed_{s}" / file
            if p.exists():
                rows += read(p)
        if rows:
            out[m] = rows
    return out


def window_labels(model):
    w = thirds(model_spec(model)["n_layers"])
    return [(k, f"{k}\n{w[k][0] + 1}–{w[k][-1] + 1}") for k in ("early", "middle", "late", "all")]


def fig_swaps_gap(S):
    if not S:
        return
    models = list(S)
    pairs = [(("p000", "d1_p025"), "remove: 0% ← 25% d1"), (("d1_p025", "p000"), "install: 25% d1 ← 0%"),
             (("p000", "d2_p025"), "remove: 0% ← 25% d2"), (("d2_p025", "p000"), "install: 25% d2 ← 0%")]
    kinds = {"attention": dict(label="attention patterns swapped", fc=INK2), "weights": dict(label="LoRA weights swapped", fc=SURFACE)}
    fig, axes = plt.subplots(len(models), len(pairs), figsize=(DOUBLE * 1.2, 1.9 * len(models) + 0.3), squeeze=False, sharey=True)
    for i, model in enumerate(models):
        R = [r for r in S[model] if r["domain"] == "d1"]
        wl = window_labels(model)
        for j, ((rec, don), title) in enumerate(pairs):
            ax = axes[i, j]
            style(ax)
            ax.grid(False, axis="x")
            ax.axhline(0, color=cond_style(rec)["color"], lw=1.0)
            ax.axhline(1, color=cond_style(don)["color"], lw=1.0, ls=(0, (4, 1.5)))
            for kk, (kind, b) in enumerate(kinds.items()):
                for si, s in enumerate(SEEDS):
                    base = {c: where(R, kind="baseline", recipient=c, seed=s) for c in (rec, don)}
                    if not all(base.values()):
                        continue
                    gap = base[don][0]["S_beh"] - base[rec][0]["S_beh"]
                    for x, (w, _) in enumerate(wl):
                        r = where(R, kind=kind, recipient=rec, donor=don, window=w, seed=s)
                        if not r:
                            continue
                        r = r[0]
                        f = r["dS_beh"] / gap
                        lo, hi = sorted((r["dS_beh_lo"] / gap, r["dS_beh_hi"] / gap))
                        xx = x + (kk - 0.5) * 0.4 + (si - 0.5) * 0.18
                        ax.bar(xx, f, width=0.17, color=b["fc"], edgecolor=INK2, lw=0.7, zorder=2, hatch=None if si == 0 else "////")
                        ax.errorbar(xx, f, yerr=[[f - lo], [hi - f]], color=INK, lw=0.6, capsize=1.0, zorder=3)
            ax.set_xticks(range(len(wl)), [lab for _, lab in wl], fontsize=6)
            ax.set_ylim(-0.2, 1.35)
            pct(ax)
            ax.set_title(f"{MODEL_LABEL[model]}: {title}", color=INK, fontsize=6.6)
            if j == 0:
                ax.set_ylabel("share of the S_beh gap\nmoved by the swap (%)")
    h = [plt.matplotlib.patches.Patch(facecolor=b["fc"], edgecolor=INK2, label=b["label"]) for b in kinds.values()]
    h += [plt.matplotlib.patches.Patch(facecolor=SURFACE, edgecolor=INK2, label="seed 42 (plain) / 43 (hatched)"),
          plt.Line2D([], [], color=INK2, lw=1.0, label="recipient (0, solid) / donor (1, dashed)")]
    fig.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "fig6_swaps")


def fig_swaps_full(S):
    if not S:
        return
    models = list(S)
    pairs = [("p000", "raw"), ("p000", "d1_p025"), ("d1_p025", "p000"), ("p000", "d2_p025"), ("d2_p025", "p000")]
    kinds = {"attention": dict(marker="o", mfc=INK, off=-0.12), "weights": dict(marker="s", mfc=SURFACE, off=0.12)}
    fig, axes = plt.subplots(2 * len(models), len(pairs), figsize=(DOUBLE * 1.3, 2.4 * len(models) + 0.4), squeeze=False,
                             gridspec_kw=dict(height_ratios=[1.3, 1] * len(models)))
    for i, model in enumerate(models):
        R = S[model]
        wl = window_labels(model)
        wx = {w: x for x, (w, _) in enumerate(wl)}
        for j, (rec, don) in enumerate(pairs):
            for row, (domain, metric) in enumerate((("d1", "S_beh"), ("d0", "accuracy"))):
                ax = axes[2 * i + row, j]
                style(ax)
                for s_i, s in enumerate(SEEDS):
                    for c, ls in ((rec, "-"), (don, (0, (4, 1.5)))):
                        b = where(R, kind="baseline", recipient=c, domain=domain, seed=s)
                        if b:
                            ax.axhline(b[0][metric], color=cond_style(c)["color"], lw=0.9, ls=ls, alpha=0.9 if s_i == 0 else 0.5)
                    for kind, st in kinds.items():
                        sub = where(R, kind=kind, recipient=rec, donor=don, domain=domain, seed=s)
                        xx = np.array([wx[r["window"]] for r in sub]) + st["off"] + (s_i - 0.5) * 0.08
                        y = np.array([r[metric] for r in sub])
                        ax.plot(xx, y, marker=st["marker"], ms=3.5, ls="none", color=INK, mfc=st["mfc"] if s_i == 0 else SURFACE,
                                mec=INK2, mew=0.8)
                ax.set_xticks(range(len(wl)), [lab for _, lab in wl], fontsize=5.8)
                if metric == "accuracy":
                    ax.set_ylim(0, 1)
                    pct(ax)
                if row == 0:
                    ax.set_title(f"{MODEL_LABEL[model]}: {cond_style(rec)['short']} ← {cond_style(don)['short']}",
                                 color=INK, fontsize=6.5)
                if j == 0:
                    ax.set_ylabel("S_beh on d1" if metric == "S_beh" else "accuracy on d0 (%)")
    h = [plt.Line2D([], [], color=INK, marker="o", ls="none", ms=4, mfc=INK, label="attention patterns swapped"),
         plt.Line2D([], [], color=INK, marker="s", ls="none", ms=4, mfc=SURFACE, label="LoRA weights swapped"),
         plt.Line2D([], [], color=INK2, lw=1.0, label="baselines: recipient (solid) / donor (dashed)")]
    fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "appendix_fig12_swaps_full")


def fig_fates():
    path = A / "fates/fates_layers.csv"
    if not path.is_file():
        return
    L = read(path)
    for r in L:
        r.update({k: np.nan for k, v in r.items() if v == ""})
        r["share_k_plot"] = max(r["share_k"], 1e-4)
    Ssum = [r for r in read(A / "fates/fates_summary.csv") if r["site"] == "final_norm"]
    models = [m for m in MODEL_ORDER if any(r["model"] == m for r in L)]
    cols = [("R2_t", "t: decodable\n(probe R²)"), ("R2_k", "k: decodable\n(probe R²)"),
            ("share_t", "t-code: share of\nstate variance (%)"), ("share_k_plot", "k-code: share of\nstate variance (%, log)"),
            (None, "used by the answer\n(slope per square)")]
    fig, axes = plt.subplots(len(models), 5, figsize=(DOUBLE * 1.15, 1.9 * len(models) + 0.3), squeeze=False, sharey="col")
    for i, model in enumerate(models):
        for j, (metric, title) in enumerate(cols):
            ax = axes[i, j]
            style(ax)
            if metric is None:
                for x, c in enumerate(FATE_CONDS):
                    for name, mk, off in (("slope_t", "o", -0.17), ("slope_k", "s", 0.17)):
                        for si, s in enumerate(SEEDS):
                            r = [q for q in Ssum if q["model"] == model and q["condition"] == c and q["seed"] == s]
                            if not r:
                                continue
                            r = r[0]
                            xx = x + off + (si - 0.5) * 0.1
                            col = cond_style(c)["color"]
                            ax.errorbar(xx, r[name], yerr=[[r[name] - r[f"{name}_lo"]], [r[f"{name}_hi"] - r[name]]],
                                        color=col, lw=0.6, capsize=1)
                            ax.plot(xx, r[name], marker=mk, ms=3, ls="none", mfc=col if si == 0 else SURFACE, mec=col)
                ax.axhline(1, color=MUTED, lw=0.6, ls=":")
                ax.axhline(0, color=MUTED, lw=0.6, ls=":")
                ax.set_xticks(range(len(FATE_CONDS)), [cond_style(c)["short"] for c in FATE_CONDS], rotation=90, fontsize=5.8)
            else:
                depth_lines(ax, L, model, metric, FATE_CONDS, ci=False)
                if metric == "share_k_plot":
                    ax.set_yscale("log")
                if metric.startswith("share"):
                    pct(ax)
                if i == len(models) - 1:
                    ax.set_xlabel("relative depth")
            if i == 0:
                ax.set_title(title, color=INK, fontsize=6.5)
            if j == 0:
                ax.set_ylabel(MODEL_LABEL[model], color=INK, fontsize=7)
    h = cond_handles(FATE_CONDS) + [plt.Line2D([], [], color=INK2, marker="o", ls="none", ms=3.5, mfc=SURFACE, label="slope per target"),
                                    plt.Line2D([], [], color=INK2, marker="s", ls="none", ms=3.5, mfc=SURFACE, label="slope per distractor")]
    fig.legend(handles=h, loc="upper center", ncol=8, bbox_to_anchor=(0.5, 1.04), fontsize=6.2)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "appendix_fig13_fates")


K_X = {0: 0, 1: 1, 2: 2, 4: 3, 8: 4, 16: 5}


def fig_truncation(T):
    if not T:
        return
    models = list(T)
    conds = ("p000", "d1_p025", "d2_p025")
    panels = (("d1", "S_beh", "S_beh on d1"), ("d0", "accuracy", "accuracy on d0 (%)"), ("d1", "accuracy", "accuracy on d1 (%)"))
    fig, axes = plt.subplots(len(panels), len(models), figsize=(DOUBLE, 4.8), squeeze=False, sharey="row")
    for j, model in enumerate(models):
        R = T[model]
        for i, (domain, metric, ylab) in enumerate(panels):
            ax = axes[i, j]
            style(ax)
            for si, s in enumerate(SEEDS):
                raw = where(R, condition="raw", domain=domain, seed=s)
                if not raw:
                    continue
                for cond in conds:
                    full = where(R, condition=cond, mode="full", domain=domain, seed=s)
                    for mode, ls in (("top", "-"), ("random", (0, (3, 1.5)))):
                        sub = raw + sorted(where(R, condition=cond, mode=mode, domain=domain, seed=s), key=lambda r: r["k"]) + full
                        xx = np.array([K_X[int(r["k"])] for r in sub]) + (0.05 if mode == "random" else -0.05) + (si - 0.5) * 0.04
                        c = cond_style(cond)["color"]
                        ax.plot(xx, [r[metric] for r in sub], color=c, ls=ls, marker=cond_style(cond)["marker"], ms=3,
                                mfc=c if mode == "top" else SURFACE, mec=c, mew=0.7, alpha=1 if si == 0 else 0.55, lw=1.0)
            ax.set_xticks(list(K_X.values()), ["raw\n0", "1", "2", "4", "8", "full\n16"], fontsize=6.2)
            if metric == "accuracy":
                ax.set_ylim(0, 1)
                pct(ax)
            if i == 0:
                ax.set_title(MODEL_LABEL[model], color=INK, fontsize=7)
            if i == len(panels) - 1:
                ax.set_xlabel("singular directions kept per matrix")
            if j == 0:
                ax.set_ylabel(ylab)
    h = cond_handles(list(conds)) + [plt.Line2D([], [], color=INK2, ls="-", marker="o", ms=3, label="top-k"),
                                     plt.Line2D([], [], color=INK2, ls=(0, (3, 1.5)), marker="o", mfc=SURFACE, ms=3, label="random k"),
                                     plt.Line2D([], [], color=INK2, alpha=0.55, label="seed 43 (faded)")]
    fig.legend(handles=h, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.05), fontsize=6.3)
    fig.tight_layout()
    save(fig, "appendix_fig14_svd_truncation")


DIRS = {"remove": dict(label="remove: 0% ← 25% d1 patterns", mfc=INK2, off=-0.14),
        "install": dict(label="install: 25% d1 ← 0% patterns", mfc=SURFACE, off=0.14)}
DIVERGE = plt.matplotlib.colors.LinearSegmentedColormap.from_list("div", ["#a0522d", "#f2f1ec", "#3b3a8f"])


def fig_head_localisation():
    H = A / "head_localisation"
    if not (H / "stageA_summary.csv").is_file():
        return
    SA = read(H / "stageA_summary.csv")
    SB = read(H / "stageB_summary.csv") if (H / "stageB_summary.csv").is_file() else []
    SC = read(H / "stageC_summary.csv") if (H / "stageC_summary.csv").is_file() else []
    sel = json.loads((H / "selection.json").read_text())["models"] if (H / "selection.json").is_file() else {}
    models = [m for m in MODEL_ORDER if where(SA, model=m)]
    fig, axes = plt.subplots(len(models), 3, figsize=(DOUBLE * 1.15, 2.7 * len(models) + 0.3), squeeze=False,
                             gridspec_kw=dict(width_ratios=[1.5, 1.0, 1.35]))
    head_lim = max([0.05] + [abs(r["gap_share"]) for r in SB])

    def pt(ax, x, r, st, ms=3.8):
        ax.errorbar(x, r["rel_share"], yerr=[[r["rel_share"] - r["rel_lo"]], [r["rel_hi"] - r["rel_share"]]],
                    color=INK, lw=0.7, capsize=1.2, zorder=3, ls="none")
        ax.plot(x, r["rel_share"], "o", ms=ms, mfc=st["mfc"], mec=INK2, mew=0.8, zorder=4)
        if str(r.get("clean_flag")) == "True":
            ax.text(x, r["rel_hi"] + 0.04, "†", ha="center", va="bottom", fontsize=6.5, color=INK)

    for i, model in enumerate(models):
        window = [b + 1 for b in thirds(model_spec(model)["n_layers"])["middle"]]
        n_heads = model_spec(model)["n_heads"]
        R = where(SA, model=model)
        ax = axes[i, 0]
        style(ax)
        ax.grid(False, axis="x")
        cats = ["image", "text", "final"] + [str(b) for b in window]
        for x, c in enumerate(cats):
            for d, st in DIRS.items():
                r = where(R, run=f"rows_{c}" if not c.isdigit() else f"block_{c}", direction=d)
                if r:
                    pt(ax, x + st["off"], r[0], st)
        ax.axhline(1, color=INK2, lw=0.8, ls=(0, (4, 1.5)))
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.axvline(2.5, color=MUTED, lw=0.6)
        ax.set_xticks(range(len(cats)), ["img", "txt", "last"] + [str(b) for b in window], fontsize=5.6)
        ax.set_ylim(-0.15, 1.25)
        pct(ax)
        ax.set_ylabel("share of the full\nmiddle-window effect (%)")
        ax.set_title(f"{MODEL_LABEL[model]}: rows and blocks (seed 42)", color=INK, fontsize=7)
        ax = axes[i, 1]
        RB = where(SB, model=model)
        if RB and model in sel:
            blocks = sel[model]["selected_blocks"]
            M = np.zeros((len(blocks), n_heads))
            for r in RB:
                _, b, h = r["run"].split("_")
                M[blocks.index(int(b)), int(h)] += r["gap_share"] / 2
            im = ax.imshow(M, cmap=DIVERGE, vmin=-head_lim, vmax=head_lim, aspect="auto")
            for b, h in sel[model]["head_ranking"][:8]:
                ax.add_patch(plt.Rectangle((h - 0.5, blocks.index(b) - 0.5), 1, 1, fill=False, ec=INK, lw=1.0))
            ax.set_yticks(range(len(blocks)), [f"block {b}" for b in blocks], fontsize=6.3)
            ax.set_xticks(range(0, n_heads, 4 if n_heads > 16 else 3))
            ax.set_xlabel("query head")
            ax.set_title("single heads (exploration)", color=INK, fontsize=7)
            cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.08, pad=0.32, aspect=25)
            cb.ax.tick_params(labelsize=6)
            cb.set_label("share of gap, mean of directions", fontsize=6)
            for sp in ax.spines.values():
                sp.set_visible(False)
        else:
            ax.axis("off")
        ax = axes[i, 2]
        if model in sel and any(r["model"] == model for r in SC):
            style(ax)
            ax.grid(False, axis="x")
            s = sel[model]
            cats = [("window", "window"), (f"rows_{s['best_rows']}", f"{s['best_rows']} rows"),
                    (f"block_{s['best_block']}", f"block {s['best_block']}"), ("top1", "top 1"), ("top4", "top 4"),
                    ("top8", "top 8"), ("top16", "top 16"), ("rand8", "random 8"), ("rand16", "random 16"),
                    ("minus_top8", "window − top 8"), ("minus_top16", "window − top 16")]
            for si, seed in enumerate(SEEDS):
                RC = [r for r in SC if r["model"] == model and r["stage"] == f"stageC_seed{seed}"]
                if not RC:
                    continue
                for x, (run, _) in enumerate(cats):
                    for d, st in DIRS.items():
                        xx = x + st["off"] + (si - 0.5) * 0.12
                        if run.startswith("rand"):
                            vals = [where(RC, run=f"{run}_d{k}", direction=d)[0]["rel_share"] for k in range(5)]
                            ax.plot([xx] * 5, vals, "o", ms=2.2, mfc=st["mfc"], mec=INK2, mew=0.5, alpha=0.8)
                            continue
                        r = where(RC, run=run, direction=d)
                        if r:
                            pt(ax, xx, r[0], st, ms=3.2 if si else 3.8)
            ax.axhline(1, color=INK2, lw=0.8, ls=(0, (4, 1.5)))
            ax.axhline(0.5, color=MUTED, lw=0.7, ls=(0, (1, 1.5)))
            ax.axhline(0, color=MUTED, lw=0.6)
            ax.set_xticks(range(len(cats)), [lab for _, lab in cats], fontsize=5.6, rotation=90)
            ax.set_title("fresh images: seeds 42 | 43 (left | right)", color=INK, fontsize=7)
        else:
            ax.axis("off")
    h = [plt.Line2D([], [], marker="o", ls="none", ms=4, mfc=st["mfc"], mec=INK2, label=st["label"]) for st in DIRS.values()]
    h += [plt.Line2D([], [], color=INK2, lw=0.8, ls=(0, (4, 1.5)), label="full middle window (100%)"),
          plt.Line2D([], [], color=MUTED, lw=0.7, ls=(0, (1, 1.5)), label="50% criterion")]
    fig.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.05), fontsize=6.5)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "appendix_fig15_head_localisation")


def main():
    S = load_all("swaps", "swaps.csv")
    fig_swaps_gap(S)
    fig_swaps_full(S)
    fig_fates()
    fig_truncation(load_all("svd_truncation", "truncation.csv"))
    fig_head_localisation()


if __name__ == "__main__":
    main()
