#!/usr/bin/env python3
"""Figures for the mechanism follow-ups (contract: distractor_load_v1_mechanism.json); style from plot_figures.

appendix_fig10_fates        decodability (R^2) of t and k, variance share of each code vs depth, and answer slopes per condition
fig6_swaps                  main text: share of the 0%-25% S_beh gap each swap moves, by window, both directions and models
appendix_fig11_swaps_full   attention-pattern vs LoRA-weight swaps by window: S_beh on load and accuracy on clean
appendix_fig12_svd_truncation  top-k vs random-k SVD truncation of the LoRA update: S_beh, clean and load accuracy vs k
appendix_fig13_head_localisation  query-row, single-block and single-head pattern swaps inside blocks 10-18; confirmation on fresh images

Hue stays with training conditions (plot_figures.COND); swap kinds and truncation modes use neutral inks, line styles
and markers.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.distractor_load.plot_figures import (  # noqa: E402
    A, COND, CONDS, DOUBLE, GRID, INK, INK2, MODELS, MUTED, OUT, SURFACE, CAT_X, cond_handles, cond_points, depth_lines, dose_axis,
    pct, profile, read_path, style)


def rows_where(R, **kw):
    return [r for r in R if all(r.get(k) == v for k, v in kw.items())]


# fig8 ------------------------------------------------------------------------------------------------------------

def fig_fates():
    path = A / "fates/fates_layers.csv"
    if not path.is_file():
        return
    L = [r for r in read_path(path) if r["condition"] in CONDS]
    S = [r for r in read_path(A / "fates/fates_summary.csv") if r["condition"] in CONDS and r["layer"] == "final_norm"]
    for r in L:  # log axis for the k share; floor tiny or negative cross-fitted values for display only
        r.update({k: np.nan for k, v in r.items() if v == ""})  # CIs exist only at the summary sites
        r["share_k_plot"] = max(r["share_k"], 1e-4)
    cols = [("R2_t", "target count t: decodable\n(probe R², held-out)"), ("R2_k", "distractor count k: decodable\n(probe R², held-out)"),
            ("share_t", "t-code: share of\nstate variance (%)"), ("share_k_plot", "k-code: share of\nstate variance (%, log)"),
            (None, "used by the answer\n(answer slope per square)")]
    fig, axes = plt.subplots(2, 5, figsize=(DOUBLE, 3.7), squeeze=False, sharey="col")
    for i, model in enumerate(MODELS):
        for j, (metric, title) in enumerate(cols):
            ax = axes[i, j]
            style(ax)
            if metric is None:
                sub = {r["condition"]: r for r in S if r["model"] == model}
                for name, mk, off in (("slope_t", "o", -0.15), ("slope_k", "s", 0.15)):
                    y = np.array([sub[c][name] for c in CONDS])
                    lo = np.array([sub[c][f"{name}_lo"] for c in CONDS])
                    hi = np.array([sub[c][f"{name}_hi"] for c in CONDS])
                    cond_points(ax, CONDS, y, lo, hi, marker=mk, ls="-" if name == "slope_t" else (0, (3, 1.5)), off=off, xmap=CAT_X)
                ax.axhline(1, color=MUTED, lw=0.6, ls=":")
                ax.axhline(0, color=MUTED, lw=0.6, ls=":")
                dose_axis(ax, label="% distractor data" if i == 1 else None, xmap=CAT_X)
                ax.tick_params(axis="x", labelsize=6.5)
            else:
                depth_lines(ax, L, model, metric, ci=False)
                if metric.startswith("R2"):
                    ax.set_ylim(0.6, 1.0)  # axis starts at .6; early blocks below it are cut (stated in the caption)
                if metric == "share_k_plot":
                    ax.set_yscale("log")
                if metric.startswith("share"):
                    pct(ax)
                if i == 1:
                    ax.set_xlabel("relative depth")
            if i == 0:
                ax.set_title(title, color=INK, fontsize=6.5)
            if j == 0:
                ax.set_ylabel(MODELS[model], color=INK, fontsize=7)
    h = cond_handles() + [plt.Line2D([], [], color=INK2, marker="o", ls="-", ms=3.5, mfc=SURFACE, label="slope per target"),
                          plt.Line2D([], [], color=INK2, marker="s", ls=(0, (3, 1.5)), ms=3.5, mfc=SURFACE, label="slope per distractor")]
    fig.legend(handles=h, loc="upper center", ncol=7, bbox_to_anchor=(0.5, 1.05), fontsize=6.5)
    fig.tight_layout()
    fig.savefig(OUT / "appendix_fig10_fates.pdf", bbox_inches="tight")
    plt.close(fig)


# fig10 -----------------------------------------------------------------------------------------------------------

WINDOW_X = {"early": 0, "middle": 1, "late": 2, "all": 3.2}
PAIR_TITLE = {("p000", "raw"): "0% adapter ← raw model", ("p000", "p025"): "0% adapter ← 25% adapter",
              ("p025", "p000"): "25% adapter ← 0% adapter"}
KIND = {"attention": dict(label="attention patterns swapped", color=INK, marker="o", mfc=INK, off=-0.11),
        "weights": dict(label="LoRA weights swapped", color=INK2, marker="s", mfc=SURFACE, off=0.11)}


def fig_swaps():
    from genloss.distractor_load import RESULTS
    from scripts.distractor_load.plot_figures import TAGS
    paths = {m: RESULTS / TAGS[m] / "swaps/swaps.csv" for m in MODELS}
    models = [m for m, p in paths.items() if p.is_file()]
    if not models:
        return
    fig, axes = plt.subplots(2 * len(models), 3, figsize=(DOUBLE, 2.3 * len(models) + 0.4), squeeze=False,
                             gridspec_kw=dict(height_ratios=[1.35, 1] * len(models)))
    s_max = max(r["S_beh"] for m in models for r in rows_where(read_path(paths[m]), domain="load"))
    for i, model in enumerate(models):
        R = read_path(paths[model])
        for j, (rec, don) in enumerate(PAIR_TITLE):
            for row, (domain, metric) in enumerate((("load", "S_beh"), ("clean", "accuracy"))):
                ax = axes[2 * i + row, j]
                style(ax)
                lim = (0, 1) if metric == "accuracy" else (-0.05, s_max + 0.08)  # one S_beh range for both models
                ax.set_ylim(*lim)
                b_rec, b_don = (rows_where(R, kind="baseline", recipient=c, domain=domain)[0][metric] for c in (rec, don))
                nudge = 0.05 * (lim[1] - lim[0]) if abs(b_rec - b_don) < 0.08 * (lim[1] - lim[0]) else 0
                for c, ls, b, dy in ((rec, "-", b_rec, nudge), (don, (0, (4, 1.5)), b_don, -nudge)):
                    ax.axhline(b, color=COND[c]["color"], lw=1.0, ls=ls)
                    ax.text(3.75, b + dy * np.sign(b_rec - b_don + 1e-9), "raw" if c == "raw" else f"{COND[c]['short']} ad.",
                            color=INK2, fontsize=6.5,
                            va="center", ha="left")
                for kind, s in KIND.items():
                    sub = sorted(rows_where(R, kind=kind, recipient=rec, donor=don, domain=domain), key=lambda r: WINDOW_X[r["window"]])
                    if not sub:
                        continue
                    xx = np.array([WINDOW_X[r["window"]] for r in sub]) + s["off"]
                    y = np.array([r[metric] for r in sub])
                    if metric == "S_beh":
                        base = rows_where(R, kind="baseline", recipient=rec, domain=domain)[0]["S_beh"]
                        err = [y - (base + np.array([r["dS_beh_lo"] for r in sub])), base + np.array([r["dS_beh_hi"] for r in sub]) - y]
                        ax.errorbar(xx, y, yerr=err, color=s["color"], ls="none", lw=0.8, capsize=1.6)
                    ax.plot(xx, y, marker=s["marker"], ms=4, ls="none", color=s["color"], mfc=s["mfc"], mec=s["color"], mew=0.8)
                ax.set_xticks(list(WINDOW_X.values()), ["early\n1-9", "middle\n10-18", "late\n19-28", "all"], fontsize=6.5)
                ax.set_xlim(-0.4, 4.0)
                if row == 0:
                    ax.set_title(f"{MODELS[model]}: {PAIR_TITLE[(rec, don)]}", color=INK, fontsize=6.8)
                if j == 0:
                    ax.set_ylabel("S_beh on load" if metric == "S_beh" else "accuracy on clean (%)")
                if metric == "accuracy":
                    pct(ax)
    h = [plt.Line2D([], [], color=s["color"], marker=s["marker"], mfc=s["mfc"], ls="none", ms=4, label=s["label"]) for s in KIND.values()]
    h += [plt.Line2D([], [], color=INK2, lw=1.0, label="recipient unswapped (solid) / donor (dashed), condition colour")]
    fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout()
    fig.savefig(OUT / "appendix_fig11_swaps_full.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_swaps_gap():
    """Main text: each swap's change in S_beh on Load as a share of the 0%-25% gap (recipient baseline = 0, donor = 1).
    The CI is the paired-bootstrap CI of the change divided by the point-estimate gap (gap uncertainty not included)."""
    from genloss.distractor_load import RESULTS
    from scripts.distractor_load.plot_figures import TAGS
    paths = {m: RESULTS / TAGS[m] / "swaps/swaps.csv" for m in MODELS}
    models = [m for m, p in paths.items() if p.is_file()]
    if not models:
        return
    pairs = ((("p000", "p025"), "remove: 0% adapter ← 25% adapter"), (("p025", "p000"), "install: 25% adapter ← 0% adapter"))
    windows = (("early", "early\n1–9"), ("middle", "middle\n10–18"), ("late", "late\n19–28"), ("all", "all\n1–28"))
    bars = {"attention": dict(label="attention patterns swapped", fc=INK2, ec=INK2, off=-0.19),
            "weights": dict(label="LoRA weights swapped", fc=SURFACE, ec=INK2, off=0.19)}
    fig, axes = plt.subplots(len(models), 2, figsize=(DOUBLE, 1.95 * len(models) + 0.2), squeeze=False, sharey=True)
    for i, model in enumerate(models):
        R = [r for r in read_path(paths[model]) if r["domain"] == "load"]
        base = {c: rows_where(R, kind="baseline", recipient=c)[0]["S_beh"] for c in ("p000", "p025")}
        for j, ((rec, don), title) in enumerate(pairs):
            ax = axes[i, j]
            style(ax)
            ax.grid(False, axis="x")
            gap = base[don] - base[rec]
            ax.axhline(0, color=COND[rec]["color"], lw=1.0)
            ax.axhline(1, color=COND[don]["color"], lw=1.0, ls=(0, (4, 1.5)))
            for y, c in ((0, rec), (1, don)):
                ax.text(3.62, y, f"{COND[c]['short']}\nadapter", color=INK2, fontsize=6.5, va="center", ha="left", linespacing=1.0)
            for kind, b in bars.items():
                for x, (w, _) in enumerate(windows):
                    r = rows_where(R, kind=kind, recipient=rec, donor=don, window=w)[0]
                    f = r["dS_beh"] / gap
                    lo, hi = sorted((r["dS_beh_lo"] / gap, r["dS_beh_hi"] / gap))
                    ax.bar(x + b["off"], f, width=0.36, color=b["fc"], edgecolor=b["ec"], lw=0.8, zorder=2)
                    ax.errorbar(x + b["off"], f, yerr=[[f - lo], [hi - f]], color=INK, lw=0.7, capsize=1.5, zorder=3)
                    ax.text(x + b["off"], max(hi, 0) + 0.03, f"{abs(100 * f):.0f}" if round(100 * f) == 0 else f"{100 * f:.0f}", ha="center", va="bottom", fontsize=6.3, color=INK)
            ax.set_xticks(range(len(windows)), [lab for _, lab in windows])
            ax.set_xlim(-0.55, 4.1)
            ax.set_ylim(-0.1, 1.28)
            ax.set_title(f"{MODELS[model]}: {title}", color=INK)
            if j == 0:
                ax.set_ylabel("share of 0%–25% S_beh gap\nmoved by the swap (%)")
            pct(ax)
            if i == len(models) - 1:
                ax.set_xlabel("blocks swapped (window)")
    h = [plt.matplotlib.patches.Patch(facecolor=b["fc"], edgecolor=b["ec"], lw=0.8, label=b["label"]) for b in bars.values()]
    h += [plt.Line2D([], [], color=INK2, lw=1.0, label="recipient level (0, solid) / donor level (1, dashed)")]
    fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout()
    fig.savefig(OUT / "fig6_swaps.pdf", bbox_inches="tight")
    plt.close(fig)


# fig11 -----------------------------------------------------------------------------------------------------------

K_X = {0: 0, 1: 1, 2: 2, 4: 3, 8: 4, 16: 5}


def fig_truncation():
    from genloss.distractor_load import RESULTS
    from scripts.distractor_load.plot_figures import TAGS
    paths = {m: RESULTS / TAGS[m] / "svd_truncation/truncation.csv" for m in MODELS}
    models = [m for m, p in paths.items() if p.is_file()]
    if not models:
        return
    panels = (("load", "S_beh", "S_beh on load (95% CI)"), ("clean", "accuracy", "accuracy on clean (%)"), ("load", "accuracy", "accuracy on load (%)"))
    fig, axes = plt.subplots(len(panels), len(models), figsize=(DOUBLE * 0.75, 4.6), squeeze=False, sharey="row")
    for j, model in enumerate(models):
        R = read_path(paths[model])
        for i, (domain, metric, ylab) in enumerate(panels):
            ax = axes[i, j]
            style(ax)
            raw = rows_where(R, condition="raw", domain=domain)[0]
            for cond in ("p000", "p025"):
                full = rows_where(R, condition=cond, mode="full", domain=domain)[0]
                for mode, ls, filled in (("top", "-", True), ("random", (0, (3, 1.5)), False)):
                    sub = [raw] + sorted(rows_where(R, condition=cond, mode=mode, domain=domain), key=lambda r: r["k"]) + [full]
                    xx = np.array([K_X[int(r["k"])] for r in sub]) + (0.06 if mode == "random" else -0.06)
                    y = np.array([r[metric] for r in sub])
                    c = COND[cond]["color"]
                    if metric == "S_beh":
                        lo, hi = np.array([r["S_beh_lo"] for r in sub]), np.array([r["S_beh_hi"] for r in sub])
                        ax.errorbar(xx, y, yerr=[y - lo, hi - y], color=c, ls="none", lw=0.7, capsize=1.4, alpha=0.8)
                    ax.plot(xx, y, color=c, ls=ls, marker=COND[cond]["marker"], ms=3.5, mfc=c if filled else SURFACE, mec=c, mew=0.8)
            ax.set_xticks(list(K_X.values()), ["raw\n0", "1", "2", "4", "8", "full\n16"], fontsize=6.5)
            if metric == "accuracy":
                ax.set_ylim(0, 1)
                pct(ax)
            if i == 0:
                ax.set_title(MODELS[model], color=INK, fontsize=7)
            if i == len(panels) - 1:
                ax.set_xlabel("singular directions kept per matrix (k)")
            if j == 0:
                ax.set_ylabel(ylab)
    h = [plt.Line2D([], [], color=COND[c]["color"], marker=COND[c]["marker"], ms=3.5, label=COND[c]["label"]) for c in ("p000", "p025")]
    h += [plt.Line2D([], [], color=INK2, ls="-", marker="o", ms=3.5, label="top-k kept"),
          plt.Line2D([], [], color=INK2, ls=(0, (3, 1.5)), marker="o", mfc=SURFACE, ms=3.5, label="random k kept")]
    fig.legend(handles=h, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    fig.savefig(OUT / "appendix_fig12_svd_truncation.pdf", bbox_inches="tight")
    plt.close(fig)


# appendix_fig13 ---------------------------------------------------------------------------------------------------

DIRS = {"remove": dict(label="remove: 0% adapter \u2190 25% adapter's patterns", mfc=INK2, off=-0.14),
        "install": dict(label="install: 25% adapter \u2190 0% adapter's patterns", mfc=SURFACE, off=0.14)}
DIVERGE = plt.matplotlib.colors.LinearSegmentedColormap.from_list("div", ["#a0522d", "#f2f1ec", "#3b3a8f"])


def fig_head_localisation():
    """Head- and row-level swaps inside blocks 10-18 (contract distractor_load_v1_head_localisation.json).
    Left: exploration images, Stage A (query rows; single blocks). Middle: Stage B single-head screen. Right: Stage C on
    fresh confirmation images. Shares are relative to the full middle-window swap (100%)."""
    import json
    H = A / "head_localisation"
    if not (H / "stageA_summary.csv").is_file():
        return
    SA = read_path(H / "stageA_summary.csv")
    SB = read_path(H / "stageB_summary.csv") if (H / "stageB_summary.csv").is_file() else []
    SC = read_path(H / "stageC_summary.csv") if (H / "stageC_summary.csv").is_file() else []
    sel = json.loads((H / "selection.json").read_text())["models"] if (H / "selection.json").is_file() else {}
    models = [m for m in MODELS if rows_where(SA, model=m)]
    fig, axes = plt.subplots(len(models), 3, figsize=(DOUBLE, 2.7 * len(models) + 0.25), squeeze=False,
                             gridspec_kw=dict(width_ratios=[1.4, 1.0, 1.35]))
    for ax in axes[:, 2]:
        ax.sharey(axes[0, 0])
    for ax in axes[:, 0]:
        ax.sharey(axes[0, 0])

    def points(ax, R, cats, run_of):
        for x, c in enumerate(cats):
            for d, st in DIRS.items():
                r = rows_where(R, run=run_of(c), direction=d)
                if not r:
                    continue
                r = r[0]
                ax.errorbar(x + st["off"], r["rel_share"], yerr=[[r["rel_share"] - r["rel_lo"]], [r["rel_hi"] - r["rel_share"]]],
                            color=INK, lw=0.7, capsize=1.3, zorder=3, ls="none")
                ax.plot(x + st["off"], r["rel_share"], "o", ms=3.8, mfc=st["mfc"], mec=INK2, mew=0.8, zorder=4)
                if str(r.get("clean_flag")) == "True":
                    ax.text(x + st["off"], r["rel_hi"] + 0.04, "\u2020", ha="center", va="bottom", fontsize=6.5, color=INK)

    head_lim = max([0.05] + [abs(r["gap_share"]) for r in SB])  # one colour scale for both models
    for i, model in enumerate(models):
        R = rows_where(SA, model=model)
        ax = axes[i, 0]
        style(ax)
        ax.grid(False, axis="x")
        cats = ["image", "text", "final"] + [str(b) for b in range(10, 19)]
        points(ax, R, cats, lambda c: f"rows_{c}" if not c.isdigit() else f"block_{c}")
        ax.axhline(1, color=INK2, lw=0.8, ls=(0, (4, 1.5)))
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.axvline(2.5, color=MUTED, lw=0.6)
        ax.set_xticks(range(len(cats)), ["img", "txt", "last"] + [str(b) for b in range(10, 19)], fontsize=5.8)
        ax.set_xlim(-0.6, len(cats) - 0.4)
        ax.set_ylim(-0.12, 1.22)
        pct(ax)
        ax.set_ylabel("share of the full\nmiddle-window effect (%)")
        ax.set_title(f"{MODELS[model]}: rows and blocks", color=INK)
        if i == len(models) - 1:
            ax.set_xlabel("query rows (blocks 10\u201318)  |  single block")

        ax = axes[i, 1]
        RB = rows_where(SB, model=model)
        if RB and model in sel:
            blocks = sel[model]["selected_blocks"]
            M = np.zeros((len(blocks), 16))
            for r in RB:  # mean gap share over the two directions
                _, b, h = r["run"].split("_")
                M[blocks.index(int(b)), int(h)] += r["gap_share"] / 2
            lim = head_lim
            im = ax.imshow(M, cmap=DIVERGE, vmin=-lim, vmax=lim, aspect="auto")
            top8 = sel[model]["head_ranking"][:8]
            for b, h in top8:
                ax.add_patch(plt.Rectangle((h - 0.5, blocks.index(b) - 0.5), 1, 1, fill=False, ec=INK, lw=1.0))
            ax.set_yticks(range(len(blocks)), [f"block {b}" for b in blocks], fontsize=6.5)
            ax.set_xticks(range(0, 16, 3))
            ax.set_xlabel("query head")
            ax.set_title("single heads (exploration)", color=INK)
            cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.08, pad=0.32, aspect=25)
            cb.ax.tick_params(labelsize=6)
            cb.set_label("share of gap, mean of directions", fontsize=6)
            cb.ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.3g}%"))
            for sp in ax.spines.values():
                sp.set_visible(False)
        else:
            ax.axis("off")

        ax = axes[i, 2]
        RC = rows_where(SC, model=model)
        if RC and model in sel:
            style(ax)
            ax.grid(False, axis="x")
            s = sel[model]
            cats = [("window", "window"), (f"rows_{s['best_rows']}", f"{s['best_rows']} rows"), (f"block_{s['best_block']}", f"block {s['best_block']}"),
                    ("top1", "top 1 head"), ("top4", "top 4"), ("top8", "top 8"), ("top16", "top 16"),
                    ("rand8", "random 8"), ("rand16", "random 16"), ("minus_top8", "window \u2212 top 8"),
                    ("minus_top16", "window \u2212 top 16")]
            for x, (run, _) in enumerate(cats):
                for d, st in DIRS.items():
                    if run.startswith("rand"):
                        vals = [rows_where(RC, run=f"{run}_d{k}", direction=d)[0]["rel_share"] for k in range(5)]
                        ax.plot([x + st["off"]] * 5, vals, "o", ms=2.4, mfc=st["mfc"], mec=INK2, mew=0.6, alpha=0.8, zorder=4)
                        continue
                    r = rows_where(RC, run=run, direction=d)[0]
                    ax.errorbar(x + st["off"], r["rel_share"], yerr=[[r["rel_share"] - r["rel_lo"]], [r["rel_hi"] - r["rel_share"]]],
                                color=INK, lw=0.7, capsize=1.3, zorder=3, ls="none")
                    ax.plot(x + st["off"], r["rel_share"], "o", ms=3.8, mfc=st["mfc"], mec=INK2, mew=0.8, zorder=4)
                    if str(r.get("clean_flag")) == "True":
                        ax.text(x + st["off"], r["rel_hi"] + 0.04, "\u2020", ha="center", va="bottom", fontsize=6.5, color=INK)
            ax.axhline(1, color=INK2, lw=0.8, ls=(0, (4, 1.5)))
            ax.axhline(0.5, color=MUTED, lw=0.7, ls=(0, (1, 1.5)))
            ax.axhline(0, color=MUTED, lw=0.6)
            ax.set_xticks(range(len(cats)), [lab for _, lab in cats], fontsize=5.8, rotation=90)
            ax.set_xlim(-0.6, len(cats) - 0.4)
            ax.tick_params(labelleft=False)
            ax.set_title("fresh images: confirmation", color=INK)
        else:
            ax.axis("off")
    h = [plt.Line2D([], [], marker="o", ls="none", ms=4, mfc=st["mfc"], mec=INK2, label=st["label"]) for st in DIRS.values()]
    h += [plt.Line2D([], [], color=INK2, lw=0.8, ls=(0, (4, 1.5)), label="full middle window (100%)"),
          plt.Line2D([], [], color=MUTED, lw=0.7, ls=(0, (1, 1.5)), label="50% criterion")]
    fig.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.06), fontsize=6.5)
    fig.tight_layout()
    fig.savefig(OUT / "appendix_fig13_head_localisation.pdf", bbox_inches="tight")
    plt.close(fig)


def _save_with_preview(save):
    """--preview DIR: also write a PNG of every figure (for checking the layout without a PDF viewer)."""
    out = Path(sys.argv[sys.argv.index("--preview") + 1])
    out.mkdir(parents=True, exist_ok=True)

    def both(self, fname, **kw):
        save(self, fname, **kw)
        save(self, out / (Path(fname).stem + ".png"), dpi=200, **kw)
    return both


def main():
    if "--preview" in sys.argv:
        plt.Figure.savefig = _save_with_preview(plt.Figure.savefig)
    fig_fates()
    fig_swaps()
    fig_swaps_gap()
    fig_truncation()
    fig_head_localisation()


if __name__ == "__main__":
    main()
