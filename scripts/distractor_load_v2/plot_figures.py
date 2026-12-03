#!/usr/bin/env python3
"""Paper figures for the v2 study (PDF, embedded TrueType, 6.75 in double-column width); style in style.py.

Seeds: every estimate exists per training seed. Lines are the mean of the two seeds; shaded bands are the envelope of
the two seeds' 95% CIs (so a band also shows seed disagreement); dose plots draw each seed as its own point (seed 42
filled, seed 43 open) with its CI. The raw model has no seed.

fig1_headline                  d1-test S_beh, final-norm S and target SNR vs training dose, d1- and d2-trained, per model
fig3_shortcut_depth            S and S_rsa vs relative depth (raw, 0%, 5 / 25 / 100% d1), per model
fig4_lattice_qwen              Qwen3-VL-2B lattice (raw / 0% / 100% d1 x three depths), seed 42
fig5_edits                     RQ4: change in S_beh from removing / adding the distractor component vs depth
fig7_d2_vs_d1                  RQ5: two colours vs one at the same k (behaviour, transfer, representation)
fig8_zero_target               t = 0 images: how often a non-zero count is given, per test set and training condition
appendix_fig01_behaviour       accuracy per test set, over-counting and S_beh vs dose
appendix_fig02_s_decomposition cos(b_t, b_k) and gain vs depth
appendix_fig03-05_lattice_*    full lattice per model;  appendix_fig06-08_raw_frame_*  every condition in the raw plane
appendix_fig09_plane_accounting   real vs shuffled-label planes; plane variance vs depth
appendix_fig10_total_count_fit    total-count-only distance model vs depth
appendix_fig11_d2_depth        S on d2 vs d1 and per-colour S vs depth, all conditions
fig2_stimuli: plot_dataset_examples.py; fig6_swaps and appendix_fig12-15: plot_mechanism.py.

Usage: python scripts/distractor_load_v2/plot_figures.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from style import (A, D1_RAMP, D2_RAMP, DOSE_PCT, DOSE_X, DOUBLE, GRID, INK, INK2, MARK, MODEL_LABEL, MODEL_ORDER, MUTED, ROOT,  # noqa: E402
                   SURFACE, cond_style, depth, dose_axis, pct, plt, read, save, style)

sys.path.insert(0, str(ROOT / "src"))
from genloss.distractor_load_v2 import K_BINS, RESULTS, SEEDS, T_BINS, edit_layers, model_spec  # noqa: E402

DEPTH_CONDS = ["raw", "p000", "d1_p005", "d1_p025", "d1_p100"]
LATTICE_CONDS = ["raw", "p000", "d1_p100"]
T_RAMP = ["#a99ff0", "#8578e6", "#6250d6", "#4636a8", "#2b1f73"]
GHOST = "#c3c2b7"


def models_in(rows):
    return [m for m in MODEL_ORDER if any(r["model"] == m for r in rows)]


def seeds_of(cond):
    return ["raw"] if cond == "raw" else SEEDS


def sel(rows, **kw):
    return [r for r in rows if all((r.get(k) == v) or (isinstance(v, (int, float)) and r.get(k) == float(v)) for k, v in kw.items())]


def n_blocks(rows, model):
    return max(int(r["layer"].split("_")[1]) for r in rows if r["model"] == model and str(r["layer"]).startswith("block"))


def profile(rows, model, cond, metric, seed):
    sub = [r for r in sel(rows, model=model, condition=cond) if r["seed"] == (seed if cond != "raw" else "raw")]
    if not sub:
        return None
    n = n_blocks(rows, model)
    x = np.array([depth(r["layer"], n) for r in sub])
    o = np.argsort(x)
    get = lambda m: np.array([r.get(m, np.nan) if r.get(m, "") != "" else np.nan for r in sub], float)[o]  # noqa: E731
    return x[o], get(metric), get(f"{metric}_lo"), get(f"{metric}_hi")


def seed_profile(rows, model, cond, metric):
    """Seed-mean profile and the envelope of the seeds' CIs (or of the seed values when no CI exists)."""
    ps = [p for p in (profile(rows, model, cond, metric, s) for s in seeds_of(cond)) if p is not None]
    if not ps:
        return None
    x = ps[0][0]
    Y = np.array([p[1] for p in ps])
    lo = np.array([p[2] for p in ps])
    hi = np.array([p[3] for p in ps])
    if np.isnan(lo).all():
        lo, hi = Y, Y
    return x, Y.mean(0), np.nanmin(lo, 0), np.nanmax(hi, 0), len(ps)


def depth_lines(ax, rows, model, metric, conds, ci=True):
    for i, c in sorted(enumerate(conds), key=lambda ic: ic[1] == "raw"):
        p = seed_profile(rows, model, c, metric)
        if p is None:
            continue
        x, y, lo, hi, _ = p
        s = cond_style(c)
        if ci and np.isfinite(lo).any():
            ax.fill_between(x, lo, hi, color=s["color"], alpha=0.10, lw=0)
        ax.plot(x, y, color=s["color"], ls=s["ls"], marker=s["marker"], ms=3, markevery=(i % 4, 4),
                mfc=SURFACE if c == "raw" else s["color"], mec=s["color"] if c == "raw" else SURFACE, mew=0.6,
                lw=1.6 if c == "raw" else 1.3, zorder=4 if c == "raw" else 2)


def cond_handles(conds):
    out = []
    for c in conds:
        s = cond_style(c)
        out.append(plt.Line2D([], [], color=s["color"], ls=s["ls"], marker=s["marker"], ms=3.5,
                              mfc=SURFACE if c == "raw" else s["color"], mec=s["color"], label=s["label"]))
    return out


def dose_value(rows, model, cond, seed, metric, **kw):
    r = sel(rows, model=model, condition=cond, **kw)
    r = [x for x in r if x["seed"] == (seed if cond != "raw" else "raw")]
    if not r:
        return np.nan, np.nan, np.nan
    r = r[0]
    g = lambda m: float(r[m]) if r.get(m, "") not in ("", None) else np.nan  # noqa: E731
    return g(metric), g(f"{metric}_lo"), g(f"{metric}_hi")


def dose_series(ax, rows, model, metric, src, ci=True, **kw):
    """One source's dose curve (p000 shared), seed points with CIs and a seed-mean line; raw as its own point."""
    ramp = D1_RAMP if src == "d1" else D2_RAMP
    ls = "-" if src == "d1" else (0, (4, 1.5))
    off = -0.022 if src == "d1" else 0.022
    xs, means = [], []
    for c, xkey in [("p000", "p000")] + [(f"{src}_p{p:03d}", p) for p in DOSE_PCT]:
        vals = []
        for si, s in enumerate(SEEDS):
            y, lo, hi = dose_value(rows, model, c, s, metric, **kw)
            if np.isnan(y):
                continue
            x = DOSE_X[xkey] + off + (si - 0.5) * 0.03
            col = ramp[xkey] if xkey != "p000" else cond_style("p000")["color"]
            if ci and np.isfinite(lo):
                ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], color=col, lw=0.7, capsize=1.2, zorder=2)
            ax.plot(x, y, marker=MARK.get(xkey, "o"), ms=3.6, ls="none", mfc=col if si == 0 else SURFACE, mec=col,
                    mew=0.8, zorder=3)
            vals.append(y)
        if vals:
            xs.append(DOSE_X[xkey] + off)
            means.append(np.mean(vals))
    if len(xs) > 1:
        ax.plot(xs[1:], means[1:], color=ramp[25], ls=ls, lw=1.0, zorder=1)
        ax.plot(xs[:2], means[:2], color=ramp[25], ls=ls, lw=1.0, zorder=1, alpha=0.4)


def raw_point(ax, rows, model, metric, ci=True, **kw):
    y, lo, hi = dose_value(rows, model, "raw", "raw", metric, **kw)
    if np.isnan(y):
        return
    if ci and np.isfinite(lo):
        ax.errorbar(DOSE_X["raw"], y, yerr=[[y - lo], [hi - y]], color=INK2, lw=0.7, capsize=1.2)
    ax.plot(DOSE_X["raw"], y, "o", ms=4, mfc=SURFACE, mec=INK2, mew=0.9)
    ax.axhline(y, color=INK2, lw=0.5, ls=(0, (1, 1.5)), zorder=0)


def source_handles():
    return [plt.Line2D([], [], color=INK2, marker="o", ms=4, mfc=SURFACE, ls="none", label="raw model"),
            plt.Line2D([], [], color=cond_style("p000")["color"], marker="o", ms=4, ls="none", label="0% (d0 only)"),
            plt.Line2D([], [], color=D1_RAMP[25], ls="-", marker="s", ms=4, label="trained with d1 (one colour)"),
            plt.Line2D([], [], color=D2_RAMP[25], ls=(0, (4, 1.5)), marker="s", ms=4, label="trained with d2 (two colours)"),
            plt.Line2D([], [], color=INK2, marker="s", ms=4, ls="none", mfc=INK2, label="seed 42"),
            plt.Line2D([], [], color=INK2, marker="s", ms=4, ls="none", mfc=SURFACE, label="seed 43")]


def final_rows(G):
    return [r for r in G if r["layer"] == "final_norm"]


# figures ---------------------------------------------------------------------------------------------------------

def fig_headline(G, B):
    models = models_in(B)
    panels = (("S_beh", "Answers: S_beh on d1", "shortcut index (95% CI)\n0 = ignored, 1 = counted as target", "beh"),
              ("S", "Readout state: S at final norm", "S (95% CI)", "geo"),
              ("snr_t", "Readout state: target code", "target SNR at final norm\n(d′ per count)", "geo"))
    fig, axes = plt.subplots(len(models), 3, figsize=(DOUBLE, 1.75 * len(models) + 0.3), squeeze=False, sharex=True)
    F = final_rows(G)
    for i, model in enumerate(models):
        for j, (metric, title, ylab, kind) in enumerate(panels):
            ax = axes[i, j]
            style(ax)
            ax.axhline(0, color=MUTED, lw=0.6, ls=":")
            rows, kw = (B, dict(domain="d1")) if kind == "beh" else (F, {})
            raw_point(ax, rows, model, metric, ci=(metric != "snr_t"), **kw)
            for src in ("d1", "d2"):
                dose_series(ax, rows, model, metric, src, ci=(metric != "snr_t"), **kw)
            dose_axis(ax, label="% distractor images in training (log)" if i == len(models) - 1 else None)
            if i == 0:
                ax.set_title(title, color=INK)
            ax.set_ylabel(f"{MODEL_LABEL[model]}\n{ylab}" if j == 0 else ylab, fontsize=6.8)
    fig.legend(handles=source_handles(), loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.02), fontsize=6.5,
               handlelength=1.6, columnspacing=0.8)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "fig1_headline")


def fig_behaviour(B):
    models = models_in(B)
    cols = (("accuracy", "d0", "accuracy, d0 (%)"), ("accuracy", "d1", "accuracy, d1 (%)"),
            ("accuracy", "d2", "accuracy, d2 (%)"), ("accuracy", "fixed_total", "accuracy, fixed total (%)"),
            ("signed_error", "d1", "mean(answer − t), d1"), ("S_beh", "d1", "S_beh on d1 (95% CI)"))
    fig, axes = plt.subplots(len(models), len(cols), figsize=(DOUBLE * 1.25, 1.6 * len(models) + 0.3), squeeze=False,
                             sharex=True, sharey="col")
    for i, model in enumerate(models):
        for j, (metric, dom, ylab) in enumerate(cols):
            ax = axes[i, j]
            style(ax)
            raw_point(ax, B, model, metric, domain=dom)
            for src in ("d1", "d2"):
                dose_series(ax, B, model, metric, src, domain=dom)
            if metric == "accuracy":
                pct(ax)
            else:
                ax.axhline(0, color=MUTED, lw=0.6, ls=":")
            dose_axis(ax, label="% distractor data" if i == len(models) - 1 else None)
            if i == 0:
                ax.set_title(ylab, color=INK, fontsize=7)
            if j == 0:
                ax.set_ylabel(MODEL_LABEL[model])
    fig.legend(handles=source_handles(), loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.03), fontsize=6.5)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "appendix_fig01_behaviour")


def fig_shortcut_depth(G):
    models = models_in(G)
    rows = (("S", "S, encoding axes (95% CI)"), ("S_rsa", "S_rsa, axis-free"))
    fig, axes = plt.subplots(2, len(models), figsize=(DOUBLE, 3.8), squeeze=False, sharex=True, sharey="row")
    for i, (metric, ylab) in enumerate(rows):
        for j, model in enumerate(models):
            ax = axes[i, j]
            style(ax)
            for y0 in (0, 1):
                ax.axhline(y0, color=MUTED, lw=0.6, ls=":")
            depth_lines(ax, G, model, metric, DEPTH_CONDS)
            if i == 0:
                ax.set_title(MODEL_LABEL[model], color=INK)
            else:
                ax.set_xlabel("relative depth (final norm = 1)")
            if j == 0:
                ax.set_ylabel(ylab)
    fig.legend(handles=cond_handles(DEPTH_CONDS), loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout()
    save(fig, "fig3_shortcut_depth")


def fig_s_decomposition(Lst):
    models = models_in(Lst)
    conds = ["raw", "p000", "d1_p025", "d2_p025", "d1_p100", "d2_p100"]
    fig, axes = plt.subplots(2, len(models), figsize=(DOUBLE, 3.7), squeeze=False, sharex=True, sharey="row")
    for j, model in enumerate(models):
        for i, (metric, name) in enumerate((("cos", "cos(b_t, b_k)\nalignment of the two codes"),
                                            ("gain", "|b_k| / |b_t|\nrelative distractor-code strength"))):
            ax = axes[i, j]
            style(ax)
            ax.axhline(0, color=MUTED, lw=0.6, ls=":")
            depth_lines(ax, Lst, model, metric, conds, ci=(metric == "cos"))
            if i == 0:
                ax.set_title(MODEL_LABEL[model], color=INK)
            if j == 0:
                ax.set_ylabel(name)
            if i == 1:
                ax.set_xlabel("relative depth (final norm = 1)")
    fig.legend(handles=cond_handles(conds), loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.04), fontsize=6.5)
    fig.tight_layout()
    save(fig, "appendix_fig02_s_decomposition")


def fig_total_fit(G):
    models = models_in(G)
    fig, axes = plt.subplots(1, len(models), figsize=(DOUBLE, 2.2), squeeze=False, sharey=True)
    for ax, model in zip(axes[0], models):
        style(ax)
        for y0 in (0, 1):
            ax.axhline(y0, color=MUTED, lw=0.6, ls=":")
        depth_lines(ax, G, model, "r2_total", DEPTH_CONDS, ci=False)
        ax.set_ylim(-0.6, 1.05)
        ax.set_title(MODEL_LABEL[model], color=INK)
        ax.set_xlabel("relative depth (final norm = 1)")
    axes[0, 0].set_ylabel("R² of a total-count-only\ndistance model")
    fig.legend(handles=cond_handles(DEPTH_CONDS), loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    save(fig, "appendix_fig10_total_count_fit")


def fig_d2_depth(G):
    """S on d2 minus S on d1 (same ids) and per-colour S on d2, vs depth."""
    models = models_in(G)
    conds = ["raw", "p000", "d1_p025", "d2_p025", "d1_p100", "d2_p100"]
    rows = (("S_d2", "S on d2 (total k, 95% CI)"), ("dS_d2_d1", "S(d2) − S(d1), same ids\n(95% CI)"),
            ("S_d2_k1", "d2: S of the d1-colour\nsquares (k1)"), ("S_d2_k2", "d2: S of the recoloured\nsquares (k2)"))
    fig, axes = plt.subplots(len(rows), len(models), figsize=(DOUBLE, 6.4), squeeze=False, sharex=True, sharey="row")
    for i, (metric, ylab) in enumerate(rows):
        for j, model in enumerate(models):
            ax = axes[i, j]
            style(ax)
            ax.axhline(0, color=MUTED, lw=0.6, ls=":")
            depth_lines(ax, G, model, metric, conds, ci=metric in ("S_d2", "dS_d2_d1"))
            if i == 0:
                ax.set_title(MODEL_LABEL[model], color=INK)
            if i == len(rows) - 1:
                ax.set_xlabel("relative depth (final norm = 1)")
            if j == 0:
                ax.set_ylabel(ylab)
    fig.legend(handles=cond_handles(conds), loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.03), fontsize=6.5)
    fig.tight_layout()
    save(fig, "appendix_fig11_d2_depth")


def fig_d2_vs_d1(G, B):
    """RQ5: (a) paired d2 - d1 difference in S_beh per condition; (b) transfer: accuracy on d1 and d2 test of d1- vs
    d2-trained adapters at each dose; (c) raw model's representational S on d2 vs d1 along depth."""
    models = models_in(B)
    conds = ["raw", "p000"] + [f"{s}_p{p:03d}" for s in ("d1", "d2") for p in DOSE_PCT]
    fig, axes = plt.subplots(len(models), 3, figsize=(DOUBLE, 1.85 * len(models) + 0.35), squeeze=False,
                             gridspec_kw=dict(width_ratios=[1.5, 1.2, 1.0]))
    for i, model in enumerate(models):
        ax = axes[i, 0]
        style(ax)
        ax.axhline(0, color=MUTED, lw=0.7)
        for x, c in enumerate(conds):
            s = cond_style(c)
            for si, seed in enumerate(seeds_of(c)):
                y, lo, hi = dose_value(B, model, c, seed, "dS_beh_d2_d1", domain="d2")
                if np.isnan(y):
                    continue
                xx = x + (0 if c == "raw" else (si - 0.5) * 0.28)
                ax.errorbar(xx, y, yerr=[[y - lo], [hi - y]], color=s["color"], lw=0.8, capsize=1.3)
                ax.plot(xx, y, marker=s["marker"], ms=3.6, ls="none", mfc=s["color"] if (si == 0 and c != "raw") else SURFACE,
                        mec=s["color"], mew=0.8)
        ax.set_xticks(range(len(conds)), ["raw", "0%"] + [f"{p}" for p in DOSE_PCT] * 2, fontsize=6)
        ax.axvline(1.5, color=GRID, lw=0.8)
        ax.axvline(6.5, color=GRID, lw=0.8)
        ax.set_ylabel(f"{MODEL_LABEL[model]}\nS_beh(d2) − S_beh(d1)", fontsize=6.8)
        if i == 0:
            ax.set_title("(a) two colours vs one, same images", color=INK, fontsize=7.2)
        if i == len(models) - 1:
            ax.set_xlabel("training: raw | 0% | d1 doses (%) | d2 doses (%)", fontsize=6.5)
        ax = axes[i, 1]
        style(ax)
        for test, mk in (("d1", "o"), ("d2", "s")):
            for src in ("d1", "d2"):
                ramp = D1_RAMP if src == "d1" else D2_RAMP
                xs = [DOSE_X[p] for p in DOSE_PCT]
                ys = [np.nanmean([dose_value(B, model, f"{src}_p{p:03d}", s, "accuracy", domain=test)[0] for s in SEEDS])
                      for p in DOSE_PCT]
                ax.plot(xs, ys, color=ramp[25], ls="-" if test == "d1" else (0, (1, 1.2)), marker=mk, ms=3.2,
                        mfc=ramp[25] if src == "d1" else SURFACE, mec=ramp[25], mew=0.8, lw=1.0)
        ax.set_xticks([DOSE_X[p] for p in DOSE_PCT], list(map(str, DOSE_PCT)), fontsize=6.5)
        pct(ax)
        if i == 0:
            ax.set_title("(b) transfer: accuracy by test set", color=INK, fontsize=7.2)
        if i == len(models) - 1:
            ax.set_xlabel("% distractor data (log)")
        ax = axes[i, 2]
        style(ax)
        ax.axhline(0, color=MUTED, lw=0.6, ls=":")
        for metric, ls, col in (("S", "-", INK2), ("S_d2", (0, (4, 1.5)), D2_RAMP[50])):
            p = seed_profile(G, model, "raw", metric)
            if p is None:
                continue
            x, y, lo, hi, _ = p
            ax.fill_between(x, lo, hi, color=col, alpha=0.12, lw=0)
            ax.plot(x, y, color=col, ls=ls, lw=1.3)
        if i == 0:
            ax.set_title("(c) raw model: S on d1 vs d2", color=INK, fontsize=7.2)
        if i == len(models) - 1:
            ax.set_xlabel("relative depth")
    h = [plt.Line2D([], [], color=D1_RAMP[25], marker="o", ms=3.5, label="d1-trained"),
         plt.Line2D([], [], color=D2_RAMP[25], marker="o", ms=3.5, mfc=SURFACE, label="d2-trained"),
         plt.Line2D([], [], color=INK2, ls="-", marker="o", ms=3, mfc=SURFACE, label="(b) tested on d1"),
         plt.Line2D([], [], color=INK2, ls=(0, (1, 1.2)), marker="s", ms=3, mfc=SURFACE, label="(b) tested on d2"),
         plt.Line2D([], [], color=INK2, ls="-", label="(c) S on d1"),
         plt.Line2D([], [], color=D2_RAMP[50], ls=(0, (4, 1.5)), label="(c) S on d2")]
    fig.legend(handles=h, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.03), fontsize=6.3, columnspacing=0.8)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "fig7_d2_vs_d1")


def fig_zero_target(B):
    models = models_in(B)
    tests = (("d0", "d0 (blank image)", "o", INK), ("d1", "d1", "s", D1_RAMP[50]), ("d2", "d2", "D", D2_RAMP[50]),
             ("fixed_total", "fixed total", "^", INK2))
    conds = ["raw", "p000"] + [f"{s}_p{p:03d}" for s in ("d1", "d2") for p in (5, 25, 100)]
    fig, axes = plt.subplots(1, len(models), figsize=(DOUBLE, 2.3), squeeze=False, sharey=True)
    for ax, model in zip(axes[0], models):
        style(ax)
        for k, (dom, _, mk, col) in enumerate(tests):
            for x, c in enumerate(conds):
                vals = [dose_value(B, model, c, s, "p_pos_t0", domain=dom)[0] for s in seeds_of(c)]
                vals = [v for v in vals if np.isfinite(v)]
                if not vals:
                    continue
                xx = x + (k - 1.5) * 0.17
                ax.plot([xx] * len(vals), vals, marker=mk, ls="none", ms=3.2, mfc=col, mec=col, alpha=0.8)
        ax.set_xticks(range(len(conds)), ["raw", "0%", "d1 5", "d1 25", "d1 100", "d2 5", "d2 25", "d2 100"],
                      rotation=90, fontsize=6.3)
        ax.set_ylim(-0.03, 1.03)
        pct(ax)
        ax.set_title(MODEL_LABEL[model], color=INK)
    axes[0, 0].set_ylabel("t = 0 images answered\nwith a non-zero count (%)")
    h = [plt.Line2D([], [], marker=mk, ls="none", ms=4, mfc=col, mec=col, label=lab) for _, lab, mk, col in tests]
    fig.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    save(fig, "fig8_zero_target")


def fig_edits():
    models = [m for m in MODEL_ORDER if any((RESULTS / model_spec(m)["model_tag"] / f"interventions/seed_{s}/d1.csv").exists()
                                            for s in SEEDS)]
    if not models:
        return
    plan = (("p000", "remove", "remove, 0% adapter"), ("d1_p100", "add", "add, 100% d1 adapter"),
            ("d2_p100", "add", "add, 100% d2 adapter"))
    fig, axes = plt.subplots(len(models), 3, figsize=(DOUBLE, 1.9 * len(models) + 0.3), squeeze=False, sharey=True)
    for i, model in enumerate(models):
        R = []
        for s in SEEDS:
            p = RESULTS / model_spec(model)["model_tag"] / f"interventions/seed_{s}/d1.csv"
            if p.exists():
                R += read(p)
        for j, (cond, mode, title) in enumerate(plan):
            ax = axes[i, j]
            style(ax)
            ax.axhline(0, color=MUTED, lw=0.6, ls=":")
            st = cond_style(cond)
            for off, (tag, col, ls, mk) in zip((-0.01, 0, 0.01), ((mode, st["color"], st["ls"], st["marker"]),
                                                                  ("random", INK2, "-", "^"),
                                                                  (f"{mode}_shuffled", MUTED, (0, (1, 1.2)), "v"))):
                for si, s in enumerate(SEEDS):
                    sub = sorted([r for r in R if r["condition"] == cond and r["mode"] == tag and r["seed"] == s],
                                 key=lambda r: r["depth"])
                    if not sub:
                        continue
                    x = np.array([r["depth"] for r in sub]) + off + (si - 0.5) * 0.006
                    y = np.array([r["dS_beh"] for r in sub])
                    err = [y - np.array([r["dS_beh_lo"] for r in sub]), np.array([r["dS_beh_hi"] for r in sub]) - y]
                    ax.errorbar(x, y, yerr=err, color=col, ls=ls, marker=mk, ms=3.2, capsize=1.5, lw=1.0,
                                mfc=col if si == 0 else SURFACE, mec=col)
            base = [r["S_beh"] for r in R if r["condition"] == cond and r["mode"] == "none"]
            ax.set_title(f"{MODEL_LABEL[model]}: {title}\n(unedited S_beh = " + " / ".join(f"{b:.2f}" for b in base) + ")",
                         color=INK, fontsize=7)
            if i == len(models) - 1:
                ax.set_xlabel("relative depth of the edit")
            if j == 0:
                ax.set_ylabel("Δ S_beh vs unedited (95% CI)")
    h = [plt.Line2D([], [], color=INK, marker="o", ms=3.5, label="edit (condition colour)"),
         plt.Line2D([], [], color=INK2, marker="^", ms=3.5, label="random direction, same norm"),
         plt.Line2D([], [], color=MUTED, ls=(0, (1, 1.2)), marker="v", ms=3.5, label="edit with shuffled k"),
         plt.Line2D([], [], color=INK2, marker="o", ls="none", ms=3.5, mfc=INK2, label="seed 42"),
         plt.Line2D([], [], color=INK2, marker="o", ls="none", ms=3.5, mfc=SURFACE, label="seed 43")]
    fig.legend(handles=h, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "fig5_edits")


# lattices --------------------------------------------------------------------------------------------------------

def lattice_picks(V, cond="raw"):
    layers = sorted({k.split("|")[1] for k in V.files if k.startswith(f"{cond}|")},
                    key=lambda s: 1e9 if s == "final_norm" else int(s.split("_")[1]))
    n = len(layers) - 1
    return [layers[int(round(f * n)) - 1] for f in (0.3, 0.6)] + ["final_norm"], n


def lattice_frame(grids, box=1.25, top=0.0):
    pts = np.concatenate([g.reshape(-1, 2) for g in grids])
    pts = pts[~np.isnan(pts).any(1)]
    lo, hi = pts.min(0), pts.max(0)
    hi[1] += top * (hi[1] - lo[1])
    mid, span = (lo + hi) / 2, (hi - lo) * 1.1
    span = np.maximum(span, [span[1] * box, span[0] / box])
    return (mid[0] - span[0] / 2, mid[0] + span[0] / 2), (mid[1] - span[1] / 2, mid[1] + span[1] / 2)


def draw_lattice(ax, g, ramp=T_RAMP, lw=1.3, arrows=True, zorder=2):
    for kb in range(g.shape[1]):
        ax.plot(g[:, kb, 0], g[:, kb, 1], color=GHOST, lw=0.7, ls=(0, (1.5, 1.5)), zorder=zorder - 1)
    for tb in range(g.shape[0]):
        c = ramp[tb] if isinstance(ramp, list) else ramp
        ax.plot(g[tb, :, 0], g[tb, :, 1], color=c, lw=lw, zorder=zorder, solid_capstyle="round")
        if arrows and np.isfinite(g[tb, -2:]).all():
            ax.plot(g[tb, 0, 0], g[tb, 0, 1], "o", ms=3.2, mfc=SURFACE, mec=c, mew=1.0, zorder=zorder + 1)
            ax.annotate("", xy=g[tb, -1], xytext=g[tb, -2], zorder=zorder + 1,
                        arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", color=c, lw=lw, shrinkA=0, shrinkB=0))


def lattice_panel(ax, cond, layer, n, i, j, nrows, xlim, ylim, note):
    style(ax)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.text(0.03, 0.97, note, transform=ax.transAxes, ha="left", va="top", fontsize=6.2, color=INK, linespacing=1.35,
            bbox=dict(boxstyle="round,pad=0.25", fc=SURFACE, ec="none", alpha=0.9), zorder=10)
    ax.spines["left"].set_color(cond_style(cond)["color"])
    ax.spines["left"].set_linewidth(2.2)
    if i == 0:
        name = "final norm" if layer == "final_norm" else f"block {int(layer.split('_')[1])}"
        ax.set_title(f"{name} (depth {depth(layer, n):.2f})", color=INK)
    if j == 0:
        ax.set_ylabel(f"{cond_style(cond)['label']}\ndistractor axis ⊥ target", color=INK)
    if i == nrows - 1:
        ax.set_xlabel("target axis (units of one target)")


def lattice_legend(fig, extra=()):
    h = [plt.Line2D([], [], color=c, lw=1.3, label=f"t = {a}–{b}") for c, (a, b) in zip(T_RAMP, T_BINS)]
    h += [plt.Line2D([], [], color=INK2, lw=1.3, marker=">", ms=3.5, markevery=[1],
                      label=f"adding distractors (k {K_BINS[0][0]}–{K_BINS[0][1]} → {K_BINS[-1][0]}–{K_BINS[-1][1]})"),
          plt.Line2D([], [], color=GHOST, lw=0.7, ls=(0, (1.5, 1.5)), label="fixed distractor bin"), *extra]
    fig.legend(handles=h, loc="upper center", ncol=len(h), bbox_to_anchor=(0.5, 1.025), handlelength=1.6,
               columnspacing=1.0, fontsize=6.3)


def stat(Lst, model, cond, layer, seed):
    return next(r for r in Lst if r["model"] == model and r["condition"] == cond and r["layer"] == layer and r["seed"] == seed)


def fig_lattice(G, Lst, model, seed=42, main=False, file=None):
    path = A / f"lattice_plane_{model}_seed{seed}.npz"
    if not path.exists():
        return
    V = np.load(path)
    picks, n = lattice_picks(V)
    S = {(r["condition"], r["layer"]): r for r in G if r["model"] == model and r["seed"] in (seed, "raw")}
    fig, axes = plt.subplots(len(LATTICE_CONDS), len(picks), figsize=(DOUBLE, 5.6))
    for j, layer in enumerate(picks):
        xlim, ylim = lattice_frame([V[f"{c}|{layer}|mean"] for c in LATTICE_CONDS], top=0.2 if main else 0.95)
        for i, cond in enumerate(LATTICE_CONDS):
            r = S[(cond, layer)]
            note = f"S = {r['S']:.2f} [{r['S_lo']:.2f}, {r['S_hi']:.2f}]"
            if not main:
                q = stat(Lst, model, cond, layer, seed)
                note += (f"\ncos = {q['cos']:.2f} [{q['cos_lo']:.2f}, {q['cos_hi']:.2f}], gain = {q['gain']:.2f}"
                         f"\nplane: {100 * q['ve']:.0f}% of bin variance (best 2-D: {100 * q['ve_pc2']:.0f}%)")
            lattice_panel(axes[i, j], cond, layer, n, i, j, len(LATTICE_CONDS), xlim, ylim, note)
            draw_lattice(axes[i, j], V[f"{cond}|{layer}|mean"])
    lattice_legend(fig)
    fig.tight_layout(h_pad=0.6, w_pad=0.8)
    save(fig, file)


def fig_lattice_shared(Lst, model, file, seed=42):
    path = A / f"lattice_plane_{model}_seed{seed}.npz"
    if not path.exists():
        return
    V = np.load(path)
    picks, n = lattice_picks(V)
    fig, axes = plt.subplots(len(LATTICE_CONDS), len(picks), figsize=(DOUBLE, 5.8))
    for j, layer in enumerate(picks):
        xlim, ylim = lattice_frame([V[f"{c}|{layer}|shared"] for c in LATTICE_CONDS], top=0.3)
        for i, cond in enumerate(LATTICE_CONDS):
            q = stat(Lst, model, cond, layer, seed)
            note = ("raw model's own plane" if cond == "raw" else
                    f"angle to raw b_t: {q['ang_t']:.0f}° (raw split-half {q['ang_t_base']:.0f}°)\n"
                    f"angle to raw b_k: {q['ang_k']:.0f}° (raw split-half {q['ang_k_base']:.0f}°)")
            ax = axes[i, j]
            lattice_panel(ax, cond, layer, n, i, j, len(LATTICE_CONDS), xlim, ylim, note)
            if cond != "raw":
                draw_lattice(ax, V[f"raw|{layer}|shared"], ramp=GHOST, lw=1.0, arrows=False, zorder=1)
            draw_lattice(ax, V[f"{cond}|{layer}|shared"])
            if i == len(LATTICE_CONDS) - 1:
                ax.set_xlabel("raw model's target axis (raw units)")
    lattice_legend(fig, [plt.Line2D([], [], color=GHOST, lw=1.0, label="raw model (same frame)")])
    fig.tight_layout(h_pad=0.6, w_pad=0.8)
    save(fig, file)


def fig_plane_accounting(Lst, model="qwen2b", seed=42):
    path = A / f"lattice_plane_{model}_seed{seed}.npz"
    if not path.exists():
        return
    V = np.load(path)
    models = models_in(Lst)
    fig = plt.figure(figsize=(DOUBLE, 5.0))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.1, 1])
    layer = "final_norm"
    xlim, ylim = lattice_frame([V[f"{c}|{layer}|{v}"] for c in LATTICE_CONDS for v in ("mean", "shuffled")], top=0.3)
    for j, cond in enumerate(LATTICE_CONDS):
        ax = fig.add_subplot(gs[0, 2 * j:2 * j + 2])
        q = stat(Lst, model, cond, layer, seed)
        lattice_panel(ax, cond, layer, 1, 1, 1, 3, xlim, ylim,
                      f"between-bin variance in plane:\nreal {100 * q['ve']:.0f}%; shuffled labels "
                      f"{100 * q['ve_null_mean']:.0f}% (95th pct {100 * q['ve_null95']:.0f}%)")
        draw_lattice(ax, V[f"{cond}|{layer}|shuffled"], ramp=GHOST, lw=1.0, arrows=True, zorder=1)
        draw_lattice(ax, V[f"{cond}|{layer}|mean"])
        ax.set_title(f"{MODEL_LABEL[model]}: {cond_style(cond)['label']}", color=INK, fontsize=7)
        ax.set_ylabel("distractor axis ⊥ target" if j == 0 else "")
    conds = ["raw", "p000", "d1_p025", "d2_p025", "d1_p100", "d2_p100"]
    width = 6 // len(models)
    for j, m in enumerate(models):
        ax = fig.add_subplot(gs[1, width * j:width * (j + 1)])
        style(ax)
        depth_lines(ax, Lst, m, "ve", conds, ci=False)
        ceil = [seed_profile(Lst, m, c, "ve_pc2") for c in conds]
        nulls = [seed_profile(Lst, m, c, "ve_null95") for c in conds]
        ceil = [p for p in ceil if p is not None]
        nulls = [p for p in nulls if p is not None]
        x = ceil[0][0]
        ax.fill_between(x, 0, np.max([p[1] for p in nulls], 0), color=GRID, alpha=0.8, lw=0, zorder=0)
        ax.plot(x, np.max([p[1] for p in ceil], 0), color=INK, lw=0.9, ls=(0, (3, 2)), zorder=1)
        ax.set_ylim(0, 1)
        ax.set_title(MODEL_LABEL[m], color=INK)
        ax.set_xlabel("relative depth")
        if j == 0:
            ax.set_ylabel("held-out between-bin variance\nin the t/k plane (%)")
        pct(ax)
    h = cond_handles(conds) + [plt.Line2D([], [], color=INK, lw=0.9, ls=(0, (3, 2)), label="best 2-D plane"),
                               plt.matplotlib.patches.Patch(color=GRID, label="shuffled-label planes (95th pct)")]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.09), fontsize=6.3)
    lattice_legend(fig, [plt.Line2D([], [], color=GHOST, lw=1.0, label="plane fitted on shuffled (t, k)")])
    fig.tight_layout(h_pad=1.2)
    save(fig, "appendix_fig09_plane_accounting")


def main():
    G, B = read(A / "geometry_layers.csv"), read(A / "behaviour.csv")
    fig_headline(G, B)
    fig_behaviour(B)
    fig_shortcut_depth(G)
    fig_total_fit(G)
    fig_d2_depth(G)
    fig_d2_vs_d1(G, B)
    fig_zero_target(B)
    fig_edits()
    if (A / "lattice_stats.csv").exists():
        Lst = read(A / "lattice_stats.csv")
        fig_lattice(G, Lst, "qwen2b", main=True, file="fig4_lattice_qwen")
        for k, m in enumerate(MODEL_ORDER):
            fig_lattice(G, Lst, m, file=f"appendix_fig{3 + k:02d}_lattice_{m}_full")
            fig_lattice_shared(Lst, m, file=f"appendix_fig{6 + k:02d}_raw_frame_{m}")
        fig_plane_accounting(Lst)
        fig_s_decomposition(Lst)


if __name__ == "__main__":
    main()
