#!/usr/bin/env python3
"""Paper figures (PDF, embedded TrueType) for the distractor-load study; double-column width 6.75 in.

One visual identity per training condition across every figure: raw = grey dotted; 0 / 25 / 50 / 100% distractor
data = categorical slots 1-4 (blue, orange, aqua, yellow) in fixed order, each with its own line style and marker,
because four crossing lines exceed the palette's all-pairs colour budget and need a second encoding. Hue is used for
nothing else: test sets, metrics and controls are distinguished with neutral inks, line styles and markers.

File names follow the paper (captions live in paper/sections/*.tex, not inside the figures). Made here:
fig1_headline                      final-norm S_beh, S and target SNR (d' per count) vs training data, both models
fig3_shortcut_depth                S (95% CI) and axis-free S_rsa vs relative depth per condition (RQ1, RQ2)
fig4_lattice_qwen                  Qwen lattice (raw / 0% / 100% x block 8 / 17 / final norm), S only per panel
fig5_edits                         RQ4: change in S_beh from removing / adding the distractor component vs depth
appendix_fig01_behaviour           accuracy, over-counting and S_beh vs training data (one row per model)
appendix_fig02_s_decomposition     cos(b_t, b_k) and gain vs depth, the two factors of S
appendix_fig03/04_lattice_*_full   the lattice per model with cos, gain and plane-variance statistics per panel
appendix_fig05/06_raw_frame_*      every condition in the raw model's plane, per model
appendix_fig07_plane_accounting    real vs shuffled-label plane; plane variance vs depth
appendix_fig08_total_count_fit     fit of a total-count-only distance model vs depth
appendix_fig09_prompt_order        control: S vs depth per prompt order, and S_beh per condition and order
fig2_stimuli is made by plot_dataset_examples.py; fig6_swaps and appendix_fig10-12 by plot_mechanism.py.
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from genloss.distractor_load import T_BINS  # noqa: E402
A = ROOT / "results/distractor_load_v1/analysis"
OUT = A / "figures"
OUT.mkdir(parents=True, exist_ok=True)

INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
COND = {
    "raw": dict(label="raw model", short="raw", color=INK2, ls=(0, (1, 1.2)), marker="o"),
    "p000": dict(label="0% distractor data", short="0%", color=SERIES[0], ls="-", marker="o"),
    "p025": dict(label="25% distractor data", short="25%", color=SERIES[1], ls=(0, (4, 1.5)), marker="s"),
    "p050": dict(label="50% distractor data", short="50%", color=SERIES[2], ls=(0, (5, 1.5, 1, 1.5)), marker="^"),
    "p100": dict(label="100% distractor data", short="100%", color=SERIES[3], ls=(0, (8, 2)), marker="D"),
    # post-hoc low doses (configs/finetuning/distractor_load_v1_dose_extension.json): dose is ordinal, so one violet
    # ramp light -> dark (each step >= 17 OKLab dE from every colour above, adjacent steps >= 19; lightest 2.1:1 on
    # SURFACE), plus a distinct marker each as the second cue. Violet is otherwise used only for target-count bins in
    # the lattice figures, which never show these doses.
    "p002": dict(label="2% distractor data (post hoc)", short="2%", color="#c4a3e8", ls="-", marker="v"),
    "p005": dict(label="5% distractor data (post hoc)", short="5%", color="#8e44ad", ls="-", marker="P"),
    "p010": dict(label="10% distractor data (post hoc)", short="10%", color="#4a1a6b", ls="-", marker="X"),
}
CONDS = ["raw", "p000", "p025", "p050", "p100"]  # the locked study; every figure whose data cover only these
LOW = ["p002", "p005", "p010"]
ALL_DOSES = ["raw", "p000", "p002", "p005", "p010", "p025", "p050", "p100"]
# dose axis: log10(% distractor data); 0% sits behind an axis break, raw is set apart further left
DOSE_X = {"raw": -0.62, "p000": -0.18, "p002": np.log10(2), "p005": np.log10(5), "p010": 1.0, "p025": np.log10(25),
          "p050": np.log10(50), "p100": 2.0}
CAT_X = {"raw": 0.0, "p000": 1.4, "p025": 2.4, "p050": 3.4, "p100": 4.4}  # locked grid only: ordered categories
MODELS = {"qwen2b": "Qwen3-VL-2B", "internvl1b": "InternVL3.5-1B"}
TAGS = {"qwen2b": "Qwen3-VL-2B-Instruct", "internvl1b": "InternVL3_5-1B-HF"}
DOUBLE = 6.75

plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "lines.linewidth": 1.4, "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "DejaVu Sans", "legend.frameon": False,
})


def read(name):
    return read_path(A / name)


def read_path(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def depth(layer, n):
    return 1.0 if layer == "final_norm" else int(layer.split("_")[1]) / (n + 1)


def pct(ax, axis="y"):
    """Accuracies and shares of a whole are shown in percent in every figure; indices, R², slopes and SNR are not.
    The data stay proportions; only the tick labels change."""
    from matplotlib.ticker import FuncFormatter  # %g keeps small log-axis ticks (0.1%) instead of rounding to 0%
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.3g}%"))


def style(ax):
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def profile(rows, model, cond, metric):
    sub = [r for r in rows if r["model"] == model and r["condition"] == cond]
    n = max(int(r["layer"].split("_")[1]) for r in sub if r["layer"].startswith("block"))
    x = np.array([depth(r["layer"], n) for r in sub])
    o = np.argsort(x)
    get = lambda m: np.array([r.get(m, np.nan) for r in sub], float)[o]  # noqa: E731
    return x[o], get(metric), get(f"{metric}_lo"), get(f"{metric}_hi")


def cond_handles(conds=CONDS):
    return [plt.Line2D([], [], color=COND[c]["color"], ls=COND[c]["ls"], marker=COND[c]["marker"], ms=3.5,
                       mfc=SURFACE if c == "raw" else COND[c]["color"], mec=COND[c]["color"], label=COND[c]["label"])
            for c in conds]


def depth_lines(ax, G, model, metric, ci=True, conds=CONDS):
    """One line per condition with its fixed identity; markers staggered so overlapping curves stay legible."""
    for i, c in sorted(enumerate(conds), key=lambda ic: ic[1] == "raw"):
        s = COND[c]
        x, y, lo, hi = profile(G, model, c, metric)
        if ci and np.isfinite(lo).all():
            ax.fill_between(x, lo, hi, color=s["color"], alpha=0.08, lw=0)
        ax.plot(x, y, color=s["color"], ls=s["ls"], marker=s["marker"], ms=3, markevery=(i % 4, 4),
                mfc=SURFACE if c == "raw" else s["color"], mec=s["color"] if c == "raw" else SURFACE, mew=0.6,
                lw=1.6 if c == "raw" else None, zorder=4 if c == "raw" else 2)


def dose_axis(ax, conds=CONDS, label="% distractor images in training (log)", xmap=DOSE_X):
    """Dose axis. DOSE_X: log-spaced doses, an axis break between 0% and the first non-zero dose, raw set apart.
    CAT_X: the locked grid as ordered categories, for figures that show only raw, 0, 25, 50 and 100%."""
    ax.set_xticks([xmap[c] for c in conds], ["raw" if c == "raw" else str(int(c[1:])) for c in conds])
    ax.tick_params(axis="x", labelsize=6.5)
    if xmap is CAT_X:
        ax.axvline(0.7, color=GRID, lw=0.8)
        if label:
            ax.set_xlabel(label.replace(" (log)", ""))
        return
    ax.set_xlim(-0.85, 2.15)
    ax.axvline(-0.4, color=GRID, lw=0.8)
    for dx in (0.03, 0.08):  # break marks on the bottom spine between 0% and the log-scaled doses
        ax.plot([dx - 0.03, dx + 0.03], [-0.025, 0.025], transform=ax.get_xaxis_transform(), color=MUTED, lw=0.8,
                clip_on=False)
    if label:
        ax.set_xlabel(label)


def present(B, conds=ALL_DOSES):
    """Conditions with rows for every model (low doses appear once their analysis has been merged)."""
    return [c for c in conds if all(any(r["model"] == m and r["condition"] == c for r in B) for m in MODELS)]


def dose_legend(fig, conds, y=1.04):
    """Locked conditions in the first row, post-hoc low doses (if any) in the second."""
    lo = [c for c in conds if c in LOW]
    row = 0.15 / fig.get_figheight()  # one legend row, in figure units
    fig.legend(handles=cond_handles([c for c in conds if c not in LOW]), loc="upper center", ncol=5,
               bbox_to_anchor=(0.5, y + (row if lo else 0)))
    if lo:
        fig.legend(handles=cond_handles(lo), loc="upper center", ncol=len(lo), bbox_to_anchor=(0.5, y))


def series(B, model, metric, domain, conds=CONDS):
    return np.array([next(r[metric] for r in B if r["model"] == model and r["condition"] == c and r["domain"] == domain)
                     for c in conds], float)


def cond_points(ax, conds, y, lo=None, hi=None, marker=None, ls="-", line_color=INK2, off=0.0, xmap=DOSE_X):
    """Neutral connecting line over the trained doses, each point filled with its condition colour. The segment
    from 0% to the first non-zero dose crosses the axis break and is drawn faint."""
    x = np.array([xmap[c] for c in conds]) + off
    if xmap is CAT_X:  # no axis break: connect every trained dose
        tr = [i for i, c in enumerate(conds) if c != "raw"]
        ax.plot(x[tr], y[tr], color=line_color, ls=ls, lw=1.0, zorder=2)
    pos = [] if xmap is CAT_X else [i for i, c in enumerate(conds) if c not in ("raw", "p000")]
    ax.plot(x[pos], y[pos], color=line_color, ls=ls, lw=1.0, zorder=2)
    if "p000" in conds and pos:
        i0 = conds.index("p000")
        ax.plot(x[[i0, pos[0]]], y[[i0, pos[0]]], color=line_color, ls=ls, lw=1.0, zorder=2, alpha=0.45)
    for i, c in enumerate(conds):
        s = COND[c]
        if lo is not None:
            ax.errorbar(x[i], y[i], yerr=[[y[i] - lo[i]], [hi[i] - y[i]]], color=INK2, lw=0.8, capsize=1.8, zorder=2)
        ax.plot(x[i], y[i], marker=marker or s["marker"], ms=4.5, ls="none", zorder=3,
                mfc=SURFACE if c == "raw" else s["color"], mec=s["color"] if c == "raw" else INK2, mew=0.6)


def fill_handles(conds):
    return [plt.matplotlib.patches.Patch(facecolor=SURFACE if c == "raw" else COND[c]["color"],
                                         edgecolor=INK2 if c == "raw" else COND[c]["color"], lw=0.6,
                                         label="raw model" if c == "raw" else COND[c]["short"] + ("*" if c in LOW else ""))
            for c in conds]


def fig_behaviour(B):
    tests = (("clean", "clean test", "o", "-"), ("load", "load test", "s", (0, (4, 1.5))),
             ("fixed_total", "fixed-total test", "^", (0, (1, 1.2))))
    conds = present(B)
    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE, 3.6), sharex=True, sharey="col")
    for i, (model, label) in enumerate(MODELS.items()):
        for dom, _, mk, ls in tests:
            cond_points(axes[i, 0], conds, series(B, model, "accuracy", dom, conds), marker=mk, ls=ls)
        cond_points(axes[i, 1], conds, series(B, model, "signed_error", "load", conds), marker="s", ls=tests[1][3])
        y, lo, hi = (series(B, model, m, "load", conds) for m in ("S_beh", "S_beh_lo", "S_beh_hi"))
        cond_points(axes[i, 2], conds, y, lo, hi, marker="s", ls=tests[1][3])
        pct(axes[i, 0])
        for j, (title, yl) in enumerate((("Generated-answer accuracy", "accuracy (%)"),
                                         ("Over-counting, load test", "mean(answer − target)"),
                                         ("Distractors counted as targets, load test", "S_beh (95% CI)"))):
            ax = axes[i, j]
            style(ax)
            if j:
                ax.axhline(0, color=MUTED, lw=0.6, ls=":")
            if i == 0:
                ax.set_title(title, color=INK)
            ax.set_ylabel(f"{label}\n{yl}" if j == 0 else yl)
            dose_axis(ax, conds, label="% distractor images in training (log)" if i == 1 else None)
    h = [plt.Line2D([], [], color=INK2, ls=ls, lw=1.0, marker=mk, ms=3.5, mfc=SURFACE, label=name) for _, name, mk, ls in tests]
    fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.16))
    fig.legend(handles=fill_handles(conds), loc="upper center", ncol=len(conds), bbox_to_anchor=(0.5, 1.105),
               title="point fill: training data (* post-hoc low doses)", title_fontsize=7, handlelength=1.2,
               columnspacing=0.9)
    fig.tight_layout()
    fig.savefig(OUT / "appendix_fig01_behaviour.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_shortcut_depth(G):
    rows = (("S", "S, encoding axes (95% CI)\ndistractor effect on target axis"),
            ("S_rsa", "S_rsa, axis-free\n(from bin distances)"))
    conds = present(G)
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 3.7), sharex=True, sharey=True)
    for i, (metric, ylab) in enumerate(rows):
        for j, (model, label) in enumerate(MODELS.items()):
            ax = axes[i, j]
            style(ax)
            for y0 in (0, 1):
                ax.axhline(y0, color=MUTED, lw=0.6, ls=":")
            depth_lines(ax, G, model, metric, conds=conds)
            if i == 0:
                ax.set_title(label, color=INK)
            else:
                ax.set_xlabel("relative depth (final norm = 1)")
            if j == 0:
                ax.set_ylabel(ylab)
    dose_legend(fig, conds)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_shortcut_depth.pdf", bbox_inches="tight")
    plt.close(fig)


def final(G, model, cond, metric):
    r = next(r for r in G if r["model"] == model and r["condition"] == cond and r["layer"] == "final_norm")
    return r[metric], r.get(f"{metric}_lo", np.nan), r.get(f"{metric}_hi", np.nan)


def fig_headline(G, B):
    """Paper Fig. 1: answers vs readout representation at the final norm. Behaviour saturates at 25%; target SNR
    keeps rising. Both models on shared axes; model = marker and line style, training data = point fill."""
    panels = (("S_beh", "Answers: S_beh on Load", "shortcut index (95% CI)\n0 = ignored, 1 = counted as target"),
              ("S", "Readout state: S at final norm", None),
              ("snr_t", "Readout state: target code", "target SNR at final norm\n(d′ per count, point est.)"))
    mstyle = {"qwen2b": ("o", "-", -0.045), "internvl1b": ("s", (0, (4, 1.5)), 0.045)}
    conds = present(B)
    fig = plt.figure(figsize=(DOUBLE, 2.3))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 0.22, 1], wspace=0.1)
    a0 = fig.add_subplot(gs[0])
    axes = [a0, fig.add_subplot(gs[1], sharey=a0), fig.add_subplot(gs[3])]
    for ax, (metric, title, ylab) in zip(axes, panels):
        style(ax)
        ax.axhline(0, color=MUTED, lw=0.6, ls=":")
        for model, (mk, ls, off) in mstyle.items():
            if metric == "S_beh":
                y, lo, hi = (series(B, model, m, "load", conds) for m in ("S_beh", "S_beh_lo", "S_beh_hi"))
            else:
                y, lo, hi = np.array([final(G, model, c, metric) for c in conds], float).T
            ok = np.isfinite(lo).all()
            cond_points(ax, conds, y, lo if ok else None, hi if ok else None, marker=mk, ls=ls, off=off)
        dose_axis(ax, conds)
        ax.set_title(title, color=INK)
        if ylab:
            ax.set_ylabel(ylab)
    axes[1].tick_params(labelleft=False)
    axes[2].set_ylim(bottom=0)
    h = [plt.Line2D([], [], color=INK2, ls=ls, lw=1.0, marker=mk, ms=4, mfc=SURFACE, label=MODELS[m])
         for m, (mk, ls, _) in mstyle.items()]
    fig.legend(handles=h + fill_handles(conds), loc="upper center", ncol=len(conds) + 2, bbox_to_anchor=(0.5, 1.02),
               handlelength=1.3, columnspacing=0.7, handletextpad=0.4)
    fig.subplots_adjust(left=0.1, right=0.99, bottom=0.19, top=0.83)
    fig.savefig(OUT / "fig1_headline.pdf", bbox_inches="tight")
    plt.close(fig)


# Target-count bins: ordinal violet ramp (lightest step 2.3:1 on SURFACE, adjacent OKLab dE ~11). Violet is not a
# condition colour, so it never reads as a training-data identity.
T_RAMP = ["#a99ff0", "#8578e6", "#6250d6", "#4636a8", "#2b1f73"]


LATTICE_CONDS = ["raw", "p000", "p100"]
LATTICE_FILE = {"qwen2b": "03_lattice_qwen_full", "internvl1b": "04_lattice_internvl_full"}
RAW_FRAME_FILE = {"qwen2b": "05_raw_frame_qwen", "internvl1b": "06_raw_frame_internvl"}
GHOST = "#c3c2b7"


def lattice_picks(V):
    layers = sorted({k.split("|")[1] for k in V.files if k.startswith("raw|")},
                    key=lambda s: 1e9 if s == "final_norm" else int(s.split("_")[1]))
    n = len(layers) - 1
    return [layers[int(round(f * n)) - 1] for f in (0.3, 0.6)] + ["final_norm"], n


def lattice_frame(grids, box=1.25, top=0.0):
    """Shared equal-unit limits for a set of grids, padded to the panel ratio; `top` reserves headroom for text."""
    pts = np.concatenate([g.reshape(-1, 2) for g in grids])
    pts = pts[~np.isnan(pts).any(1)]
    lo, hi = pts.min(0), pts.max(0)
    hi[1] += top * (hi[1] - lo[1])
    mid, span = (lo + hi) / 2, (hi - lo) * 1.1
    span = np.maximum(span, [span[1] * box, span[0] / box])
    return (mid[0] - span[0] / 2, mid[0] + span[0] / 2), (mid[1] - span[1] / 2, mid[1] + span[1] / 2)


def draw_lattice(ax, g, ramp=T_RAMP, lw=1.3, arrows=True, zorder=2):
    """Iso-target lines (distractors added along each line, arrow = more distractors) over dotted iso-k lines."""
    for kb in range(g.shape[1]):
        ax.plot(g[:, kb, 0], g[:, kb, 1], color=GHOST, lw=0.7, ls=(0, (1.5, 1.5)), zorder=zorder - 1)
    for tb in range(g.shape[0]):
        c = ramp[tb] if isinstance(ramp, list) else ramp
        ax.plot(g[tb, :, 0], g[tb, :, 1], color=c, lw=lw, zorder=zorder, solid_capstyle="round")
        if arrows:
            ax.plot(g[tb, 0, 0], g[tb, 0, 1], "o", ms=3.2, mfc=SURFACE, mec=c, mew=1.0, zorder=zorder + 1)
            ax.annotate("", xy=g[tb, -1], xytext=g[tb, -2], zorder=zorder + 1,
                        arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", color=c, lw=lw,
                                        shrinkA=0, shrinkB=0))


def lattice_panel(ax, cond, layer, n, i, j, nrows, xlim, ylim, note):
    style(ax)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.text(0.03, 0.97, note, transform=ax.transAxes, ha="left", va="top", fontsize=6.3, color=INK, linespacing=1.35,
            bbox=dict(boxstyle="round,pad=0.25", fc=SURFACE, ec="none", alpha=0.9), zorder=10)
    ax.spines["left"].set_color(COND[cond]["color"])
    ax.spines["left"].set_linewidth(2.2)
    if i == 0:
        name = "final norm" if layer == "final_norm" else f"block {int(layer.split('_')[1])}"
        ax.set_title(f"{name} (depth {depth(layer, n):.2f})", color=INK)
    if j == 0:
        ax.set_ylabel(f"{COND[cond]['label']}\ndistractor axis ⊥ target", color=INK)
    if i == nrows - 1:
        ax.set_xlabel("target axis (units of one target)")


def lattice_legend(fig, extra=()):
    h = [plt.Line2D([], [], color=c, lw=1.3, label=f"t = {a}–{b}") for c, (a, b) in zip(T_RAMP, T_BINS)]
    h += [plt.Line2D([], [], color=INK2, lw=1.3, marker=">", ms=3.5, markevery=[1],
                     label="adding distractors (k 1–8 → 33–40)"),
          plt.Line2D([], [], color=GHOST, lw=0.7, ls=(0, (1.5, 1.5)), label="fixed distractor bin"), *extra]
    fig.legend(handles=h, loc="upper center", ncol=len(h), bbox_to_anchor=(0.5, 1.025), handlelength=1.6,
               columnspacing=1.0)


def stat(Lst, model, cond, layer):
    return next(r for r in Lst if r["model"] == model and r["condition"] == cond and r["layer"] == layer)


def fig_lattice(G, Lst, model):
    """Main Fig. 4: per-panel plane (axes refitted per condition x depth), held-out centroids averaged over the same
    20 cross-fitted splits that give S; one shared equal-unit frame per column."""
    V = np.load(A / f"lattice_v2_{model}.npz")
    picks, n = lattice_picks(V)
    S = {(r["condition"], r["layer"]): r for r in G if r["model"] == model}
    fig, axes = plt.subplots(len(LATTICE_CONDS), len(picks), figsize=(DOUBLE, 5.5))
    for j, layer in enumerate(picks):
        xlim, ylim = lattice_frame([V[f"{c}|{layer}|mean"] for c in LATTICE_CONDS], top=0.95)
        for i, cond in enumerate(LATTICE_CONDS):
            r, q = S[(cond, layer)], stat(Lst, model, cond, layer)
            note = (f"S = {r['S']:.2f} [{r['S_lo']:.2f}, {r['S_hi']:.2f}]\n"
                    f"cos = {q['cos']:.2f} [{q['cos_lo']:.2f}, {q['cos_hi']:.2f}], gain = {q['gain']:.2f}\n"
                    f"plane: {100 * q['ve']:.0f}% of bin variance (best 2-D: {100 * q['ve_pc2']:.0f}%)")
            lattice_panel(axes[i, j], cond, layer, n, i, j, len(LATTICE_CONDS), xlim, ylim, note)
            draw_lattice(axes[i, j], V[f"{cond}|{layer}|mean"])
    lattice_legend(fig)
    fig.tight_layout(h_pad=0.6, w_pad=0.8)
    fig.savefig(OUT / f"appendix_fig{LATTICE_FILE[model]}.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_lattice_main(G, model="qwen2b"):
    """Main-text lattice: same panels and frames as fig_lattice, but only S per panel; full statistics in the appendix."""
    V = np.load(A / f"lattice_v2_{model}.npz")
    picks, n = lattice_picks(V)
    S = {(r["condition"], r["layer"]): r for r in G if r["model"] == model}
    fig, axes = plt.subplots(len(LATTICE_CONDS), len(picks), figsize=(DOUBLE, 5.6))
    for j, layer in enumerate(picks):
        xlim, ylim = lattice_frame([V[f"{c}|{layer}|mean"] for c in LATTICE_CONDS], top=0.2)
        for i, cond in enumerate(LATTICE_CONDS):
            r = S[(cond, layer)]
            note = f"S = {r['S']:.2f} [{r['S_lo']:.2f}, {r['S_hi']:.2f}]"
            lattice_panel(axes[i, j], cond, layer, n, i, j, len(LATTICE_CONDS), xlim, ylim, note)
            axes[i, j].texts[-1].set_fontsize(7)
            draw_lattice(axes[i, j], V[f"{cond}|{layer}|mean"])
    lattice_legend(fig)
    fig.tight_layout(h_pad=0.6, w_pad=0.8)
    fig.savefig(OUT / "fig4_lattice_qwen.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_lattice_shared(Lst, model):
    """Appendix: every condition in the raw model's plane (raw z-scoring and raw target units), raw lattice beneath."""
    V = np.load(A / f"lattice_v2_{model}.npz")
    picks, n = lattice_picks(V)
    fig, axes = plt.subplots(len(LATTICE_CONDS), len(picks), figsize=(DOUBLE, 5.8))
    for j, layer in enumerate(picks):
        xlim, ylim = lattice_frame([V[f"{c}|{layer}|shared"] for c in LATTICE_CONDS], top=0.3)
        for i, cond in enumerate(LATTICE_CONDS):
            q = stat(Lst, model, cond, layer)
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
    fig.savefig(OUT / f"appendix_fig{RAW_FRAME_FILE[model]}.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_plane_accounting(Lst):
    """Appendix: (top) the final-norm lattice in a plane fitted on permuted labels vs the real plane, same units;
    (bottom) held-out between-bin variance in the plane vs depth, with the best-2-D ceiling and the shuffled null."""
    model = "qwen2b"
    V = np.load(A / f"lattice_v2_{model}.npz")
    fig = plt.figure(figsize=(DOUBLE, 5.0))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.1, 1])
    layer = "final_norm"
    xlim, ylim = lattice_frame([V[f"{c}|{layer}|{v}"] for c in LATTICE_CONDS for v in ("mean", "shuffled")], top=0.3)
    for j, cond in enumerate(LATTICE_CONDS):
        ax = fig.add_subplot(gs[0, 2 * j:2 * j + 2])
        q = stat(Lst, model, cond, layer)
        lattice_panel(ax, cond, layer, 1, 1, 1, 3, xlim, ylim,
                      f"between-bin variance in plane:\nreal {100 * q['ve']:.0f}%; shuffled labels "
                      f"{100 * q['ve_null_mean']:.0f}% (95th pct {100 * q['ve_null95']:.0f}%)")
        draw_lattice(ax, V[f"{cond}|{layer}|shuffled"], ramp=GHOST, lw=1.0, arrows=True, zorder=1)
        draw_lattice(ax, V[f"{cond}|{layer}|mean"])
        ax.set_title(COND[cond]["label"], color=INK)
        ax.set_xlabel("target axis (units of one target)")
        ax.set_ylabel("distractor axis ⊥ target" if j == 0 else "")
    for j, (m, label) in enumerate(MODELS.items()):
        ax = fig.add_subplot(gs[1, 3 * j:3 * j + 3])
        style(ax)
        depth_lines(ax, Lst, m, "ve", ci=False)
        x, ceil, _, _ = profile(Lst, m, "raw", "ve_pc2")
        nulls = np.array([profile(Lst, m, c, "ve_null95")[1] for c in CONDS])
        ax.fill_between(x, 0, nulls.max(0), color=GRID, alpha=0.8, lw=0, zorder=0)
        ax.plot(x, np.array([profile(Lst, m, c, "ve_pc2")[1] for c in CONDS]).max(0), color=INK, lw=0.9,
                ls=(0, (3, 2)), zorder=1)
        ax.set_ylim(0, 1)
        ax.set_title(label, color=INK)
        ax.set_xlabel("relative depth (final norm = 1)")
        if j == 0:
            ax.set_ylabel("held-out between-bin variance\ncaptured by the t/k plane (%)")
        pct(ax)
    h = cond_handles() + [plt.Line2D([], [], color=INK, lw=0.9, ls=(0, (3, 2)), label="best 2-D plane (max over conditions)"),
                          plt.matplotlib.patches.Patch(color=GRID, label="shuffled-label planes (95th pct, max over conditions)")]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.07))
    lattice_legend(fig, [plt.Line2D([], [], color=GHOST, lw=1.0, label="plane fitted on shuffled (t, k), one split")])
    fig.tight_layout(h_pad=1.2)
    fig.savefig(OUT / "appendix_fig07_plane_accounting.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_s_decomposition(Lst):
    """S = cos(b_t, b_k) x |b_k|/|b_t|: does fine-tuning re-aim the distractor code or change its strength?"""
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 3.7), sharex=True, sharey="row")
    for j, (model, label) in enumerate(MODELS.items()):
        for i, (metric, name) in enumerate((("cos", "cos(b_t, b_k) (95% CI)\nalignment of the two codes"),
                                            ("gain", "|b_k| / |b_t|\nrelative distractor-code strength"))):
            ax = axes[i, j]
            style(ax)
            for y0 in ((0, 1) if i == 0 else (0,)):
                ax.axhline(y0, color=MUTED, lw=0.6, ls=":")
            depth_lines(ax, Lst, model, metric, ci=(metric == "cos"))
            if i == 0:
                ax.set_title(label, color=INK)
            if j == 0:
                ax.set_ylabel(name)
            if i == 1:
                ax.set_xlabel("relative depth (final norm = 1)")
    fig.legend(handles=cond_handles(), loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    fig.savefig(OUT / "appendix_fig02_s_decomposition.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_total_fit(G):
    conds = present(G)
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.1), sharey=True)
    for ax, (model, label) in zip(axes, MODELS.items()):
        style(ax)
        for y0 in (0, 1):
            ax.axhline(y0, color=MUTED, lw=0.6, ls=":")
        depth_lines(ax, G, model, "r2_total", ci=False, conds=conds)
        ax.set_ylim(-0.5, 1.05)
        ax.set_title(label, color=INK)
        ax.set_xlabel("relative depth (final norm = 1)")
    axes[0].set_ylabel("R² of a total-count-only\ndistance model")
    dose_legend(fig, conds, y=1.2)
    fig.tight_layout()
    fig.savefig(OUT / "appendix_fig08_total_count_fit.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_interventions():
    path = lambda m: ROOT / "results/distractor_load_v1" / TAGS[m] / "interventions/load.csv"  # noqa: E731
    models = [m for m in MODELS if path(m).is_file()]
    if not models:
        return
    fig, axes = plt.subplots(len(models), 2, figsize=(DOUBLE, 1.95 * len(models)), squeeze=False, sharey=True)
    for i, model in enumerate(models):
        R = read_path(path(model))
        for j, (cond, mode, title) in enumerate((("p000", "remove", "remove distractor component, 0% adapter"),
                                                ("p100", "add", "add distractor component, 100% adapter"))):
            ax = axes[i, j]
            style(ax)
            base = next(r["S_beh"] for r in R if r["condition"] == cond and r["mode"] == "none")
            ax.axhline(0, color=MUTED, lw=0.6, ls=":")
            s = COND[cond]
            for off, (tag, col, ls, mk) in zip((-0.008, 0, 0.008), ((mode, s["color"], s["ls"], s["marker"]),
                                                                    ("random", INK2, "-", "^"),
                                                                    (f"{mode}_shuffled", MUTED, (0, (1, 1.2)), "v"))):
                sub = sorted([r for r in R if r["condition"] == cond and r["mode"] == tag], key=lambda r: r["depth"])
                x = np.array([r["depth"] for r in sub]) + off
                y = np.array([r["dS_beh"] for r in sub])
                err = [y - np.array([r["dS_beh_lo"] for r in sub]), np.array([r["dS_beh_hi"] for r in sub]) - y]
                ax.errorbar(x, y, yerr=err, color=col, ls=ls, marker=mk, ms=3.5, capsize=2, lw=1.2 if col == s["color"] else 1.0)
            ax.set_title(f"{MODELS[model]}: {title}\n(unedited S_beh = {abs(base) if abs(base) < 0.005 else base:.2f})",
                         color=INK, fontsize=7.5)
            ax.set_xlabel("relative depth of the edit (final norm = 1)")
            if j == 0:
                ax.set_ylabel("Δ S_beh vs unedited (95% CI)")
    h = [plt.Line2D([], [], color=COND["p000"]["color"], ls=COND["p000"]["ls"], marker="o", ms=3.5,
                    label="edit in 0% adapter (remove)"),
         plt.Line2D([], [], color=COND["p100"]["color"], ls=COND["p100"]["ls"], marker="D", ms=3.5,
                    label="edit in 100% adapter (add)"),
         plt.Line2D([], [], color=INK2, marker="^", ms=3.5, label="random direction, same norm"),
         plt.Line2D([], [], color=MUTED, ls=(0, (1, 1.2)), marker="v", ms=3.5, label="edit with shuffled k")]
    fig.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    fig.savefig(OUT / "fig5_edits.pdf", bbox_inches="tight")
    plt.close(fig)


# Prompt orders are a control, not a condition: neutral inks, line styles and markers (hue stays with conditions).
ORDER = {
    "image_first": dict(label="image → question (canonical)", color=INK, ls="-", marker="o"),
    "question_first": dict(label="question → image", color=INK2, ls=(0, (4, 1.5)), marker="s"),
    "sandwich": dict(label="question → image → question", color=MUTED, ls=(0, (5, 1.5, 1, 1.5)), marker="^"),
}


def order_profile(ax, rows, model, order, site, i):
    s = ORDER[order]
    sub = [r for r in rows if r["order"] == order and r["site"] == site]
    x, y, lo, hi = profile(sub, model, "raw", "S")
    ax.fill_between(x, lo, hi, color=s["color"], alpha=0.10, lw=0)
    ax.plot(x, y, color=s["color"], ls=s["ls"], marker=s["marker"], ms=3, markevery=(i, 3), mfc=SURFACE,
            mec=s["color"], mew=0.7)


def fig_prompt_order(G, B):
    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE, 3.7), sharey=True)
    for i, (model, label) in enumerate(MODELS.items()):
        for j in range(3):
            ax = axes[i, j]
            style(ax)
            for y0 in (0, 1):
                ax.axhline(y0, color=MUTED, lw=0.6, ls=":")
        for k, o in enumerate(ORDER):
            order_profile(axes[i, 0], G, model, o, "prompt_final", k)
            if o != "sandwich":  # its image tokens equal question_first's (same prefix)
                order_profile(axes[i, 1], G, model, o, "image_mean", k)
            sub = [r for r in B if r["order"] == o]
            y, lo, hi = (series(sub, model, m, "load") for m in ("S_beh", "S_beh_lo", "S_beh_hi"))
            off = (k - 1) * 0.12
            cond_points(axes[i, 2], CONDS, y, lo, hi, marker=ORDER[o]["marker"], ls=ORDER[o]["ls"],
                        line_color=ORDER[o]["color"], off=off, xmap=CAT_X)
        axes[i, 0].set_ylabel(f"{label}\nshortcut index S (95% CI)")
        dose_axis(axes[i, 2], xmap=CAT_X)
        if i == 0:
            axes[i, 0].set_title("Raw · prompt-final token", color=INK)
            axes[i, 1].set_title("Raw · mean over image tokens", color=INK)
            axes[i, 2].set_title("Answers on Load (S_beh)", color=INK)
            for ax in axes[i]:
                ax.tick_params(labelbottom=False)
                ax.set_xlabel("")
        else:
            for ax in axes[i, :2]:
                ax.set_xlabel("relative depth (final norm = 1)")
    for j in range(3):
        axes[0, j].sharex(axes[1, j])
    # marker = prompt order everywhere, so training data is shown by point fill alone (no condition markers)
    h = [plt.Line2D([], [], color=s["color"], ls=s["ls"], lw=1.2, marker=s["marker"], ms=3.5, mfc=SURFACE, label=s["label"])
         for s in ORDER.values()]
    fills = [plt.matplotlib.patches.Patch(facecolor=SURFACE if c == "raw" else COND[c]["color"], edgecolor=INK2 if c == "raw" else
                                          COND[c]["color"], lw=0.6, label=COND[c]["label"]) for c in CONDS]
    fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.11))
    fig.legend(handles=fills, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.06), title="point fill (right column):",
               title_fontsize=7, alignment="center")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / "appendix_fig09_prompt_order.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    G, B = read("geometry_layers.csv"), read("behaviour.csv")
    fig_behaviour(B)
    fig_shortcut_depth(G)
    fig_headline(G, B)
    fig_lattice_main(G)
    Lst = read("lattice_stats.csv")
    for model in MODELS:
        fig_lattice(G, Lst, model)
        fig_lattice_shared(Lst, model)
    fig_plane_accounting(Lst)
    fig_s_decomposition(Lst)
    fig_total_fit(G)
    fig_interventions()
    if (A / "prompt_order/geometry_layers.csv").exists():
        fig_prompt_order(read("prompt_order/geometry_layers.csv"), read("prompt_order/behaviour.csv"))


if __name__ == "__main__":
    main()
