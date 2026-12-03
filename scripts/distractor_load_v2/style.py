"""Shared figure style for the v2 figures (the v1 visual identity of scripts/distractor_load/plot_figures.py).

Training conditions: raw = grey dotted; p000 = the 0% identity (blue); d1-trained doses = an orange ramp and d2-trained
doses = a green ramp, light -> dark with dose, each dose with its own marker. Models are distinguished by panel, never
by hue; seeds by marker fill (seed 42 filled, seed 43 open) around the seed mean.
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "results/distractor_load_v2/analysis"
OUT = A / "figures"
OUT.mkdir(parents=True, exist_ok=True)

INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
BLUE = "#2a78d6"
D1_RAMP = {5: "#f5b48f", 10: "#f08c58", 25: "#eb6834", 50: "#b8461a", 100: "#7a2a0b"}
D2_RAMP = {5: "#93dcbf", 10: "#52c497", 25: "#1baf7a", 50: "#0f7f57", 100: "#06492f"}
MARK = {5: "v", 10: "P", 25: "s", 50: "^", 100: "D"}
DOUBLE = 6.75
MODEL_LABEL = {"qwen2b": "Qwen3-VL-2B", "internvl1b": "InternVL3.5-1B", "qwen8b": "Qwen3-VL-8B"}
MODEL_ORDER = ["internvl1b", "qwen2b", "qwen8b"]
DOSE_PCT = [5, 10, 25, 50, 100]


def cond_style(c):
    if c == "raw":
        return dict(label="raw model", short="raw", color=INK2, ls=(0, (1, 1.2)), marker="o")
    if c == "p000":
        return dict(label="0% distractor data", short="0%", color=BLUE, ls="-", marker="o")
    src, p = c.split("_")
    pct = int(p[1:])
    ramp = D1_RAMP if src == "d1" else D2_RAMP
    return dict(label=f"{pct}% {src} data", short=f"{pct}% {src}", color=ramp[pct],
                ls="-" if src == "d1" else (0, (4, 1.5)), marker=MARK[pct])


plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "lines.linewidth": 1.4, "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "DejaVu Sans", "legend.frameon": False,
})


def read(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def style(ax):
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def pct(ax, axis="y"):
    from matplotlib.ticker import FuncFormatter
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.3g}%"))


def depth(layer, n):
    return 1.0 if layer == "final_norm" else int(layer.split("_")[1]) / (n + 1)


# dose axis: log10(% distractor data); 0% behind an axis break, raw further left
DOSE_X = {"raw": -0.25, "p000": 0.25, 5: np.log10(5), 10: 1.0, 25: np.log10(25), 50: np.log10(50), 100: 2.0}


def dose_axis(ax, label="% distractor images in training (log)"):
    ticks = ["raw", "p000", *DOSE_PCT]
    ax.set_xticks([DOSE_X[c] for c in ticks], ["raw", "0", *map(str, DOSE_PCT)])
    ax.set_xlim(-0.45, 2.12)
    ax.axvline(0.0, color=GRID, lw=0.8)
    ax.axvline(0.5, color=GRID, lw=0.8, ls=":")
    ax.tick_params(axis="x", labelsize=6.5)
    if label:
        ax.set_xlabel(label)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    preview = __import__("os").environ.get("FIG_PNG_DIR")  # review copies only; the PDFs are the figures
    if preview:
        fig.savefig(Path(preview) / f"{name}.png", bbox_inches="tight", dpi=110)
    plt.close(fig)
