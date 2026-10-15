#!/usr/bin/env python3
"""Plot every readout and fine-tuning arm of the counting study on one figure.

Consumes the tables written by ``scripts/finetuning/build_method_comparison.py``
and renders a two-panel comparison: held-out accuracy and mean absolute count
error, with the five arms on the shared x axis. Method identity is encoded by
one shared semantic palette; model scale is encoded redundantly by hatching.

The two probe arms are label-supervised readouts of a frozen hidden state rather
than generation, so they sit inside a shaded band that says so; conflating them
with the generation arms is the one misreading this figure has to prevent.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as MplPath

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from genloss.finetuning_style import METHOD_COLORS
from genloss.manifest import write_manifest

# Model scale is a secondary encoding: color always retains method meaning.
MODEL_HATCHES = ("", "///")
SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"
READOUT_BAND = "#f0efec"

METHOD_ORDER = ("raw", "probe_logistic", "probe_mlp", "output_layer", "lora")
METHOD_LABELS = {
    "raw": "Pretrained\nmodel",
    "probe_logistic": "Logistic\nprobe",
    "probe_mlp": "MLP\nprobe",
    "output_layer": "Output-layer\nfine-tune",
    "lora": "LoRA\nfine-tune",
}
READOUT_METHODS = ("probe_logistic", "probe_mlp")
MODEL_LABELS = {"Qwen3-VL-2B-Instruct": "Qwen3-VL 2B", "Qwen3-VL-8B-Instruct": "Qwen3-VL 8B"}

BAR_WIDTH = 0.36
BAR_GAP = 0.02
CORNER_RADIUS_PT = 2.5


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def rounded_bar_patch(
    ax,
    x0: float,
    width: float,
    height: float,
    *,
    color: str,
    hatch: str,
) -> PathPatch:
    """A bar with rounded data-end corners and a square baseline."""

    figure = ax.figure
    axes_box = ax.get_window_extent()
    x_span = ax.get_xlim()[1] - ax.get_xlim()[0]
    y_span = ax.get_ylim()[1] - ax.get_ylim()[0]
    radius_px = CORNER_RADIUS_PT * figure.dpi / 72.0
    radius_x = min(radius_px * x_span / axes_box.width, width / 2.0)
    radius_y = min(radius_px * y_span / axes_box.height, max(height, 1e-9) / 2.0)

    x1 = x0 + width
    vertices = [
        (x0, 0.0),
        (x0, height - radius_y),
        (x0, height),
        (x0 + radius_x, height),
        (x1 - radius_x, height),
        (x1, height),
        (x1, height - radius_y),
        (x1, 0.0),
        (x0, 0.0),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.LINETO,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.LINETO,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.LINETO,
        MplPath.CLOSEPOLY,
    ]
    return PathPatch(
        MplPath(vertices, codes),
        facecolor=color,
        edgecolor=INK_PRIMARY if hatch else "none",
        linewidth=0.45 if hatch else 0.0,
        hatch=hatch,
        zorder=3,
    )


def style_axes(ax, *, ylabel: str, ylim: tuple[float, float], yticks: Sequence[float]) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_ylim(*ylim)
    ax.set_yticks(list(yticks))
    ax.set_ylabel(ylabel, color=INK_SECONDARY, fontsize=10, labelpad=8)
    ax.tick_params(axis="y", colors=INK_MUTED, labelsize=9, length=0)
    ax.tick_params(axis="x", colors=INK_SECONDARY, labelsize=9, length=0, pad=6)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRIDLINE, linewidth=0.8, linestyle="-")
    ax.xaxis.grid(False)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.spines["bottom"].set_linewidth(0.8)


def draw_panel(
    ax,
    values: dict[tuple[str, str], tuple[float, float, float]],
    model_tags: Sequence[str],
    *,
    ylabel: str,
    ylim: tuple[float, float],
    yticks: Sequence[float],
    label_format: str | None,
) -> None:
    positions = np.arange(len(METHOD_ORDER), dtype=float)
    ax.set_xlim(-0.6, len(METHOD_ORDER) - 0.4)
    style_axes(ax, ylabel=ylabel, ylim=ylim, yticks=yticks)

    for index, method in enumerate(METHOD_ORDER):
        if method in READOUT_METHODS:
            ax.axvspan(index - 0.5, index + 0.5, color=READOUT_BAND, zorder=0, linewidth=0)

    offsets = (-(BAR_WIDTH + BAR_GAP) / 2.0, (BAR_WIDTH + BAR_GAP) / 2.0)
    for model_index, model_tag in enumerate(model_tags):
        hatch = MODEL_HATCHES[model_index]
        for method_index, method in enumerate(METHOD_ORDER):
            color = METHOD_COLORS[method]
            value, low, high = values[(model_tag, method)]
            center = positions[method_index] + offsets[model_index]
            ax.add_patch(
                rounded_bar_patch(
                    ax,
                    center - BAR_WIDTH / 2.0,
                    BAR_WIDTH,
                    value,
                    color=color,
                    hatch=hatch,
                )
            )
            ax.plot(
                [center, center],
                [low, high],
                color=INK_SECONDARY,
                linewidth=1.1,
                solid_capstyle="butt",
                zorder=4,
            )
            if label_format is not None:
                ax.text(
                    center,
                    high + (ylim[1] - ylim[0]) * 0.025,
                    label_format.format(value),
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    color=INK_PRIMARY,
                    zorder=5,
                )

    ax.set_xticks(positions)
    ax.set_xticklabels([METHOD_LABELS[method] for method in METHOD_ORDER])


def build_figure(args: argparse.Namespace) -> None:
    comparison_dir = Path(args.comparison_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = read_rows(comparison_dir / "method_comparison.csv")
    payload = json.loads((comparison_dir / "method_comparison.json").read_text(encoding="utf-8"))
    model_tags = list(dict.fromkeys(row["model_tag"] for row in rows))
    if len(model_tags) != 2:
        raise ValueError(f"This figure encodes exactly two models; found {model_tags}")

    accuracy: dict[tuple[str, str], tuple[float, float, float]] = {}
    mae: dict[tuple[str, str], tuple[float, float, float]] = {}
    for row in rows:
        key = (row["model_tag"], row["method"])
        accuracy[key] = (
            100.0 * float(row["accuracy"]),
            100.0 * float(row["accuracy_ci_low"]),
            100.0 * float(row["accuracy_ci_high"]),
        )
        mae[key] = (float(row["mae"]), float(row["mae_ci_low"]), float(row["mae_ci_high"]))

    missing = [
        (model_tag, method)
        for model_tag in model_tags
        for method in METHOD_ORDER
        if (model_tag, method) not in accuracy
    ]
    if missing:
        raise ValueError(f"Comparison table is missing arms: {missing}")

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "figure.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
        }
    )
    figure, (accuracy_ax, mae_ax) = plt.subplots(1, 2, figsize=(12.4, 5.4), dpi=args.dpi)
    figure.subplots_adjust(left=0.065, right=0.985, top=0.78, bottom=0.185, wspace=0.20)

    mae_upper = max(high for _, _, high in mae.values())
    mae_limit = float(np.ceil(mae_upper * 1.15 * 4) / 4)

    draw_panel(
        accuracy_ax,
        accuracy,
        model_tags,
        ylabel="Held-out counting accuracy",
        ylim=(0.0, 108.0),
        yticks=[0, 20, 40, 60, 80, 100],
        label_format="{:.1f}",
    )
    accuracy_ax.set_yticklabels([f"{tick}%" for tick in [0, 20, 40, 60, 80, 100]])
    draw_panel(
        mae_ax,
        mae,
        model_tags,
        ylabel="Mean absolute count error (lower is better)",
        ylim=(0.0, mae_limit),
        yticks=[value for value in np.arange(0.0, mae_limit + 1e-9, 0.5)],
        label_format=None,
    )

    for ax, letter, title in (
        (accuracy_ax, "A", "Exact-match accuracy"),
        (mae_ax, "B", "Absolute count error"),
    ):
        ax.set_title(
            f"{letter}   {title}",
            loc="left",
            fontsize=11,
            color=INK_PRIMARY,
            pad=10,
            fontweight="semibold",
        )

    handles = [
        Patch(
            facecolor="#D6D3D1",
            edgecolor=INK_PRIMARY if MODEL_HATCHES[index] else "none",
            linewidth=0.45 if MODEL_HATCHES[index] else 0.0,
            hatch=MODEL_HATCHES[index],
            label=MODEL_LABELS.get(model_tag, model_tag),
        )
        for index, model_tag in enumerate(model_tags)
    ]
    legend = figure.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.065, 0.875),
        ncol=2,
        frameon=False,
        fontsize=10,
        handletextpad=0.5,
        columnspacing=1.6,
    )
    for text in legend.get_texts():
        text.set_color(INK_SECONDARY)

    figure.text(
        0.065,
        0.960,
        "Counting on 0-distractor scenes: what recovers the correct count",
        fontsize=13.5,
        color=INK_PRIMARY,
        fontweight="semibold",
        ha="left",
        va="center",
    )
    n_test = payload.get("n_test", 0)
    figure.text(
        0.065,
        0.912,
        "Shaded arms are label-supervised readouts of a frozen hidden state, not free generation.",
        fontsize=9.5,
        color=INK_SECONDARY,
        ha="left",
        va="center",
    )
    figure.text(
        0.065,
        0.035,
        f"Same {n_test} held-out examples for every arm. Accuracy intervals are Wilson score; "
        f"error intervals are {payload.get('bootstrap_draws', 0):,}-draw percentile bootstrap.",
        fontsize=8.5,
        color=INK_MUTED,
        ha="left",
        va="center",
    )

    png_path = output_dir / "method_comparison.png"
    pdf_path = output_dir / "method_comparison.pdf"
    figure.savefig(png_path, dpi=args.dpi)
    figure.savefig(pdf_path)
    plt.close(figure)

    write_manifest(
        output_dir / "run_manifest.json",
        args=args,
        repo_root=REPO_ROOT,
        inputs={
            "method_comparison_csv": comparison_dir / "method_comparison.csv",
            "method_comparison_json": comparison_dir / "method_comparison.json",
        },
        outputs={"figure_png": png_path, "figure_pdf": pdf_path},
        notes="Two-panel accuracy and absolute-error comparison using the shared semantic method palette.",
    )
    print(f"Wrote {png_path}")
    print(f"Wrote {pdf_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison_dir", default="results/counting_bias/finetuning/method_comparison")
    parser.add_argument("--output_dir", default="results/counting_bias/finetuning/method_comparison/figures")
    parser.add_argument("--dpi", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    build_figure(parse_args())


if __name__ == "__main__":
    main()
