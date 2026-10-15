#!/usr/bin/env python3
"""Plot LoRA component localization across all train and test domains."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_ROOT = REPO_ROOT / "results" / "counting_bias" / "finetuning"
DEFAULT_OUTPUT_DIR = (
    DEFAULT_RESULTS_ROOT / "lora_component_localization_all_sources"
)

TRAIN_DOMAINS = (0, 1, 2)
TEST_DOMAINS = (0, 1, 2)
MODELS = ("Qwen3-VL 2B", "Qwen3-VL 8B")
METHODS = (
    "Raw",
    "Full LoRA",
    "Attention-only",
    "MLP-only",
    "Full, MLP off",
    "Full, Attention off",
)

# Color denotes the learned residual family that remains active. Line style
# distinguishes an independently trained component from a family remaining
# after intervention on the jointly trained Full adapter.
METHOD_STYLES = {
    "Raw": {
        "color": "#6B7280",
        "linestyle": "--",
        "marker": "o",
        "label": "Raw",
    },
    "Full LoRA": {
        "color": "#E69F00",
        "linestyle": "-",
        "marker": "D",
        "label": "Full LoRA",
    },
    "Attention-only": {
        "color": "#0072B2",
        "linestyle": "-",
        "marker": "^",
        "label": "Attention-only (trained alone)",
    },
    "Full, MLP off": {
        "color": "#0072B2",
        "linestyle": ":",
        "marker": "^",
        "label": "Full, MLP off (Attention remains)",
    },
    "MLP-only": {
        "color": "#CC79A7",
        "linestyle": "-",
        "marker": "s",
        "label": "MLP-only (trained alone)",
    },
    "Full, Attention off": {
        "color": "#CC79A7",
        "linestyle": ":",
        "marker": "s",
        "label": "Full, Attention off (MLP remains)",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root",
        type=Path,
        default=DEFAULT_RESULTS_ROOT,
        help="Root containing the three lora_{0,1,2}d_component_localization runs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for the combined PDF heatmap.",
    )
    return parser.parse_args()


def load_accuracy(results_root: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    required_columns = {
        "model",
        "test_distractor_groups",
        "method",
        "n",
        "accuracy",
        "accuracy_ci_low",
        "accuracy_ci_high",
        "ci_method",
        "bootstrap_samples",
    }
    for train_domain in TRAIN_DOMAINS:
        path = (
            results_root
            / f"lora_{train_domain}d_component_localization"
            / "comparison"
            / "accuracy_summary.csv"
        )
        if not path.is_file():
            raise FileNotFoundError(f"Missing component-localization table: {path}")
        frame = pd.read_csv(path)
        missing = required_columns.difference(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        frame = frame.loc[
            frame["model"].isin(MODELS)
            & frame["test_distractor_groups"].isin(TEST_DOMAINS)
            & frame["method"].isin(METHODS)
        ].copy()
        frame.insert(0, "train_distractor_groups", train_domain)
        frames.append(frame)

    accuracy = pd.concat(frames, ignore_index=True)
    keys = ["train_distractor_groups", "model", "test_distractor_groups", "method"]
    if accuracy.duplicated(keys).any():
        raise ValueError("Duplicate train/model/test/method rows in source tables")

    expected = len(TRAIN_DOMAINS) * len(MODELS) * len(TEST_DOMAINS) * len(METHODS)
    if len(accuracy) != expected:
        raise ValueError(f"Expected {expected} rows, found {len(accuracy)}")
    if set(accuracy["n"].astype(int)) != {360}:
        raise ValueError("Combined figure requires exactly 360 held-out examples per cell")
    numeric = accuracy[["accuracy", "accuracy_ci_low", "accuracy_ci_high"]]
    if numeric.isna().any().any() or not (
        (numeric >= 0.0).all().all() and (numeric <= 1.0).all().all()
    ):
        raise ValueError("Accuracy and interval values must be finite and lie in [0, 1]")
    if not (
        (accuracy["accuracy_ci_low"] <= accuracy["accuracy"]).all()
        and (accuracy["accuracy"] <= accuracy["accuracy_ci_high"]).all()
    ):
        raise ValueError("Point estimates must lie within their recorded intervals")

    # Raw is not trained, so its repeated rows must agree across source panels.
    raw = accuracy.loc[accuracy["method"] == "Raw"]
    raw_spread = raw.groupby(["model", "test_distractor_groups"])["accuracy"].agg(
        lambda values: float(values.max() - values.min())
    )
    if (raw_spread > 1e-12).any():
        raise ValueError("Raw baseline differs across source-domain tables")

    return accuracy.sort_values(keys).reset_index(drop=True)


def plot_accuracy(accuracy: pd.DataFrame, output_dir: Path) -> Path:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titleweight": "semibold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(
        len(MODELS),
        len(TRAIN_DOMAINS),
        figsize=(13.8, 9.2),
        sharex=True,
        sharey=True,
    )

    colormap = plt.get_cmap("viridis")
    image = None
    for row_index, model in enumerate(MODELS):
        for column_index, train_domain in enumerate(TRAIN_DOMAINS):
            axis = axes[row_index, column_index]
            panel = accuracy.loc[
                (accuracy["model"] == model)
                & (accuracy["train_distractor_groups"] == train_domain)
            ]
            matrix = np.empty((len(METHODS), len(TEST_DOMAINS)), dtype=float)
            for method_index, method in enumerate(METHODS):
                for test_index, test_domain in enumerate(TEST_DOMAINS):
                    rows = panel.loc[
                        (panel["method"] == method)
                        & (panel["test_distractor_groups"] == test_domain)
                    ]
                    if len(rows) != 1:
                        raise ValueError(
                            f"Expected one row for {model}, train={train_domain}D, "
                            f"test={test_domain}D, {method}; found {len(rows)}"
                        )
                    matrix[method_index, test_index] = float(rows.iloc[0]["accuracy"])

            image = axis.imshow(
                matrix,
                cmap=colormap,
                vmin=0.0,
                vmax=1.0,
                aspect="auto",
                interpolation="nearest",
            )
            for method_index in range(len(METHODS)):
                for test_index in range(len(TEST_DOMAINS)):
                    value = matrix[method_index, test_index]
                    red, green, blue, _ = colormap(value)
                    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
                    axis.text(
                        test_index,
                        method_index,
                        f"{100.0 * value:.1f}",
                        ha="center",
                        va="center",
                        color="#111827" if luminance > 0.56 else "white",
                        fontsize=9.0,
                        fontweight="semibold",
                    )

            # Gold outline marks the in-domain test without altering the color scale.
            axis.add_patch(
                Rectangle(
                    (train_domain - 0.5, -0.5),
                    1.0,
                    len(METHODS),
                    fill=False,
                    edgecolor="#F0B429",
                    linewidth=2.6,
                    clip_on=False,
                )
            )

            if row_index == 0:
                axis.set_title(f"Trained on {train_domain}D", fontsize=11.5, pad=8)
            if column_index == 0:
                axis.set_ylabel(f"{model}\nAdaptation / intervention", labelpad=10)
            if row_index == len(MODELS) - 1:
                axis.set_xlabel("Frozen test domain")
            axis.set_xticks(range(len(TEST_DOMAINS)), ["0D", "1D", "2D"])
            axis.set_yticks(
                range(len(METHODS)),
                [METHOD_STYLES[method]["label"] for method in METHODS],
            )
            axis.set_xticks(np.arange(-0.5, len(TEST_DOMAINS), 1), minor=True)
            axis.set_yticks(np.arange(-0.5, len(METHODS), 1), minor=True)
            axis.grid(which="minor", color="white", linewidth=0.85, alpha=0.80)
            axis.tick_params(which="minor", bottom=False, left=False)
            axis.axhline(1.5, color="white", linewidth=2.4)
            axis.axhline(3.5, color="white", linewidth=2.4)
            for spine in axis.spines.values():
                spine.set_visible(False)

    if image is None:
        raise RuntimeError("No heatmap panels were generated")
    colorbar = fig.colorbar(
        image,
        ax=axes,
        location="right",
        fraction=0.024,
        pad=0.018,
        aspect=32,
    )
    colorbar.set_label("Exact generation accuracy", labelpad=9)
    colorbar.ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    fig.suptitle(
        "LoRA component localization across training and test domains",
        fontsize=14,
        fontweight="semibold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.946,
        "Cell labels are accuracy percentages; gold outlines mark source-domain tests.",
        ha="center",
        va="top",
        fontsize=10,
    )
    fig.text(
        0.5,
        0.018,
        (
            "Point estimates use n=360 held-out examples/cell. Bootstrap intervals are omitted for "
            "legibility and remain in the source tables. One optimization seed: the heatmap does not "
            "quantify training-run variability. Family-off conditions disable learned LoRA residuals, "
            "not pretrained modules."
        ),
        ha="center",
        va="bottom",
        fontsize=8.3,
        color="#374151",
    )
    fig.subplots_adjust(
        left=0.085,
        right=0.88,
        top=0.89,
        bottom=0.11,
        hspace=0.16,
        wspace=0.10,
    )

    pdf_path = output_dir / "lora_component_localization_all_sources.pdf"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return pdf_path


def main() -> None:
    args = parse_args()
    results_root = args.results_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    accuracy = load_accuracy(results_root)
    pdf_path = plot_accuracy(accuracy, output_dir)
    print(f"Wrote {pdf_path}")


if __name__ == "__main__":
    main()
