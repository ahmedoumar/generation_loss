#!/usr/bin/env python3
"""Visualize errors from 0D-trained LoRA evaluated on the matched 2D test set."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from genloss.artifacts import prepare_output_dir
from genloss.manifest import write_manifest

SCHEMA_VERSION = "lora-d0-to-d2-error-breakdown-v1"
MODELS = ("Qwen3-VL 2B", "Qwen3-VL 8B")
MODEL_COLORS = {
    "Qwen3-VL 2B": "#0072B2",
    "Qwen3-VL 8B": "#D55E00",
}
DISTRACTOR_BINS = (
    ("2–10", 2, 10),
    ("11–20", 11, 20),
    ("21–30", 21, 30),
    ("31–40", 31, 40),
)
MAGNITUDE_BINS = (
    ("Correct", lambda values: values == 0),
    ("1", lambda values: values == 1),
    ("2–3", lambda values: (values >= 2) & (values <= 3)),
    ("4–5", lambda values: (values >= 4) & (values <= 5)),
    ("6–10", lambda values: (values >= 6) & (values <= 10)),
    (">10", lambda values: values > 10),
)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_metadata(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    records: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            value = json.loads(line)
            sample_id = value.get("id")
            if not isinstance(sample_id, str) or not sample_id:
                raise ValueError(f"{path}:{line_number}: missing id")
            if sample_id in records:
                raise ValueError(f"{path}:{line_number}: duplicate id {sample_id}")
            records[sample_id] = value
    return records


def write_csv(
    path: Path,
    rows: Sequence[dict[str, Any]],
    fieldnames: Sequence[str],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in fieldnames} for row in rows)


def percentile_interval(values: np.ndarray) -> tuple[float, float]:
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def bootstrap_mean_interval(
    values: np.ndarray,
    *,
    samples: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    indices = rng.integers(0, len(values), size=(samples, len(values)))
    return percentile_interval(values[indices].mean(axis=1))


def load_arrays(
    prediction_path: Path,
    metadata_path: Path,
) -> dict[str, dict[str, np.ndarray]]:
    rows = read_csv(prediction_path)
    metadata = read_metadata(metadata_path)
    arrays: dict[str, dict[str, np.ndarray]] = {}
    expected_ids: list[str] | None = None
    for model in MODELS:
        selected = [row for row in rows if row.get("model") == model]
        if len(selected) != 360:
            raise ValueError(
                f"{prediction_path}: expected 360 rows for {model}, found {len(selected)}"
            )
        ids = [row["id"] for row in selected]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{prediction_path}: duplicate IDs for {model}")
        if expected_ids is None:
            expected_ids = ids
        elif ids != expected_ids:
            raise ValueError("Model rows are not aligned to identical test IDs")

        truth = np.asarray([int(row["true_answer"]) for row in selected])
        prediction = np.asarray(
            [int(row["d2_lora_train_d0_predicted"]) for row in selected]
        )
        distractors = np.asarray(
            [int(metadata[sample_id]["distractor_count"]) for sample_id in ids]
        )
        metadata_truth = np.asarray(
            [int(metadata[sample_id]["target_count"]) for sample_id in ids]
        )
        if not np.array_equal(truth, metadata_truth):
            raise ValueError(f"{model}: prediction truth does not match metadata")
        if np.any((distractors < 2) | (distractors > 40)):
            raise ValueError(f"{model}: distractor counts fall outside [2, 40]")
        arrays[model] = {
            "truth": truth,
            "prediction": prediction,
            "distractors": distractors,
            "signed_error": prediction - truth,
        }
    return arrays


def summarize(
    arrays: dict[str, dict[str, np.ndarray]],
    *,
    bootstrap_samples: int,
    seed: int,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    outcome_rows: list[dict[str, Any]] = []
    magnitude_rows: list[dict[str, Any]] = []
    distribution_rows: list[dict[str, Any]] = []
    distractor_rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed)

    for model in MODELS:
        values = arrays[model]
        truth = values["truth"]
        prediction = values["prediction"]
        distractors = values["distractors"]
        signed_error = values["signed_error"]
        absolute_error = np.abs(signed_error)
        n = len(signed_error)

        under = signed_error < 0
        correct = signed_error == 0
        over = signed_error > 0
        outcome_rows.append(
            {
                "model": model,
                "n": n,
                "n_under": int(under.sum()),
                "under_fraction": float(under.mean()),
                "n_correct": int(correct.sum()),
                "correct_fraction": float(correct.mean()),
                "n_over": int(over.sum()),
                "over_fraction": float(over.mean()),
                "mean_signed_error": float(signed_error.mean()),
                "median_signed_error": float(np.median(signed_error)),
                "mae": float(absolute_error.mean()),
                "max_signed_error": int(signed_error.max()),
                "pearson_error_distractors": float(
                    np.corrcoef(signed_error, distractors)[0, 1]
                ),
                "pearson_prediction_target": float(
                    np.corrcoef(prediction, truth)[0, 1]
                ),
                "pearson_prediction_total": float(
                    np.corrcoef(prediction, truth + distractors)[0, 1]
                ),
                "mean_distractor_count": float(distractors.mean()),
                "mean_leakage_fraction": float(
                    signed_error.mean() / distractors.mean()
                ),
            }
        )

        for label, mask_fn in MAGNITUDE_BINS:
            mask = mask_fn(absolute_error)
            magnitude_rows.append(
                {
                    "model": model,
                    "absolute_error_bin": label,
                    "n": int(mask.sum()),
                    "fraction": float(mask.mean()),
                }
            )

        for error in range(int(signed_error.min()), int(signed_error.max()) + 1):
            count = int(np.sum(signed_error == error))
            distribution_rows.append(
                {
                    "model": model,
                    "signed_error": error,
                    "n": count,
                    "fraction": count / n,
                }
            )

        for label, low, high in DISTRACTOR_BINS:
            mask = (distractors >= low) & (distractors <= high)
            selected_errors = signed_error[mask].astype(np.float64)
            selected_distractors = distractors[mask].astype(np.float64)
            ci_low, ci_high = bootstrap_mean_interval(
                selected_errors,
                samples=bootstrap_samples,
                rng=rng,
            )
            distractor_rows.append(
                {
                    "model": model,
                    "distractor_count_bin": label,
                    "bin_low": low,
                    "bin_high": high,
                    "n": int(mask.sum()),
                    "mean_distractor_count": float(selected_distractors.mean()),
                    "mean_signed_error": float(selected_errors.mean()),
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                }
            )
    return outcome_rows, magnitude_rows, distribution_rows, distractor_rows


def plot_breakdown(
    outcome_rows: Sequence[dict[str, Any]],
    magnitude_rows: Sequence[dict[str, Any]],
    distribution_rows: Sequence[dict[str, Any]],
    distractor_rows: Sequence[dict[str, Any]],
    *,
    output_path: Path,
    bootstrap_samples: int,
) -> None:
    outcome_by_model = {row["model"]: row for row in outcome_rows}
    magnitude_by_key = {
        (row["model"], row["absolute_error_bin"]): row for row in magnitude_rows
    }
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6))
    ax_outcome, ax_magnitude, ax_distribution, ax_distractors = axes.flat
    y = np.arange(len(MODELS))

    outcome_parts = (
        ("under_fraction", "Undercount", "#56B4E9"),
        ("correct_fraction", "Correct", "#009E73"),
        ("over_fraction", "Overcount", "#D55E00"),
    )
    left = np.zeros(len(MODELS))
    for field, label, color in outcome_parts:
        values = np.asarray([outcome_by_model[model][field] for model in MODELS])
        ax_outcome.barh(
            y,
            values,
            left=left,
            height=0.58,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            label=label,
        )
        for ypos, start, value in zip(y, left, values):
            if value >= 0.05:
                ax_outcome.text(
                    start + value / 2,
                    ypos,
                    f"{100 * value:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if label == "Overcount" else "#111827",
                    fontweight="bold",
                )
        left += values
    ax_outcome.set_yticks(y, MODELS)
    ax_outcome.invert_yaxis()
    ax_outcome.set_xlim(0, 1)
    ax_outcome.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax_outcome.set_xlabel("Fraction of test examples")
    ax_outcome.set_title("A  Error direction", loc="left", y=1.24, pad=0)
    ax_outcome.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.015),
        ncol=3,
        frameon=False,
        fontsize=8,
    )
    for ypos, model in zip(y, MODELS):
        row = outcome_by_model[model]
        if row["correct_fraction"] < 0.05:
            ax_outcome.annotate(
                f"correct {100 * row['correct_fraction']:.1f}%",
                xy=(row["correct_fraction"] / 2, ypos),
                xytext=(0.10, ypos - 0.28),
                arrowprops={"arrowstyle": "-", "color": "#4B5563", "lw": 0.8},
                fontsize=8,
                color="#374151",
            )

    magnitude_labels = [label for label, _ in MAGNITUDE_BINS]
    magnitude_colors = (
        "#009E73",
        "#D9F0D3",
        "#A6DBA0",
        "#FDD49E",
        "#FC8D59",
        "#B30000",
    )
    left = np.zeros(len(MODELS))
    for label, color in zip(magnitude_labels, magnitude_colors):
        values = np.asarray(
            [magnitude_by_key[(model, label)]["fraction"] for model in MODELS]
        )
        ax_magnitude.barh(
            y,
            values,
            left=left,
            height=0.58,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            label=label,
        )
        for ypos, start, value in zip(y, left, values):
            if value >= 0.075:
                ax_magnitude.text(
                    start + value / 2,
                    ypos,
                    f"{100 * value:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if label == ">10" else "#111827",
                )
        left += values
    ax_magnitude.set_yticks(y, MODELS)
    ax_magnitude.invert_yaxis()
    ax_magnitude.set_xlim(0, 1)
    ax_magnitude.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax_magnitude.set_xlabel("Fraction of test examples")
    ax_magnitude.set_title("B  Absolute-error severity", loc="left", y=1.34, pad=0)
    ax_magnitude.legend(
        title=r"$|\hat{y}-y|$",
        loc="lower left",
        bbox_to_anchor=(0.0, 1.015),
        ncol=3,
        frameon=False,
        fontsize=7.5,
        title_fontsize=8,
    )

    for model in MODELS:
        selected = [row for row in distribution_rows if row["model"] == model]
        errors = np.asarray([row["signed_error"] for row in selected])
        fractions = np.asarray([row["fraction"] for row in selected])
        ax_distribution.plot(
            errors,
            fractions,
            marker="o",
            markersize=4,
            linewidth=1.8,
            color=MODEL_COLORS[model],
            label=model,
        )
    ax_distribution.axvline(0, color="#111827", linestyle="--", linewidth=1)
    ax_distribution.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax_distribution.set_xlabel(r"Signed error $\hat{y}-y$")
    ax_distribution.set_ylabel("Fraction of test examples")
    ax_distribution.set_title("C  Exact signed-error distribution")
    ax_distribution.legend(frameon=False)

    for model in MODELS:
        selected = [row for row in distractor_rows if row["model"] == model]
        x = np.asarray([row["mean_distractor_count"] for row in selected])
        values = np.asarray([row["mean_signed_error"] for row in selected])
        lows = np.asarray([row["ci_low"] for row in selected])
        highs = np.asarray([row["ci_high"] for row in selected])
        ax_distractors.errorbar(
            x,
            values,
            yerr=np.vstack([values - lows, highs - values]),
            marker="o",
            markersize=6,
            linewidth=2,
            capsize=3,
            color=MODEL_COLORS[model],
            label=model,
        )
    reference_x = np.linspace(0, 16, 50)
    ax_distractors.plot(
        reference_x,
        reference_x,
        linestyle="--",
        linewidth=1.2,
        color="#6B7280",
        label="Exact total-object counter",
    )
    ax_distractors.axhline(0, color="#111827", linewidth=0.8)
    ax_distractors.set_xlim(0, 38)
    ax_distractors.set_ylim(-0.5, 16)
    ax_distractors.set_xlabel("Mean number of distractor objects in bin")
    ax_distractors.set_ylabel(r"Mean signed error $\hat{y}-y$")
    ax_distractors.set_title("D  Distractor leakage dose response")
    ax_distractors.legend(frameon=False, fontsize=8)
    for model, ypos in (("Qwen3-VL 2B", 0.94), ("Qwen3-VL 8B", 0.86)):
        row = outcome_by_model[model]
        ax_distractors.text(
            0.98,
            ypos,
            f"{model}: r = {row['pearson_error_distractors']:.2f}",
            transform=ax_distractors.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            color=MODEL_COLORS[model],
        )

    for axis in axes.flat:
        axis.grid(axis="y", color="#D1D5DB", linewidth=0.7, alpha=0.65)
        axis.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        "0D-trained LoRA errors on the 2D held-out test",
        fontsize=15,
        fontweight="bold",
        y=0.995,
    )
    fig.text(
        0.5,
        0.012,
        "n = 360 per model; signed error = prediction − target count. "
        f"Panel D error bars are 95% bootstrap intervals "
        f"({bootstrap_samples:,} resamples within distractor-count bins).",
        ha="center",
        va="bottom",
        fontsize=8,
        color="#4B5563",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.94), h_pad=4.0, w_pad=1.8)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions",
        default=(
            "results/counting_bias/finetuning/"
            "lora_0d_1d_2d_train_condition_transfer/comparison/"
            "per_example_predictions.csv"
        ),
    )
    parser.add_argument(
        "--metadata",
        default="data/three_color_reference_1800/metadata.jsonl",
    )
    parser.add_argument(
        "--output_dir",
        default=(
            "results/counting_bias/finetuning/"
            "lora_0d_1d_2d_train_condition_transfer/comparison/error_breakdown"
        ),
    )
    parser.add_argument("--bootstrap_samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20260729)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prediction_path = Path(args.predictions).resolve()
    metadata_path = Path(args.metadata).resolve()
    output_dir = prepare_output_dir(
        Path(args.output_dir).resolve(),
        overwrite=args.overwrite,
    )
    arrays = load_arrays(prediction_path, metadata_path)
    outcome_rows, magnitude_rows, distribution_rows, distractor_rows = summarize(
        arrays,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )

    outcome_path = output_dir / "error_outcome_summary.csv"
    magnitude_path = output_dir / "absolute_error_bins.csv"
    distribution_path = output_dir / "signed_error_distribution.csv"
    distractor_path = output_dir / "distractor_leakage_bins.csv"
    summary_path = output_dir / "summary.json"
    pdf_path = output_dir / "lora_d0_to_d2_error_breakdown.pdf"

    write_csv(outcome_path, outcome_rows, list(outcome_rows[0]))
    write_csv(magnitude_path, magnitude_rows, list(magnitude_rows[0]))
    write_csv(distribution_path, distribution_rows, list(distribution_rows[0]))
    write_csv(distractor_path, distractor_rows, list(distractor_rows[0]))
    summary_path.write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "estimand": (
                    "Error distribution of seed-42 0D-trained LoRA evaluated "
                    "unchanged on the matched 2D held-out test."
                ),
                "n_per_model": 360,
                "bootstrap_samples": args.bootstrap_samples,
                "bootstrap_seed": args.seed,
                "outcomes": outcome_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    plot_breakdown(
        outcome_rows,
        magnitude_rows,
        distribution_rows,
        distractor_rows,
        output_path=pdf_path,
        bootstrap_samples=args.bootstrap_samples,
    )
    write_manifest(
        output_dir / "run_manifest.json",
        args=args,
        repo_root=REPO_ROOT,
        inputs={
            "predictions": prediction_path,
            "metadata": metadata_path,
            "analysis_script": Path(__file__).resolve(),
        },
        outputs={
            "error_outcome_summary": outcome_path,
            "absolute_error_bins": magnitude_path,
            "signed_error_distribution": distribution_path,
            "distractor_leakage_bins": distractor_path,
            "summary": summary_path,
            "pdf": pdf_path,
        },
        notes=(
            "PDF-only per-example error decomposition for 0D-trained LoRA "
            "evaluated on the 2D held-out test."
        ),
        extra={"schema_version": SCHEMA_VERSION},
    )
    print(f"Wrote error-breakdown bundle to {output_dir}")


if __name__ == "__main__":
    main()
