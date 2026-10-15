#!/usr/bin/env python3
"""Add 2D-trained LoRA to the matched train-condition transfer matrix."""

from __future__ import annotations

import argparse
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
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from genloss.artifacts import prepare_output_dir
from genloss.finetuning_style import LORA_ORANGE, RAW_GRAY
from genloss.manifest import write_manifest
from genloss.stats import bh_adjusted_pvalues, mcnemar_exact
from scripts.finetuning import analyze_lora_train_condition_transfer as prior

SCHEMA_VERSION = "lora-0d-1d-2d-train-condition-transfer-analysis-v1"
N_TEST = 360
MODELS = prior.MODELS
METHODS = (
    prior.MethodSpec("raw", "Raw", RAW_GRAY, "o", "--"),
    prior.MethodSpec("lora_train_d0", "LoRA trained on 0D", LORA_ORANGE, "s", ":"),
    prior.MethodSpec("lora_train_d1", "LoRA trained on 1D", LORA_ORANGE, "^", "-."),
    prior.MethodSpec("lora_train_d2", "LoRA trained on 2D", LORA_ORANGE, "D", "-"),
)


def load_model_grid(
    results_root: Path,
    model: prior.ModelSpec,
    expected_ids: Sequence[str],
) -> tuple[dict[str, dict[int, list[dict[str, Any]]]], dict[str, Path]]:
    grid, inputs = prior.load_model_grid(results_root, model, expected_ids)
    new_path = (
        results_root
        / "finetuning/lora_2d_transfer"
        / model.tag
        / "predictions.csv"
    )
    new_rows = prior.read_csv(new_path)
    grid["lora_train_d2"] = {}
    for level in (0, 1, 2):
        selected = [
            prior.normalize_row(
                row,
                method="lora_train_d2",
                level_field="test_distractor_groups",
            )
            for row in new_rows
            if int(row["test_distractor_groups"]) == level
        ]
        grid["lora_train_d2"][level] = prior.ordered_group(
            selected,
            expected_ids=expected_ids,
            path=new_path,
        )
        truth = [row["true_answer"] for row in grid["raw"][level]]
        if [row["true_answer"] for row in grid["lora_train_d2"][level]] != truth:
            raise ValueError(f"2D-LoRA label mismatch for {model.tag}, d={level}")
    inputs[f"{model.tag}_two_distractor_transfer"] = new_path
    inputs[f"{model.tag}_two_distractor_training_predictions"] = (
        results_root
        / "finetuning/lora_2d"
        / model.tag
        / "test_predictions.csv"
    )
    return grid, inputs


def analyze_model(
    model: prior.ModelSpec,
    grid: dict[str, dict[int, list[dict[str, Any]]]],
    *,
    samples: int,
    seed: int,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    truth = np.asarray(
        [row["true_answer"] for row in grid["raw"][0]],
        dtype=np.int64,
    )
    indices = prior.stratified_bootstrap_indices(
        truth,
        samples=samples,
        seed=seed,
    )
    accuracy_rows = []
    per_count_rows = []
    digit_rows = []
    per_example_rows = []
    for method in METHODS:
        for level in (0, 1, 2):
            rows = grid[method.key][level]
            accuracy_rows.append(
                {
                    "model_id": model.model_id,
                    "model": model.label,
                    "method": method.key,
                    "method_label": method.label,
                    "test_distractor_groups": level,
                    **prior.summarize_method(rows, indices),
                }
            )
            correct = prior.correctness(rows)
            labels = np.asarray([row["true_answer"] for row in rows])
            for count in range(1, 21):
                mask = labels == count
                per_count_rows.append(
                    {
                        "model_id": model.model_id,
                        "model": model.label,
                        "method": method.key,
                        "test_distractor_groups": level,
                        "target_count": count,
                        "n": int(mask.sum()),
                        "accuracy": float(correct[mask].mean()),
                    }
                )
            for group, mask in (
                ("1-9", labels <= 9),
                ("10-20", labels >= 10),
            ):
                digit_rows.append(
                    {
                        "model_id": model.model_id,
                        "model": model.label,
                        "method": method.key,
                        "test_distractor_groups": level,
                        "target_count_group": group,
                        "n": int(mask.sum()),
                        "accuracy": float(correct[mask].mean()),
                    }
                )

    source_transfer_rows = []
    source = prior.correctness(grid["lora_train_d2"][2])
    for target_level in (0, 1):
        target = prior.correctness(grid["lora_train_d2"][target_level])
        bootstrap_delta = (target[indices] - source[indices]).mean(axis=1)
        low, high = prior.percentile_interval(bootstrap_delta)
        source_transfer_rows.append(
            {
                "model_id": model.model_id,
                "model": model.label,
                "source_distractor_groups": 2,
                "target_distractor_groups": target_level,
                "source_accuracy": float(source.mean()),
                "target_accuracy": float(target.mean()),
                "accuracy_change": float(target.mean() - source.mean()),
                "ci_low": low,
                "ci_high": high,
            }
        )

    ids = [row["id"] for row in grid["raw"][0]]
    for index, sample_id in enumerate(ids):
        row = {
            "model_id": model.model_id,
            "model": model.label,
            "id": sample_id,
            "true_answer": int(truth[index]),
        }
        for level in (0, 1, 2):
            for method in METHODS:
                item = grid[method.key][level][index]
                row[f"d{level}_{method.key}_predicted"] = item["predicted_answer"]
                row[f"d{level}_{method.key}_correct"] = item["correct"]
        per_example_rows.append(row)
    return (
        accuracy_rows,
        source_transfer_rows,
        per_count_rows,
        digit_rows,
        per_example_rows,
    )


def add_tests(
    grids: dict[str, dict[str, dict[int, list[dict[str, Any]]]]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    primary = []
    secondary = []
    for model in MODELS:
        grid = grids[model.model_id]
        for level in (0, 1):
            new = prior.correctness(grid["lora_train_d2"][level])
            reference = prior.correctness(grid["lora_train_d1"][level])
            primary.append(
                {
                    "model_id": model.model_id,
                    "model": model.label,
                    "test_distractor_groups": level,
                    "comparison": "lora_train_d2_minus_lora_train_d1",
                    "accuracy_delta": float(new.mean() - reference.mean()),
                    "d2_correct_d1_wrong": int(
                        np.sum((new == 1) & (reference == 0))
                    ),
                    "d1_correct_d2_wrong": int(
                        np.sum((reference == 1) & (new == 0))
                    ),
                    "mcnemar_p": mcnemar_exact(new, reference),
                }
            )

        for level in (0, 1, 2):
            new = prior.correctness(grid["lora_train_d2"][level])
            raw = prior.correctness(grid["raw"][level])
            secondary.append(
                {
                    "model_id": model.model_id,
                    "model": model.label,
                    "test_distractor_groups": level,
                    "comparison": "lora_train_d2_minus_raw",
                    "accuracy_delta": float(new.mean() - raw.mean()),
                    "reference": "raw",
                    "new_correct_reference_wrong": int(
                        np.sum((new == 1) & (raw == 0))
                    ),
                    "reference_correct_new_wrong": int(
                        np.sum((raw == 1) & (new == 0))
                    ),
                    "mcnemar_p": mcnemar_exact(new, raw),
                }
            )

        for level, reference_key in (
            (2, "lora_train_d1"),
            (0, "lora_train_d0"),
        ):
            new = prior.correctness(grid["lora_train_d2"][level])
            reference = prior.correctness(grid[reference_key][level])
            secondary.append(
                {
                    "model_id": model.model_id,
                    "model": model.label,
                    "test_distractor_groups": level,
                    "comparison": f"lora_train_d2_minus_{reference_key}",
                    "accuracy_delta": float(new.mean() - reference.mean()),
                    "reference": reference_key,
                    "new_correct_reference_wrong": int(
                        np.sum((new == 1) & (reference == 0))
                    ),
                    "reference_correct_new_wrong": int(
                        np.sum((reference == 1) & (new == 0))
                    ),
                    "mcnemar_p": mcnemar_exact(new, reference),
                }
            )

    for row, adjusted in zip(
        primary,
        prior.holm_adjusted_pvalues([row["mcnemar_p"] for row in primary]),
    ):
        row["mcnemar_p_holm"] = adjusted
        row["reject_holm_0_05"] = bool(adjusted <= 0.05)
    for row, adjusted in zip(
        secondary,
        bh_adjusted_pvalues([row["mcnemar_p"] for row in secondary]),
    ):
        row["mcnemar_p_bh"] = adjusted
        row["reject_bh_0_05"] = bool(adjusted <= 0.05)
    return primary, secondary


def source_reproduction(
    results_root: Path,
    model: prior.ModelSpec,
    grid: dict[str, dict[int, list[dict[str, Any]]]],
) -> dict[str, Any]:
    path = (
        results_root
        / "finetuning/lora_2d"
        / model.tag
        / "test_predictions.csv"
    )
    recorded = {row["id"]: row for row in prior.read_csv(path)}
    rerun = grid["lora_train_d2"][2]
    prediction_matches = 0
    response_matches = 0
    correctness_matches = 0
    for row in rerun:
        old = recorded[row["id"]]
        old_prediction = old.get("predicted_answer", "")
        new_prediction = (
            "" if row["predicted_answer"] is None else str(row["predicted_answer"])
        )
        prediction_matches += int(old_prediction == new_prediction)
        response_matches += int(old.get("model_response", "") == row["model_response"])
        old_correct = int(str(old["correct"]).lower() in {"1", "true"})
        correctness_matches += int(old_correct == row["correct"])
    return {
        "model_id": model.model_id,
        "model": model.label,
        "n": len(rerun),
        "n_prediction_identical": prediction_matches,
        "n_response_identical": response_matches,
        "n_correctness_identical": correctness_matches,
        "prediction_identical_fraction": prediction_matches / len(rerun),
        "recorded_source": str(path.resolve()),
    }


def lookup_accuracy(
    rows: Sequence[dict[str, Any]],
) -> dict[tuple[str, str, int], dict[str, Any]]:
    return {
        (
            str(row["model_id"]),
            str(row["method"]),
            int(row["test_distractor_groups"]),
        ): row
        for row in rows
    }


def plot_accuracy(
    rows: Sequence[dict[str, Any]],
    output_dir: Path,
    samples: int,
) -> None:
    lookup = lookup_accuracy(rows)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.3), sharey=True)
    x = np.asarray([0, 1, 2])
    for ax, model in zip(axes, MODELS):
        for method in METHODS:
            selected = [lookup[(model.model_id, method.key, level)] for level in x]
            values = np.asarray([row["accuracy"] for row in selected])
            lows = np.asarray([row["ci_low"] for row in selected])
            highs = np.asarray([row["ci_high"] for row in selected])
            ax.errorbar(
                x,
                values,
                yerr=np.vstack([values - lows, highs - values]),
                color=method.color,
                marker=method.marker,
                linestyle=method.linestyle,
                linewidth=2,
                capsize=3,
                label=method.label,
            )
        ax.set_title(model.label)
        ax.set_xticks(x)
        ax.set_xlabel("Test distractor color groups")
        ax.grid(color="#D1D5DB", alpha=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Exact-match accuracy")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1.0))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 0.89))
    fig.text(
        0.99,
        0.015,
        f"95% target-count-stratified bootstrap intervals ({samples:,} draws).",
        ha="right",
        fontsize=8,
        color="#4B5563",
    )
    fig.savefig(
        output_dir / "lora_0d_1d_2d_train_condition_accuracy.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_matrix(rows: Sequence[dict[str, Any]], output_dir: Path) -> None:
    lookup = lookup_accuracy(rows)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5), constrained_layout=True)
    image = None
    for ax, model in zip(axes, MODELS):
        matrix = np.asarray(
            [
                [
                    lookup[(model.model_id, f"lora_train_d{train}", test)][
                        "accuracy"
                    ]
                    for test in (0, 1, 2)
                ]
                for train in (0, 1, 2)
            ]
        )
        image = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        for row_index in range(3):
            for column_index in range(3):
                value = matrix[row_index, column_index]
                color = "white" if value < 0.55 else "black"
                ax.text(
                    column_index,
                    row_index,
                    f"{100 * value:.1f}%",
                    ha="center",
                    va="center",
                    color=color,
                    fontweight="bold",
                )
        ax.set_title(model.label)
        ax.set_xticks([0, 1, 2], ["Test 0D", "Test 1D", "Test 2D"])
        ax.set_yticks([0, 1, 2], ["Train 0D", "Train 1D", "Train 2D"])
    if image is not None:
        fig.colorbar(image, ax=axes, label="Exact-match accuracy")
    fig.savefig(
        output_dir / "lora_0d_1d_2d_transfer_matrix.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_delta(rows: Sequence[dict[str, Any]], output_dir: Path) -> None:
    lookup = lookup_accuracy(rows)
    x = np.asarray([0, 1, 2])
    width = 0.34
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for index, model in enumerate(MODELS):
        delta = [
            lookup[(model.model_id, "lora_train_d2", level)]["accuracy"]
            - lookup[(model.model_id, "lora_train_d1", level)]["accuracy"]
            for level in x
        ]
        ax.bar(
            x + (index - 0.5) * width,
            delta,
            width,
            label=model.label,
            color=("#2563EB", "#059669")[index],
        )
    ax.axhline(0, color="#111827", linewidth=1)
    ax.set_xticks(x, ["0D test", "1D test", "2D test"])
    ax.set_ylabel("2D-trained LoRA − 1D-trained LoRA accuracy")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(axis="y", color="#D1D5DB", alpha=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(
        output_dir / "lora_2d_minus_1d_accuracy_difference.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)


def analyze(args: argparse.Namespace) -> None:
    results_root = Path(args.results_root).resolve()
    output_dir = prepare_output_dir(
        Path(args.output_dir).resolve(),
        overwrite=args.overwrite,
    )
    split_path = Path(args.split_file).resolve()
    split = json.loads(split_path.read_text(encoding="utf-8"))
    expected_ids = [str(value) for value in split["test"]]
    if len(expected_ids) != N_TEST:
        raise ValueError(f"Expected {N_TEST} test IDs, found {len(expected_ids)}")

    grids = {}
    manifest_inputs: dict[str, Path] = {
        "split_file": split_path,
        "protocol": (
            REPO_ROOT
            / "docs/preregistration_amendments/"
            "2026-07-28_two_distractor_lora_transfer.md"
        ),
        "analysis_script": Path(__file__).resolve(),
        "prior_analysis_helpers": (
            REPO_ROOT
            / "scripts/finetuning/analyze_lora_train_condition_transfer.py"
        ),
    }
    accuracy_rows = []
    source_transfer_rows = []
    per_count_rows = []
    digit_rows = []
    per_example_rows = []
    reproduction_rows = []
    for model_index, model in enumerate(MODELS):
        grid, inputs = load_model_grid(results_root, model, expected_ids)
        grids[model.model_id] = grid
        manifest_inputs.update(inputs)
        outputs = analyze_model(
            model,
            grid,
            samples=args.bootstrap_samples,
            seed=args.seed + model_index,
        )
        accuracy, transfer, per_count, digits, examples = outputs
        accuracy_rows.extend(accuracy)
        source_transfer_rows.extend(transfer)
        per_count_rows.extend(per_count)
        digit_rows.extend(digits)
        per_example_rows.extend(examples)
        reproduction_rows.append(source_reproduction(results_root, model, grid))

    primary_rows, secondary_rows = add_tests(grids)
    plot_accuracy(accuracy_rows, output_dir, args.bootstrap_samples)
    plot_matrix(accuracy_rows, output_dir)
    plot_delta(accuracy_rows, output_dir)

    tables = {
        "accuracy_summary.csv": accuracy_rows,
        "source_transfer_effects.csv": source_transfer_rows,
        "primary_d2_vs_d1_downward_transfer_tests.csv": primary_rows,
        "secondary_tests.csv": secondary_rows,
        "per_count_accuracy.csv": per_count_rows,
        "digit_group_accuracy.csv": digit_rows,
        "per_example_predictions.csv": per_example_rows,
        "source_reproduction.csv": reproduction_rows,
    }
    for filename, rows in tables.items():
        prior.write_csv(output_dir / filename, rows)

    summary = {
        "schema_version": SCHEMA_VERSION,
        "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_seed": args.seed,
        "n_test_per_condition": N_TEST,
        "single_training_seed": 42,
        "accuracy": accuracy_rows,
        "source_transfer_effects": source_transfer_rows,
        "primary_tests": primary_rows,
        "secondary_tests": secondary_rows,
        "source_reproduction": reproduction_rows,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    outputs = {
        path.name.replace(".", "_"): path
        for path in output_dir.iterdir()
        if path.is_file() and path.name != "run_manifest.json"
    }
    write_manifest(
        output_dir / "run_manifest.json",
        args=args,
        repo_root=REPO_ROOT,
        inputs=manifest_inputs,
        outputs=outputs,
        notes=(
            "One-seed 0D/1D/2D LoRA train-condition transfer matrix with "
            "preregistered paired tests and PDF-only figures."
        ),
        extra={"schema_version": SCHEMA_VERSION},
    )
    print(f"Wrote complete LoRA train-condition analysis to {output_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results_root", default="results/counting_bias")
    parser.add_argument(
        "--output_dir",
        default=(
            "results/counting_bias/finetuning/"
            "lora_0d_1d_2d_train_condition_transfer/comparison"
        ),
    )
    parser.add_argument(
        "--split_file",
        default="data/splits/matched_counting_seed42.json",
    )
    parser.add_argument("--bootstrap_samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20_260_728)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    analyze(parse_args())
