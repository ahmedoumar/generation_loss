#!/usr/bin/env python3
"""Compare 0D- and 1D-trained LoRA transfer across matched test conditions."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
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
from genloss.finetuning_style import LORA_ORANGE, RAW_GRAY
from genloss.manifest import write_manifest
from genloss.stats import bh_adjusted_pvalues, mcnemar_exact

SCHEMA_VERSION = "lora-train-condition-transfer-analysis-v1"
N_TEST = 360


@dataclass(frozen=True)
class ModelSpec:
    label: str
    model_id: str

    @property
    def tag(self) -> str:
        return self.model_id.rsplit("/", 1)[-1]


@dataclass(frozen=True)
class MethodSpec:
    key: str
    label: str
    color: str
    marker: str
    linestyle: str


MODELS = (
    ModelSpec("Qwen3-VL 2B", "Qwen/Qwen3-VL-2B-Instruct"),
    ModelSpec("Qwen3-VL 8B", "Qwen/Qwen3-VL-8B-Instruct"),
)
METHODS = (
    MethodSpec("raw", "Raw", RAW_GRAY, "o", "--"),
    MethodSpec("lora_train_d0", "LoRA trained on 0D", LORA_ORANGE, "s", ":"),
    MethodSpec("lora_train_d1", "LoRA trained on 1D", LORA_ORANGE, "^", "-."),
)
METHOD_BY_KEY = {method.key: method for method in METHODS}


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty table: {path}")
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in fields} for row in rows)


def stratified_bootstrap_indices(
    strata: Sequence[int],
    *,
    samples: int,
    seed: int,
) -> np.ndarray:
    labels = np.asarray(strata)
    if labels.ndim != 1 or not labels.size:
        raise ValueError("strata must be a non-empty vector")
    rng = np.random.default_rng(seed)
    pieces = []
    for label in sorted(np.unique(labels).tolist()):
        positions = np.flatnonzero(labels == label)
        pieces.append(
            rng.choice(positions, size=(samples, len(positions)), replace=True)
        )
    return np.concatenate(pieces, axis=1)


def holm_adjusted_pvalues(pvalues: Sequence[float]) -> list[float]:
    values = np.asarray(pvalues, dtype=np.float64)
    if values.ndim != 1 or np.any((values < 0) | (values > 1) | ~np.isfinite(values)):
        raise ValueError("Holm inputs must be finite p-values")
    order = np.argsort(values)
    adjusted_sorted = np.empty(len(values), dtype=np.float64)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(values) - rank) * values[index])
        adjusted_sorted[rank] = min(1.0, running)
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = adjusted_sorted
    return adjusted.tolist()


def normalize_row(
    row: dict[str, str],
    *,
    method: str,
    level_field: str,
) -> dict[str, Any]:
    predicted = row.get("predicted_answer", "")
    return {
        **row,
        "method": method,
        "test_distractor_groups": int(row[level_field]),
        "true_answer": int(row["true_answer"]),
        "predicted_answer": int(predicted) if predicted else None,
        "correct": int(str(row["correct"]).lower() in {"1", "true"}),
    }


def ordered_group(
    rows: Sequence[dict[str, Any]],
    *,
    expected_ids: Sequence[str],
    path: Path,
) -> list[dict[str, Any]]:
    by_id = {str(row["id"]): row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError(f"Duplicate IDs in {path}")
    missing = set(expected_ids) - set(by_id)
    extra = set(by_id) - set(expected_ids)
    if missing or extra:
        raise ValueError(
            f"ID mismatch in {path}: missing={len(missing)}, extra={len(extra)}"
        )
    return [by_id[sample_id] for sample_id in expected_ids]


def load_model_grid(
    results_root: Path,
    model: ModelSpec,
    expected_ids: Sequence[str],
) -> tuple[dict[str, dict[int, list[dict[str, Any]]]], dict[str, Path]]:
    old_path = (
        results_root
        / "finetuning/distractor_transfer"
        / model.tag
        / "generative/predictions.csv"
    )
    new_path = (
        results_root
        / "finetuning/lora_1d_transfer"
        / model.tag
        / "predictions.csv"
    )
    old_rows = read_csv(old_path)
    new_rows = read_csv(new_path)
    grid: dict[str, dict[int, list[dict[str, Any]]]] = {
        method.key: {} for method in METHODS
    }
    for level in (0, 1, 2):
        for old_method, key in (("raw", "raw"), ("lora", "lora_train_d0")):
            selected = [
                normalize_row(
                    row,
                    method=key,
                    level_field="distractor_groups",
                )
                for row in old_rows
                if row["method"] == old_method
                and int(row["distractor_groups"]) == level
            ]
            grid[key][level] = ordered_group(
                selected,
                expected_ids=expected_ids,
                path=old_path,
            )
        selected = [
            normalize_row(
                row,
                method="lora_train_d1",
                level_field="test_distractor_groups",
            )
            for row in new_rows
            if int(row["test_distractor_groups"]) == level
        ]
        grid["lora_train_d1"][level] = ordered_group(
            selected,
            expected_ids=expected_ids,
            path=new_path,
        )

    for level in (0, 1, 2):
        truth = [row["true_answer"] for row in grid["raw"][level]]
        for method in METHODS[1:]:
            if [row["true_answer"] for row in grid[method.key][level]] != truth:
                raise ValueError(
                    f"Label mismatch for {model.tag}, d={level}, {method.key}"
                )
    return grid, {
        f"{model.tag}_zero_distractor_transfer": old_path,
        f"{model.tag}_one_distractor_transfer": new_path,
        f"{model.tag}_one_distractor_training_predictions": (
            results_root
            / "finetuning/lora_1d"
            / model.tag
            / "test_predictions.csv"
        ),
    }


def correctness(rows: Sequence[dict[str, Any]]) -> np.ndarray:
    return np.asarray([row["correct"] for row in rows], dtype=np.float64)


def predictions(rows: Sequence[dict[str, Any]]) -> np.ndarray:
    return np.asarray(
        [
            float(row["predicted_answer"])
            if row["predicted_answer"] is not None
            else np.nan
            for row in rows
        ],
        dtype=np.float64,
    )


def percentile_interval(values: np.ndarray) -> tuple[float, float]:
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def summarize_method(
    rows: Sequence[dict[str, Any]],
    indices: np.ndarray,
) -> dict[str, Any]:
    truth = np.asarray([row["true_answer"] for row in rows], dtype=np.float64)
    predicted = predictions(rows)
    parsed = np.isfinite(predicted)
    correct = correctness(rows)
    accuracy_samples = correct[indices].mean(axis=1)
    low, high = percentile_interval(accuracy_samples)
    errors = predicted[parsed] - truth[parsed]
    return {
        "n": len(rows),
        "n_correct": int(correct.sum()),
        "accuracy": float(correct.mean()),
        "ci_low": low,
        "ci_high": high,
        "n_unparsed": int((~parsed).sum()),
        "mae": float(np.mean(np.abs(errors))) if errors.size else None,
        "mean_signed_error": float(np.mean(errors)) if errors.size else None,
        "overcount_fraction": float(np.mean(errors > 0)) if errors.size else None,
        "undercount_fraction": float(np.mean(errors < 0)) if errors.size else None,
        "off_by_one_fraction": float(np.mean(np.abs(errors) == 1))
        if errors.size
        else None,
    }


def analyze_model(
    model: ModelSpec,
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
    indices = stratified_bootstrap_indices(truth, samples=samples, seed=seed)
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
                    **summarize_method(rows, indices),
                }
            )
            values = correctness(rows)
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
                        "accuracy": float(values[mask].mean()),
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
                        "accuracy": float(values[mask].mean()),
                    }
                )

    source_transfer_rows = []
    source = correctness(grid["lora_train_d1"][1])
    for target_level in (0, 2):
        target = correctness(grid["lora_train_d1"][target_level])
        samples_delta = (target[indices] - source[indices]).mean(axis=1)
        low, high = percentile_interval(samples_delta)
        source_transfer_rows.append(
            {
                "model_id": model.model_id,
                "model": model.label,
                "source_distractor_groups": 1,
                "target_distractor_groups": target_level,
                "source_accuracy": float(source.mean()),
                "target_accuracy": float(target.mean()),
                "accuracy_change": float(target.mean() - source.mean()),
                "ci_low": low,
                "ci_high": high,
            }
        )

    for index, sample_id in enumerate(
        [row["id"] for row in grid["raw"][0]]
    ):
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
        one = correctness(grid["lora_train_d1"][2])
        zero = correctness(grid["lora_train_d0"][2])
        primary.append(
            {
                "model_id": model.model_id,
                "model": model.label,
                "test_distractor_groups": 2,
                "comparison": "lora_train_d1_minus_lora_train_d0",
                "accuracy_delta": float(one.mean() - zero.mean()),
                "d1_correct_d0_wrong": int(np.sum((one == 1) & (zero == 0))),
                "d0_correct_d1_wrong": int(np.sum((zero == 1) & (one == 0))),
                "mcnemar_p": mcnemar_exact(one, zero),
            }
        )
        for level in (0, 1):
            one = correctness(grid["lora_train_d1"][level])
            zero = correctness(grid["lora_train_d0"][level])
            secondary.append(
                {
                    "model_id": model.model_id,
                    "model": model.label,
                    "test_distractor_groups": level,
                    "comparison": "lora_train_d1_minus_lora_train_d0",
                    "accuracy_delta": float(one.mean() - zero.mean()),
                    "reference": "lora_train_d0",
                    "new_correct_reference_wrong": int(
                        np.sum((one == 1) & (zero == 0))
                    ),
                    "reference_correct_new_wrong": int(
                        np.sum((zero == 1) & (one == 0))
                    ),
                    "mcnemar_p": mcnemar_exact(one, zero),
                }
            )
        for level in (0, 1, 2):
            one = correctness(grid["lora_train_d1"][level])
            raw = correctness(grid["raw"][level])
            secondary.append(
                {
                    "model_id": model.model_id,
                    "model": model.label,
                    "test_distractor_groups": level,
                    "comparison": "lora_train_d1_minus_raw",
                    "accuracy_delta": float(one.mean() - raw.mean()),
                    "reference": "raw",
                    "new_correct_reference_wrong": int(
                        np.sum((one == 1) & (raw == 0))
                    ),
                    "reference_correct_new_wrong": int(
                        np.sum((raw == 1) & (one == 0))
                    ),
                    "mcnemar_p": mcnemar_exact(one, raw),
                }
            )
    for row, adjusted in zip(
        primary,
        holm_adjusted_pvalues([row["mcnemar_p"] for row in primary]),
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
    model: ModelSpec,
    grid: dict[str, dict[int, list[dict[str, Any]]]],
) -> dict[str, Any]:
    path = (
        results_root
        / "finetuning/lora_1d"
        / model.tag
        / "test_predictions.csv"
    )
    recorded = {row["id"]: row for row in read_csv(path)}
    rerun = grid["lora_train_d1"][1]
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


def accuracy_lookup(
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
    lookup = accuracy_lookup(rows)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2), sharey=True)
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
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 0.9))
    fig.text(
        0.99,
        0.015,
        f"95% target-count-stratified bootstrap intervals ({samples:,} draws).",
        ha="right",
        fontsize=8,
        color="#4B5563",
    )
    fig.savefig(
        output_dir / "lora_train_condition_transfer_accuracy.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_transfer_matrix(
    rows: Sequence[dict[str, Any]],
    output_dir: Path,
) -> None:
    lookup = accuracy_lookup(rows)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1), constrained_layout=True)
    last_image = None
    for ax, model in zip(axes, MODELS):
        matrix = np.asarray(
            [
                [
                    lookup[(model.model_id, "lora_train_d0", level)]["accuracy"]
                    for level in (0, 1, 2)
                ],
                [
                    lookup[(model.model_id, "lora_train_d1", level)]["accuracy"]
                    for level in (0, 1, 2)
                ],
            ]
        )
        last_image = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        for row_index in range(2):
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
        ax.set_xticks([0, 1, 2], ["0D", "1D", "2D"])
        ax.set_yticks([0, 1], ["Train 0D", "Train 1D"])
        ax.set_xlabel("Test condition")
    if last_image is not None:
        fig.colorbar(last_image, ax=axes, label="Exact-match accuracy")
    fig.savefig(
        output_dir / "lora_train_condition_transfer_matrix.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_delta(
    rows: Sequence[dict[str, Any]],
    output_dir: Path,
) -> None:
    lookup = accuracy_lookup(rows)
    x = np.asarray([0, 1, 2])
    width = 0.34
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for index, model in enumerate(MODELS):
        delta = [
            lookup[(model.model_id, "lora_train_d1", level)]["accuracy"]
            - lookup[(model.model_id, "lora_train_d0", level)]["accuracy"]
            for level in x
        ]
        ax.bar(
            x + (index - 0.5) * width,
            delta,
            width,
            label=model.label,
            color=("#2563EB", "#7C3AED")[index],
        )
    ax.axhline(0, color="#111827", linewidth=1)
    ax.set_xticks(x, ["0D test", "1D test", "2D test"])
    ax.set_ylabel("1D-trained LoRA − 0D-trained LoRA accuracy")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(axis="y", color="#D1D5DB", alpha=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(
        output_dir / "lora_train_condition_accuracy_difference.pdf",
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
            "2026-07-28_one_distractor_lora_transfer.md"
        ),
        "analysis_script": Path(__file__).resolve(),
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
    plot_transfer_matrix(accuracy_rows, output_dir)
    plot_delta(accuracy_rows, output_dir)

    tables = {
        "accuracy_summary.csv": accuracy_rows,
        "source_transfer_effects.csv": source_transfer_rows,
        "primary_d1_vs_d0_lora_tests.csv": primary_rows,
        "secondary_tests.csv": secondary_rows,
        "per_count_accuracy.csv": per_count_rows,
        "digit_group_accuracy.csv": digit_rows,
        "per_example_predictions.csv": per_example_rows,
        "source_reproduction.csv": reproduction_rows,
    }
    for filename, rows in tables.items():
        write_csv(output_dir / filename, rows)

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
            "One-seed comparison of raw, 0D-trained LoRA, and 1D-trained LoRA "
            "with paired stratified bootstrap, preregistered tests, and PDF-only figures."
        ),
        extra={"schema_version": SCHEMA_VERSION},
    )
    print(f"Wrote LoRA train-condition transfer analysis to {output_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results_root", default="results/counting_bias")
    parser.add_argument(
        "--output_dir",
        default=(
            "results/counting_bias/finetuning/lora_train_condition_transfer/"
            "comparison"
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
