#!/usr/bin/env python3
"""Analyze frozen zero-distractor transfer to one and two distractor groups."""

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
from genloss.finetuning_style import METHOD_COLORS
from genloss.manifest import write_manifest
from genloss.stats import bh_adjusted_pvalues, mcnemar_exact

SCHEMA_VERSION = "zero-distractor-frozen-transfer-analysis-v1"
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
    estimand: str
    color: str
    linestyle: str


MODELS = (
    ModelSpec("Qwen3-VL 2B", "Qwen/Qwen3-VL-2B-Instruct"),
    ModelSpec("Qwen3-VL 8B", "Qwen/Qwen3-VL-8B-Instruct"),
)
METHODS = (
    MethodSpec("raw", "Raw", "greedy_generation", METHOD_COLORS["Raw"], "-"),
    MethodSpec(
        "logistic_probe",
        "Logistic probe",
        "label_assisted_readout",
        METHOD_COLORS["Logistic probe"],
        "--",
    ),
    MethodSpec(
        "mlp_probe",
        "MLP probe (0D replication)",
        "label_assisted_readout_sensitivity",
        METHOD_COLORS["MLP probe (0D replication)"],
        "--",
    ),
    MethodSpec(
        "output_layer",
        "Output-head FT",
        "greedy_generation",
        METHOD_COLORS["Output-head FT"],
        "-",
    ),
    MethodSpec("lora", "LoRA", "greedy_generation", METHOD_COLORS["LoRA"], "-"),
)
METHOD_BY_KEY = {method.key: method for method in METHODS}


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Sequence[dict[str, Any]], fields: Sequence[str]) -> None:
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
        pieces.append(rng.choice(positions, size=(samples, len(positions)), replace=True))
    return np.concatenate(pieces, axis=1)


def holm_adjusted_pvalues(pvalues: Sequence[float]) -> list[float]:
    values = np.asarray(pvalues, dtype=np.float64)
    if values.ndim != 1 or np.any((values < 0) | (values > 1) | ~np.isfinite(values)):
        raise ValueError("Holm inputs must be a finite p-value vector")
    order = np.argsort(values)
    adjusted_sorted = np.empty(len(values), dtype=np.float64)
    running = 0.0
    for rank, index in enumerate(order):
        candidate = (len(values) - rank) * values[index]
        running = max(running, candidate)
        adjusted_sorted[rank] = min(1.0, running)
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = adjusted_sorted
    return adjusted.tolist()


def normalize_rows(
    rows: Sequence[dict[str, str]],
    *,
    expected_ids: Sequence[str],
    path: Path,
) -> list[dict[str, Any]]:
    normalized = []
    for row in rows:
        normalized.append(
            {
                **row,
                "distractor_groups": int(row["distractor_groups"]),
                "true_answer": int(row["true_answer"]),
                "predicted_answer": (
                    int(row["predicted_answer"]) if row.get("predicted_answer", "") else None
                ),
                "correct": int(row["correct"]),
                "abs_error": float(row["abs_error"]) if row.get("abs_error", "") else None,
                "off_by_one": int(row.get("off_by_one", "0")),
            }
        )
    for method in sorted({str(row["method"]) for row in normalized}):
        for level in sorted({int(row["distractor_groups"]) for row in normalized}):
            subset = [
                row
                for row in normalized
                if row["method"] == method and row["distractor_groups"] == level
            ]
            if not subset:
                continue
            ids = [str(row["id"]) for row in subset]
            if len(ids) != N_TEST or ids != list(expected_ids) or len(set(ids)) != N_TEST:
                raise ValueError(f"{path}: invalid ID grid for {method}, d={level}")
    return normalized


def load_model_grid(
    results_root: Path,
    model: ModelSpec,
    expected_ids: Sequence[str],
) -> tuple[
    dict[int, dict[str, list[dict[str, Any]]]],
    dict[str, Path],
    list[dict[str, Any]],
]:
    transfer_root = results_root / "finetuning" / "distractor_transfer" / model.tag
    generative_path = transfer_root / "generative" / "predictions.csv"
    probe_path = transfer_root / "probes" / "predictions.csv"
    generative = normalize_rows(
        read_csv(generative_path),
        expected_ids=expected_ids,
        path=generative_path,
    )
    probes = normalize_rows(
        read_csv(probe_path),
        expected_ids=expected_ids,
        path=probe_path,
    )

    rows = generative + probes
    grid: dict[int, dict[str, list[dict[str, Any]]]] = {}
    for level in (0, 1, 2):
        grid[level] = {}
        for method in METHOD_BY_KEY:
            subset = [
                row
                for row in rows
                if int(row["distractor_groups"]) == level and row["method"] == method
            ]
            if len(subset) != N_TEST:
                raise ValueError(
                    f"{model.tag}: expected {N_TEST} rows for {method}, d={level}; "
                    f"found {len(subset)}"
                )
            if [row["id"] for row in subset] != list(expected_ids):
                raise ValueError(f"{model.tag}: ID order mismatch for {method}, d={level}")
            grid[level][method] = subset

    reference_truth = [row["true_answer"] for row in grid[0]["raw"]]
    for level in (0, 1, 2):
        for method in METHOD_BY_KEY:
            if [row["true_answer"] for row in grid[level][method]] != reference_truth:
                raise ValueError(f"{model.tag}: truth mismatch for {method}, d={level}")
    source_paths = {
        "raw": results_root / "finetuning" / "raw" / model.tag / "test_predictions.csv",
        "output_layer": (
            results_root / "finetuning" / "output_layer" / model.tag / "test_predictions.csv"
        ),
        "lora": results_root / "finetuning" / "lora" / model.tag / "test_predictions.csv",
    }
    source_reproduction = []
    for method, path in source_paths.items():
        recorded = read_csv(path)
        current = grid[0][method]
        if [row["id"] for row in recorded] != list(expected_ids):
            raise ValueError(f"{path}: source-record ID order mismatch")
        n_prediction_identical = sum(
            str(left.get("predicted_answer", "")) == str(right.get("predicted_answer", ""))
            for left, right in zip(current, recorded)
        )
        n_response_identical = sum(
            str(left.get("model_response", "")) == str(right.get("model_response", ""))
            for left, right in zip(current, recorded)
        )
        n_correctness_identical = sum(
            int(left["correct"]) == int(right["correct"])
            for left, right in zip(current, recorded)
        )
        source_reproduction.append(
            {
                "model_id": model.model_id,
                "model": model.label,
                "method": method,
                "n": N_TEST,
                "n_prediction_identical": n_prediction_identical,
                "n_response_identical": n_response_identical,
                "n_correctness_identical": n_correctness_identical,
                "prediction_identical_fraction": n_prediction_identical / N_TEST,
                "recorded_source": str(path),
            }
        )
    inputs = {
        f"{model.tag}_generative_transfer": generative_path,
        f"{model.tag}_probe_transfer": probe_path,
        **{
            f"{model.tag}_recorded_source_{method}": path
            for method, path in source_paths.items()
        },
    }
    return grid, inputs, source_reproduction


def correctness(rows: Sequence[dict[str, Any]]) -> np.ndarray:
    return np.asarray([int(row["correct"]) for row in rows], dtype=np.float64)


def ci(values: np.ndarray) -> tuple[float, float]:
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def analyze_model(
    model: ModelSpec,
    grid: dict[int, dict[str, list[dict[str, Any]]]],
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
    truth = np.asarray([row["true_answer"] for row in grid[0]["raw"]], dtype=np.int64)
    indices = stratified_bootstrap_indices(truth, samples=samples, seed=seed)
    arrays = {
        (level, method): correctness(grid[level][method])
        for level in (0, 1, 2)
        for method in METHOD_BY_KEY
    }
    boot = {key: values[indices].mean(axis=1) for key, values in arrays.items()}

    accuracy_rows = []
    transfer_rows = []
    per_count_rows = []
    digit_rows = []
    per_example_rows = []

    for level in (0, 1, 2):
        for method in METHODS:
            values = arrays[(level, method.key)]
            low, high = ci(boot[(level, method.key)])
            errors = [
                row["abs_error"]
                for row in grid[level][method.key]
                if row["abs_error"] is not None
            ]
            accuracy_rows.append(
                {
                    "model_id": model.model_id,
                    "model": model.label,
                    "distractor_groups": level,
                    "method": method.key,
                    "method_label": method.label,
                    "estimand": method.estimand,
                    "n": N_TEST,
                    "n_correct": int(values.sum()),
                    "accuracy": float(values.mean()),
                    "ci_low": low,
                    "ci_high": high,
                    "mae": float(np.mean(errors)) if errors else "",
                    "n_unparsed": int(sum(error is None for error in [
                        row["abs_error"] for row in grid[level][method.key]
                    ])),
                    "off_by_one_fraction": float(
                        np.mean([row["off_by_one"] for row in grid[level][method.key]])
                    ),
                }
            )
            for target in range(1, 21):
                mask = truth == target
                per_count_rows.append(
                    {
                        "model_id": model.model_id,
                        "model": model.label,
                        "distractor_groups": level,
                        "method": method.key,
                        "target_count": target,
                        "n": int(mask.sum()),
                        "accuracy": float(values[mask].mean()),
                    }
                )
            for group, mask in (
                ("counts_1_9", truth <= 9),
                ("counts_10_20", truth >= 10),
            ):
                digit_rows.append(
                    {
                        "model_id": model.model_id,
                        "model": model.label,
                        "distractor_groups": level,
                        "method": method.key,
                        "count_group": group,
                        "n": int(mask.sum()),
                        "accuracy": float(values[mask].mean()),
                    }
                )

        raw = arrays[(level, "raw")]
        for method in METHODS[1:]:
            learned = arrays[(level, method.key)]
            advantage_boot = boot[(level, method.key)] - boot[(level, "raw")]
            advantage_low, advantage_high = ci(advantage_boot)
            if level == 0:
                degradation = 0.0
                degradation_low = 0.0
                degradation_high = 0.0
                did = 0.0
                did_low = 0.0
                did_high = 0.0
            else:
                degradation_boot = boot[(level, method.key)] - boot[(0, method.key)]
                degradation_low, degradation_high = ci(degradation_boot)
                degradation = float(learned.mean() - arrays[(0, method.key)].mean())
                did_boot = advantage_boot - (
                    boot[(0, method.key)] - boot[(0, "raw")]
                )
                did_low, did_high = ci(did_boot)
                did = float(
                    (learned.mean() - raw.mean())
                    - (arrays[(0, method.key)].mean() - arrays[(0, "raw")].mean())
                )
            transfer_rows.append(
                {
                    "model_id": model.model_id,
                    "model": model.label,
                    "distractor_groups": level,
                    "method": method.key,
                    "accuracy": float(learned.mean()),
                    "degradation_from_d0": degradation,
                    "degradation_ci_low": degradation_low,
                    "degradation_ci_high": degradation_high,
                    "advantage_over_raw": float(learned.mean() - raw.mean()),
                    "advantage_ci_low": advantage_low,
                    "advantage_ci_high": advantage_high,
                    "difference_in_differences": did,
                    "did_ci_low": did_low,
                    "did_ci_high": did_high,
                }
            )

    for index, sample_id in enumerate(row["id"] for row in grid[0]["raw"]):
        item = {
            "model_id": model.model_id,
            "model": model.label,
            "id": sample_id,
            "true_answer": int(truth[index]),
        }
        for level in (0, 1, 2):
            for method in METHODS:
                item[f"d{level}_{method.key}_correct"] = int(
                    arrays[(level, method.key)][index]
                )
        per_example_rows.append(item)
    return accuracy_rows, transfer_rows, per_count_rows, digit_rows, per_example_rows


def add_tests(
    grids: dict[str, dict[int, dict[str, list[dict[str, Any]]]]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    primary = []
    secondary = []
    for model in MODELS:
        grid = grids[model.model_id]
        for level in (1, 2):
            lora = correctness(grid[level]["lora"])
            output = correctness(grid[level]["output_layer"])
            primary.append(
                {
                    "model_id": model.model_id,
                    "model": model.label,
                    "distractor_groups": level,
                    "comparison": "lora_minus_output_layer",
                    "accuracy_delta": float(lora.mean() - output.mean()),
                    "lora_correct_output_wrong": int(np.sum((lora == 1) & (output == 0))),
                    "output_correct_lora_wrong": int(np.sum((output == 1) & (lora == 0))),
                    "mcnemar_p": mcnemar_exact(lora, output),
                }
            )
            raw = correctness(grid[level]["raw"])
            for method in METHODS[1:]:
                values = correctness(grid[level][method.key])
                secondary.append(
                    {
                        "model_id": model.model_id,
                        "model": model.label,
                        "distractor_groups": level,
                        "comparison": f"{method.key}_minus_raw",
                        "method": method.key,
                        "accuracy_delta": float(values.mean() - raw.mean()),
                        "raw_wrong_method_correct": int(
                            np.sum((raw == 0) & (values == 1))
                        ),
                        "raw_correct_method_wrong": int(
                            np.sum((raw == 1) & (values == 0))
                        ),
                        "mcnemar_p": mcnemar_exact(values, raw),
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


def plot_accuracy(rows: Sequence[dict[str, Any]], output_dir: Path, samples: int) -> None:
    by_key = {
        (row["model_id"], int(row["distractor_groups"]), row["method"]): row
        for row in rows
    }
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.4), sharey=True)
    x = np.asarray([0, 1, 2])
    for ax, model in zip(axes, MODELS):
        for method in METHODS:
            selected = [by_key[(model.model_id, level, method.key)] for level in x]
            values = np.asarray([row["accuracy"] for row in selected])
            lows = np.asarray([row["ci_low"] for row in selected])
            highs = np.asarray([row["ci_high"] for row in selected])
            ax.errorbar(
                x,
                values,
                yerr=np.vstack([values - lows, highs - values]),
                color=method.color,
                linestyle=method.linestyle,
                marker="o",
                linewidth=2,
                capsize=3,
                label=method.label,
            )
        ax.set_title(model.label)
        ax.set_xticks(x)
        ax.set_xlabel("Distractor color groups")
        ax.grid(color="#D1D5DB", alpha=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Exact-match counting accuracy")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1.0))
    axes[0].set_ylim(0, 1.03)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 0.9))
    fig.text(
        0.99,
        0.015,
        f"95% target-count-stratified bootstrap intervals ({samples:,} draws). "
        "Dashed lines are diagnostic probes.",
        ha="right",
        fontsize=8,
        color="#4B5563",
    )
    fig.savefig(output_dir / "frozen_transfer_accuracy.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_advantage(rows: Sequence[dict[str, Any]], output_dir: Path) -> None:
    by_key = {
        (row["model_id"], int(row["distractor_groups"]), row["method"]): row
        for row in rows
    }
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2), sharey=True)
    x = np.asarray([0, 1, 2])
    for ax, model in zip(axes, MODELS):
        for method in METHODS[1:]:
            selected = [by_key[(model.model_id, level, method.key)] for level in x]
            values = np.asarray([row["advantage_over_raw"] for row in selected])
            lows = np.asarray([row["advantage_ci_low"] for row in selected])
            highs = np.asarray([row["advantage_ci_high"] for row in selected])
            ax.errorbar(
                x,
                values,
                yerr=np.vstack([values - lows, highs - values]),
                color=method.color,
                linestyle=method.linestyle,
                marker="o",
                linewidth=2,
                capsize=3,
                label=method.label,
            )
        ax.axhline(0, color="#111827", linewidth=1)
        ax.set_title(model.label)
        ax.set_xticks(x)
        ax.set_xlabel("Distractor color groups")
        ax.grid(color="#D1D5DB", alpha=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Accuracy advantage over raw")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1.0))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 0.9))
    fig.savefig(output_dir / "frozen_transfer_advantage_over_raw.pdf", bbox_inches="tight")
    plt.close(fig)


def analyze(args: argparse.Namespace) -> None:
    results_root = Path(args.results_root).resolve()
    output_dir = prepare_output_dir(Path(args.output_dir).resolve(), overwrite=args.overwrite)
    split_path = Path(args.split_file).resolve()
    split = json.loads(split_path.read_text(encoding="utf-8"))
    expected_ids = [str(value) for value in split["test"]]
    if len(expected_ids) != N_TEST:
        raise ValueError(f"Expected {N_TEST} test IDs, found {len(expected_ids)}")

    all_accuracy = []
    all_transfer = []
    all_per_count = []
    all_digits = []
    all_examples = []
    all_source_reproduction = []
    grids = {}
    manifest_inputs: dict[str, Path] = {
        "split_file": split_path,
        "protocol": (
            REPO_ROOT
            / "docs/preregistration_amendments/2026-07-28_zero_distractor_frozen_transfer.md"
        ),
        "probe_reconstruction_amendment": (
            REPO_ROOT
            / "docs/preregistration_amendments/"
            "2026-07-28_frozen_transfer_probe_reconstruction_amendment.md"
        ),
        "analysis_script": Path(__file__).resolve(),
    }
    for index, model in enumerate(MODELS):
        grid, inputs, source_reproduction = load_model_grid(
            results_root, model, expected_ids
        )
        grids[model.model_id] = grid
        outputs = analyze_model(
            model,
            grid,
            samples=args.bootstrap_samples,
            seed=args.seed + index,
        )
        accuracy, transfer, per_count, digits, examples = outputs
        all_accuracy.extend(accuracy)
        all_transfer.extend(transfer)
        all_per_count.extend(per_count)
        all_digits.extend(digits)
        all_examples.extend(examples)
        manifest_inputs.update(inputs)
        all_source_reproduction.extend(source_reproduction)

    primary, secondary = add_tests(grids)
    plot_accuracy(all_accuracy, output_dir, args.bootstrap_samples)
    plot_advantage(all_transfer, output_dir)

    write_csv(
        output_dir / "accuracy_summary.csv",
        all_accuracy,
        list(all_accuracy[0]),
    )
    write_csv(
        output_dir / "transfer_effects.csv",
        all_transfer,
        list(all_transfer[0]),
    )
    write_csv(
        output_dir / "primary_lora_vs_output_tests.csv",
        primary,
        list(primary[0]),
    )
    write_csv(
        output_dir / "secondary_vs_raw_tests.csv",
        secondary,
        list(secondary[0]),
    )
    write_csv(
        output_dir / "per_count_accuracy.csv",
        all_per_count,
        list(all_per_count[0]),
    )
    write_csv(
        output_dir / "digit_group_accuracy.csv",
        all_digits,
        list(all_digits[0]),
    )
    write_csv(
        output_dir / "per_example_correctness.csv",
        all_examples,
        list(all_examples[0]),
    )
    write_csv(
        output_dir / "source_reproduction.csv",
        all_source_reproduction,
        list(all_source_reproduction[0]),
    )
    summary = {
        "schema_version": SCHEMA_VERSION,
        "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_seed": args.seed,
        "n_test_per_condition": N_TEST,
        "source_reproduction": all_source_reproduction,
        "accuracy": all_accuracy,
        "transfer_effects": all_transfer,
        "primary_lora_vs_output_tests": primary,
        "secondary_vs_raw_tests": secondary,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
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
            "Paired frozen-transfer analysis with target-count-stratified bootstrap, "
            "Holm-corrected LoRA-vs-output primary tests, and BH-corrected secondary tests."
        ),
        extra={"schema_version": SCHEMA_VERSION},
    )
    print(f"Wrote frozen-transfer analysis to {output_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results_root", default="results/counting_bias")
    parser.add_argument(
        "--output_dir",
        default="results/counting_bias/finetuning/distractor_transfer/comparison",
    )
    parser.add_argument(
        "--split_file",
        default="data/splits/matched_counting_seed42.json",
    )
    parser.add_argument("--bootstrap_samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20_260_728)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    analyze(parse_args())


if __name__ == "__main__":
    main()
