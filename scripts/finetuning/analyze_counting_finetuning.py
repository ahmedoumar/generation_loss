#!/usr/bin/env python3
"""Compare raw generation, frozen probes, LoRA, and output-head fine-tuning.

All five methods are evaluated on the canonical 360-example held-out split of
``color_count_0distractor_1800``.  The two probes are label-assisted readouts;
the raw, LoRA, and output-layer values are greedy generation accuracies.  The
script keeps those estimands explicit while placing their accuracies on one
requested comparison plot.
"""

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

SCHEMA_VERSION = "counting-finetuning-comparison-v1"
TASK = "color_count_0distractor_1800"
PROMPT = "count_answer"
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


MODELS = (
    ModelSpec("Qwen3-VL 2B", "Qwen/Qwen3-VL-2B-Instruct"),
    ModelSpec("Qwen3-VL 8B", "Qwen/Qwen3-VL-8B-Instruct"),
)
METHODS = (
    MethodSpec("raw", "Raw", "greedy_generation"),
    MethodSpec("logistic_probe", "Logistic probe", "label_assisted_readout"),
    MethodSpec("mlp_probe", "MLP probe", "label_assisted_readout"),
    MethodSpec("lora", "LoRA", "greedy_generation"),
    MethodSpec("output_layer", "Output-layer FT", "greedy_generation"),
)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Sequence[dict[str, Any]], fieldnames: Sequence[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in fieldnames} for row in rows)


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def validate_ids(rows: Sequence[dict[str, str]], expected_ids: Sequence[str], path: Path) -> None:
    ids = [row.get("id", "") for row in rows]
    if len(ids) != N_TEST:
        raise ValueError(f"{path}: expected {N_TEST} rows, found {len(ids)}")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate test ids")
    if ids != list(expected_ids):
        missing = sorted(set(expected_ids) - set(ids))
        unexpected = sorted(set(ids) - set(expected_ids))
        if missing or unexpected:
            raise ValueError(
                f"{path}: test ID coverage mismatch; "
                f"missing={missing[:4]} unexpected={unexpected[:4]}"
            )
        raise ValueError(f"{path}: test IDs are not in the registered split order")


def parse_binary(rows: Sequence[dict[str, str]], field: str, path: Path) -> np.ndarray:
    values: list[int] = []
    for index, row in enumerate(rows):
        raw = row.get(field)
        if raw not in {"0", "1"}:
            raise ValueError(f"{path}: row {index} has non-binary {field}={raw!r}")
        values.append(int(raw))
    return np.asarray(values, dtype=np.int8)


def parse_truth(rows: Sequence[dict[str, str]], path: Path) -> np.ndarray:
    values = np.asarray([int(row["true_answer"]) for row in rows], dtype=np.int64)
    if np.any((values < 1) | (values > 20)):
        raise ValueError(f"{path}: true answers fall outside [1, 20]")
    return values


def probe_paths(results_root: Path, model: ModelSpec) -> tuple[Path, Path]:
    base = (
        results_root
        / TASK
        / "model_eval"
        / "probes"
        / model.tag
        / TASK
        / PROMPT
        / "seed_42"
    )
    return base / "test_predictions_logistic.csv", base / "test_predictions_mlp.csv"


def intervention_dir(results_root: Path, method: str, model: ModelSpec) -> Path:
    return results_root / "finetuning" / method / model.tag


def validate_training_summary(
    summary: dict[str, Any],
    *,
    path: Path,
    model: ModelSpec,
    expected_method: str,
    observed_correct: np.ndarray,
) -> None:
    expected = {
        "model_id": model.model_id,
        "task": TASK,
        "prompt_name": PROMPT,
        "seed": 42,
        "method": expected_method,
    }
    for key, value in expected.items():
        if summary.get(key) != value:
            raise ValueError(f"{path}: expected {key}={value!r}, found {summary.get(key)!r}")
    test = summary.get("test")
    if not isinstance(test, dict):
        raise ValueError(f"{path}: missing test summary")
    if int(test.get("n", -1)) != N_TEST:
        raise ValueError(f"{path}: unexpected test n={test.get('n')!r}")
    observed_accuracy = float(observed_correct.mean())
    if not np.isclose(float(test.get("accuracy", -1.0)), observed_accuracy, atol=1e-12):
        raise ValueError(
            f"{path}: test accuracy does not match per-example predictions "
            f"({test.get('accuracy')!r} vs {observed_accuracy})"
        )


def load_model_predictions(
    results_root: Path,
    model: ModelSpec,
    expected_ids: Sequence[str],
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Path]]:
    logistic_path, mlp_path = probe_paths(results_root, model)
    logistic_rows = read_csv(logistic_path)
    mlp_rows = read_csv(mlp_path)
    validate_ids(logistic_rows, expected_ids, logistic_path)
    validate_ids(mlp_rows, expected_ids, mlp_path)

    truth = parse_truth(logistic_rows, logistic_path)
    mlp_truth = parse_truth(mlp_rows, mlp_path)
    if not np.array_equal(truth, mlp_truth):
        raise ValueError(f"{model.tag}: probe truth labels disagree")

    raw = parse_binary(logistic_rows, "model_correct", logistic_path)
    mlp_raw = parse_binary(mlp_rows, "model_correct", mlp_path)
    if not np.array_equal(raw, mlp_raw):
        raise ValueError(f"{model.tag}: raw correctness differs between probe files")
    if [row.get("generated_answer") for row in logistic_rows] != [
        row.get("generated_answer") for row in mlp_rows
    ]:
        raise ValueError(f"{model.tag}: raw generated answers differ between probe files")

    arrays = {
        "raw": raw,
        "logistic_probe": parse_binary(logistic_rows, "probe_correct", logistic_path),
        "mlp_probe": parse_binary(mlp_rows, "probe_correct", mlp_path),
    }
    inputs: dict[str, Path] = {
        f"{model.tag}_logistic_predictions": logistic_path,
        f"{model.tag}_mlp_predictions": mlp_path,
    }

    for key, directory_name, summary_method, checkpoint_name in (
        ("lora", "lora", "lora", "lora_adapter.pt"),
        (
            "output_layer",
            "output_layer",
            "output_layer_finetune",
            "output_head.pt",
        ),
    ):
        directory = intervention_dir(results_root, directory_name, model)
        predictions_path = directory / "test_predictions.csv"
        summary_path = directory / "summary.json"
        checkpoint_path = directory / checkpoint_name
        manifest_path = directory / "run_manifest.json"
        rows = read_csv(predictions_path)
        validate_ids(rows, expected_ids, predictions_path)
        method_truth = parse_truth(rows, predictions_path)
        if not np.array_equal(truth, method_truth):
            raise ValueError(f"{model.tag}: {key} truth labels disagree with probes")
        correct = parse_binary(rows, "correct", predictions_path)
        summary = read_json(summary_path)
        validate_training_summary(
            summary,
            path=summary_path,
            model=model,
            expected_method=summary_method,
            observed_correct=correct,
        )
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        arrays[key] = correct
        inputs[f"{model.tag}_{key}_predictions"] = predictions_path
        inputs[f"{model.tag}_{key}_summary"] = summary_path
        inputs[f"{model.tag}_{key}_checkpoint"] = checkpoint_path
        inputs[f"{model.tag}_{key}_manifest"] = manifest_path

    if set(arrays) != {method.key for method in METHODS}:
        raise AssertionError(f"{model.tag}: incomplete method grid")
    return truth, arrays, inputs


def stratified_bootstrap_indices(
    strata: Sequence[int],
    *,
    samples: int,
    seed: int,
) -> np.ndarray:
    labels = np.asarray(strata)
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("strata must be a non-empty one-dimensional sequence")
    if samples <= 0:
        raise ValueError("samples must be positive")
    rng = np.random.default_rng(seed)
    pieces: list[np.ndarray] = []
    for label in sorted(np.unique(labels).tolist()):
        positions = np.flatnonzero(labels == label)
        pieces.append(rng.choice(positions, size=(samples, len(positions)), replace=True))
    return np.concatenate(pieces, axis=1)


def summarize_model(
    model: ModelSpec,
    truth: np.ndarray,
    arrays: dict[str, np.ndarray],
    *,
    bootstrap_samples: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    indices = stratified_bootstrap_indices(truth, samples=bootstrap_samples, seed=seed)
    ordered = np.stack([arrays[method.key] for method in METHODS]).astype(np.float64)
    bootstrap = ordered[:, indices].mean(axis=2)

    summary_rows: list[dict[str, Any]] = []
    for method_index, method in enumerate(METHODS):
        correct = arrays[method.key]
        low, high = np.quantile(bootstrap[method_index], [0.025, 0.975])
        summary_rows.append(
            {
                "model_id": model.model_id,
                "model": model.label,
                "method": method.key,
                "method_label": method.label,
                "estimand": method.estimand,
                "n_test": len(correct),
                "n_correct": int(correct.sum()),
                "accuracy": float(correct.mean()),
                "ci_low": float(low),
                "ci_high": float(high),
                "ci_method": (
                    f"target-count-stratified percentile bootstrap; "
                    f"{bootstrap_samples} draws"
                ),
            }
        )

    raw = arrays["raw"]
    paired_rows: list[dict[str, Any]] = []
    for method_index, method in enumerate(METHODS[1:], start=1):
        correct = arrays[method.key]
        delta_bootstrap = bootstrap[method_index] - bootstrap[0]
        low, high = np.quantile(delta_bootstrap, [0.025, 0.975])
        paired_rows.append(
            {
                "model_id": model.model_id,
                "model": model.label,
                "comparison": f"{method.key}_minus_raw",
                "method": method.key,
                "estimand": method.estimand,
                "accuracy_delta": float(correct.mean() - raw.mean()),
                "ci_low": float(low),
                "ci_high": float(high),
                "raw_wrong_method_correct": int(np.sum((raw == 0) & (correct == 1))),
                "raw_correct_method_wrong": int(np.sum((raw == 1) & (correct == 0))),
                "mcnemar_p": mcnemar_exact(correct, raw),
            }
        )

    per_example: list[dict[str, Any]] = []
    for index in range(len(truth)):
        row: dict[str, Any] = {
            "model_id": model.model_id,
            "model": model.label,
            "id_order": index,
            "true_answer": int(truth[index]),
        }
        for method in METHODS:
            row[f"{method.key}_correct"] = int(arrays[method.key][index])
        per_example.append(row)
    return summary_rows, paired_rows, per_example


def add_adjusted_pvalues(rows: list[dict[str, Any]]) -> None:
    adjusted = bh_adjusted_pvalues([float(row["mcnemar_p"]) for row in rows])
    for row, value in zip(rows, adjusted):
        row["mcnemar_p_bh"] = value
        row["mcnemar_reject_bh_0_05"] = bool(value <= 0.05)


def plot_comparison(
    rows: Sequence[dict[str, Any]],
    pdf_path: Path,
    png_path: Path,
    bootstrap_samples: int,
) -> None:
    by_key = {(row["model_id"], row["method"]): row for row in rows}
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    x = np.arange(len(MODELS), dtype=float)
    width = 0.15
    offsets = (np.arange(len(METHODS)) - (len(METHODS) - 1) / 2.0) * width
    colors = tuple(METHOD_COLORS[method.key] for method in METHODS)
    hatches = ("", "//", "xx", "", "")

    for method_index, (method, color, hatch) in enumerate(zip(METHODS, colors, hatches)):
        method_rows = [by_key[(model.model_id, method.key)] for model in MODELS]
        values = np.asarray([float(row["accuracy"]) for row in method_rows])
        lows = np.asarray([float(row["ci_low"]) for row in method_rows])
        highs = np.asarray([float(row["ci_high"]) for row in method_rows])
        xpos = x + offsets[method_index]
        bars = ax.bar(
            xpos,
            values,
            width=width,
            label=method.label,
            color=color,
            edgecolor="#111827",
            linewidth=0.7,
            hatch=hatch,
            yerr=np.vstack([values - lows, highs - values]),
            capsize=3,
            error_kw={"elinewidth": 1.0, "capthick": 1.0},
            zorder=3,
        )
        for bar, value, high in zip(bars, values, highs):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                high + 0.008,
                f"{100 * value:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=0,
            )

    ax.set_xticks(x, [model.label for model in MODELS])
    ax.set_ylabel("Held-out counting accuracy")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylim(0.0, 1.04)
    ax.grid(axis="y", color="#D1D5DB", linewidth=0.8, alpha=0.75, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=5,
        frameon=False,
    )
    fig.tight_layout(rect=(0.0, 0.075, 1.0, 0.95))
    fig.text(
        0.99,
        0.018,
        "Error bars: 95% target-count-stratified bootstrap intervals "
        f"({bootstrap_samples:,} draws)",
        ha="right",
        va="bottom",
        fontsize=8,
        color="#4B5563",
    )
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=240, bbox_inches="tight")
    plt.close(fig)


def build_comparison(args: argparse.Namespace) -> None:
    results_root = Path(args.results_root).resolve()
    split_path = Path(args.split_file).resolve()
    split = read_json(split_path)
    expected_ids = split.get("test")
    if not isinstance(expected_ids, list) or len(expected_ids) != N_TEST:
        raise ValueError(f"{split_path}: expected exactly {N_TEST} registered test IDs")

    all_summary: list[dict[str, Any]] = []
    all_paired: list[dict[str, Any]] = []
    all_examples: list[dict[str, Any]] = []
    manifest_inputs: dict[str, Path] = {
        "split_file": split_path,
        "analysis_script": Path(__file__).resolve(),
        "registered_protocol": REPO_ROOT / "docs/preregistration_amendments/2026-07-28_zero_distractor_adaptation.md",
    }
    for model_index, model in enumerate(MODELS):
        truth, arrays, inputs = load_model_predictions(results_root, model, expected_ids)
        summary, paired, examples = summarize_model(
            model,
            truth,
            arrays,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed + model_index,
        )
        for row, sample_id in zip(examples, expected_ids):
            row["id"] = sample_id
        all_summary.extend(summary)
        all_paired.extend(paired)
        all_examples.extend(examples)
        manifest_inputs.update(inputs)

    add_adjusted_pvalues(all_paired)
    if args.validate_only:
        print(
            f"Validated {len(MODELS)} models x {len(METHODS)} methods on "
            f"{N_TEST} held-out examples; no outputs written."
        )
        return

    output_dir = prepare_output_dir(Path(args.output_dir).resolve(), overwrite=args.overwrite)
    figure_names = (
        "counting_bias__raw_probe_lora_output_finetuning.pdf",
        "counting_bias__raw_probe_lora_output_finetuning.png",
    )
    accuracy_path = output_dir / "comparison_accuracy.csv"
    paired_path = output_dir / "paired_effects.csv"
    examples_path = output_dir / "per_example_correctness.csv"
    summary_path = output_dir / "summary.json"
    local_pdf = output_dir / figure_names[0]
    local_png = output_dir / figure_names[1]

    write_csv(
        accuracy_path,
        all_summary,
        [
            "model_id",
            "model",
            "method",
            "method_label",
            "estimand",
            "n_test",
            "n_correct",
            "accuracy",
            "ci_low",
            "ci_high",
            "ci_method",
        ],
    )
    write_csv(
        paired_path,
        all_paired,
        [
            "model_id",
            "model",
            "comparison",
            "method",
            "estimand",
            "accuracy_delta",
            "ci_low",
            "ci_high",
            "raw_wrong_method_correct",
            "raw_correct_method_wrong",
            "mcnemar_p",
            "mcnemar_p_bh",
            "mcnemar_reject_bh_0_05",
        ],
    )
    write_csv(
        examples_path,
        all_examples,
        [
            "model_id",
            "model",
            "id_order",
            "id",
            "true_answer",
            *[f"{method.key}_correct" for method in METHODS],
        ],
    )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "task": TASK,
        "prompt_name": PROMPT,
        "seed": args.seed,
        "bootstrap_samples": args.bootstrap_samples,
        "n_test_per_model": N_TEST,
        "estimand_note": (
            "Raw, LoRA, and output-layer values are greedy generation accuracies. "
            "Logistic and MLP values are label-assisted frozen-representation readouts."
        ),
        "models": {
            model.model_id: {
                row["method"]: {
                    key: row[key]
                    for key in ("estimand", "n_correct", "accuracy", "ci_low", "ci_high")
                }
                for row in all_summary
                if row["model_id"] == model.model_id
            }
            for model in MODELS
        },
    }
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    plot_comparison(all_summary, local_pdf, local_png, args.bootstrap_samples)
    outputs = {
        "comparison_accuracy": accuracy_path,
        "paired_effects": paired_path,
        "per_example_correctness": examples_path,
        "summary": summary_path,
        "comparison_pdf": local_pdf,
        "comparison_png": local_png,
    }
    write_manifest(
        output_dir / "run_manifest.json",
        args=args,
        repo_root=REPO_ROOT,
        inputs=manifest_inputs,
        outputs=outputs,
        notes=(
            "Held-out 0-distractor comparison of raw generation, two label-assisted "
            "probes, decoder LoRA, and detached output-layer fine-tuning."
        ),
        extra={"schema_version": SCHEMA_VERSION},
    )
    print(f"Wrote comparison artifacts to {output_dir}")
    print(f"Wrote comparison plot to {local_pdf}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results_root", default="results/counting_bias")
    parser.add_argument(
        "--output_dir",
        default="results/counting_bias/finetuning/comparison",
    )
    parser.add_argument("--split_file", default="data/splits/matched_counting_seed42.json")
    parser.add_argument("--bootstrap_samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validate_only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    build_comparison(parse_args())


if __name__ == "__main__":
    main()
