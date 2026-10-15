#!/usr/bin/env python3
"""Assemble one paired comparison table over every readout and fine-tuning arm.

All arms are scored on the same 360 held-out ids of the canonical split, so the
comparison is fully paired. The arms are not equivalent estimands and the table
records which is which:

  * ``raw`` and the two fine-tuned arms are free greedy generation, parsed with
    the canonical count parser;
  * the probe arms are label-supervised readouts of a frozen prompt-final hidden
    state, fitted with task labels and selected on validation feedback.

Effect sizes are paired bootstrap deltas against ``raw`` with exact McNemar tests
and Benjamini--Hochberg adjustment inside one fully enumerated family.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from genloss.manifest import write_manifest
from genloss.stats import bh_adjusted_pvalues, bh_fdr, mcnemar_exact, paired_bootstrap_delta, wilson_ci

BASELINE_METHOD = "raw"
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 42


@dataclass(frozen=True)
class MethodSpec:
    """One comparison arm and how to read its held-out predictions."""

    key: str
    label: str
    estimand: str
    prediction_column: str
    supervision: str


METHODS: tuple[MethodSpec, ...] = (
    MethodSpec("raw", "Pretrained model", "free greedy generation", "generated_answer", "none"),
    MethodSpec("probe_logistic", "Logistic probe", "label-supervised readout", "probe_answer", "task labels + validation"),
    MethodSpec("probe_mlp", "MLP probe", "label-supervised readout", "probe_answer", "task labels + validation"),
    MethodSpec("output_layer", "Output-layer fine-tune", "free greedy generation", "predicted_answer", "task labels + validation"),
    MethodSpec("lora", "LoRA fine-tune", "free greedy generation", "predicted_answer", "task labels + validation"),
)
METHOD_BY_KEY = {method.key: method for method in METHODS}


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required prediction table is missing: {path}")
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def optional_int(value: Any) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"none", "nan", ""}:
        return None
    return int(float(text))


def prediction_paths(results_root: Path, model_tag: str, task: str, prompt_name: str, seed: int) -> dict[str, Path]:
    probe_dir = (
        results_root
        / task
        / "model_eval"
        / "probes"
        / model_tag
        / task
        / prompt_name
        / f"seed_{seed}"
    )
    finetuning_root = results_root / "finetuning"
    return {
        # The registered raw generated answers live beside the probe predictions,
        # so the baseline arm is the repository's canonical evidence rather than a
        # re-decode. A re-decode, when present, is reported as a cross-check only.
        "raw": probe_dir / "test_predictions_logistic.csv",
        "probe_logistic": probe_dir / "test_predictions_logistic.csv",
        "probe_mlp": probe_dir / "test_predictions_mlp.csv",
        "output_layer": finetuning_root / "output_layer" / model_tag / "test_predictions.csv",
        "lora": finetuning_root / "lora" / model_tag / "test_predictions.csv",
    }


def load_arm(path: Path, method: MethodSpec) -> dict[str, dict[str, Any]]:
    rows = read_csv_rows(path)
    parsed: dict[str, dict[str, Any]] = {}
    for row in rows:
        sample_id = str(row["id"])
        truth = int(row["true_answer"])
        predicted = optional_int(row.get(method.prediction_column))
        parsed[sample_id] = {
            "true_answer": truth,
            "predicted_answer": predicted,
            "correct": int(predicted == truth),
        }
    if len(parsed) != len(rows):
        raise ValueError(f"Duplicate ids in {path}")
    return parsed


def redecode_crosscheck(
    results_root: Path,
    model_tag: str,
    canonical: dict[str, dict[str, Any]],
    test_ids: Sequence[str],
) -> dict[str, Any] | None:
    """Compare the canonical raw arm with an independent re-decode, if one exists.

    bfloat16 kernels are batch-shape sensitive, so a re-decode at the fine-tuning
    evaluation batch size can flip a few borderline greedy decisions. Reporting the
    agreement keeps that known source of variation visible instead of implicit.
    """

    path = results_root / "finetuning" / "raw" / model_tag / "test_predictions.csv"
    if not path.is_file():
        return None
    rows = {str(row["id"]): row for row in read_csv_rows(path)}
    if set(rows) != set(test_ids):
        return None
    agree = 0
    correct = 0
    for sample_id in test_ids:
        predicted = optional_int(rows[sample_id].get("predicted_answer"))
        truth = int(rows[sample_id]["true_answer"])
        agree += int(predicted == canonical[sample_id]["predicted_answer"])
        correct += int(predicted == truth)
    total = len(test_ids)
    return {
        "path": str(path),
        "n": total,
        "accuracy": correct / total,
        "prediction_agreement": agree / total,
        "canonical_accuracy": sum(canonical[i]["correct"] for i in test_ids) / total,
    }


def bootstrap_mean_ci(values: Sequence[float], *, seed: int, n_boot: int) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError("Cannot bootstrap an empty sample.")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, array.size, size=(n_boot, array.size))
    samples = array[indices].mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(array.mean()), float(low), float(high)


def build(args: argparse.Namespace) -> None:
    results_root = Path(args.results_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    split = json.loads(Path(args.split_file).read_text(encoding="utf-8"))
    test_ids = [str(sample_id) for sample_id in split["test"]]

    summary_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    per_count_rows: list[dict[str, Any]] = []
    provenance: dict[str, Any] = {}

    for model_tag in args.model_tags:
        paths = prediction_paths(results_root, model_tag, args.task, args.prompt_name, args.seed)
        arms = {key: load_arm(path, METHOD_BY_KEY[key]) for key, path in paths.items()}

        for key, arm in arms.items():
            if set(arm) != set(test_ids):
                raise ValueError(f"{model_tag}/{key} does not cover the canonical test ids exactly")

        provenance[model_tag] = {
            "prediction_files": {key: str(path) for key, path in paths.items()},
            "raw_redecode_crosscheck": redecode_crosscheck(
                results_root, model_tag, arms["raw"], test_ids
            ),
        }

        truths = np.array([arms["raw"][sample_id]["true_answer"] for sample_id in test_ids])
        for key, arm in arms.items():
            arm_truths = np.array([arm[sample_id]["true_answer"] for sample_id in test_ids])
            if not np.array_equal(truths, arm_truths):
                raise ValueError(f"{model_tag}/{key} disagrees with the raw arm on ground-truth counts")

        correctness: dict[str, np.ndarray] = {}
        for method in METHODS:
            arm = arms[method.key]
            correct = np.array([arm[sample_id]["correct"] for sample_id in test_ids], dtype=int)
            predictions = [arm[sample_id]["predicted_answer"] for sample_id in test_ids]
            correctness[method.key] = correct

            errors = [
                abs(prediction - truth)
                for prediction, truth in zip(predictions, truths.tolist())
                if prediction is not None
            ]
            n_total = len(test_ids)
            n_correct = int(correct.sum())
            accuracy_low, accuracy_high = wilson_ci(n_correct, n_total)
            mae, mae_low, mae_high = bootstrap_mean_ci(
                errors, seed=BOOTSTRAP_SEED, n_boot=args.n_boot
            )
            summary_rows.append(
                {
                    "model_tag": model_tag,
                    "method": method.key,
                    "method_label": method.label,
                    "estimand": method.estimand,
                    "supervision": method.supervision,
                    "n": n_total,
                    "n_correct": n_correct,
                    "accuracy": n_correct / n_total,
                    "accuracy_ci_low": accuracy_low,
                    "accuracy_ci_high": accuracy_high,
                    "n_unparsed": sum(1 for prediction in predictions if prediction is None),
                    "mae": mae,
                    "mae_ci_low": mae_low,
                    "mae_ci_high": mae_high,
                }
            )

            for count in sorted(set(truths.tolist())):
                mask = truths == count
                per_count_rows.append(
                    {
                        "model_tag": model_tag,
                        "method": method.key,
                        "method_label": method.label,
                        "true_count": int(count),
                        "n": int(mask.sum()),
                        "n_correct": int(correct[mask].sum()),
                        "accuracy": float(correct[mask].mean()),
                    }
                )

        for method in METHODS:
            if method.key == BASELINE_METHOD:
                continue
            delta, low, high = paired_bootstrap_delta(
                correctness[method.key],
                correctness[BASELINE_METHOD],
                n_boot=args.n_boot,
                seed=BOOTSTRAP_SEED,
            )
            paired_rows.append(
                {
                    "model_tag": model_tag,
                    "method": method.key,
                    "method_label": method.label,
                    "baseline": BASELINE_METHOD,
                    "delta_accuracy": delta,
                    "delta_ci_low": low,
                    "delta_ci_high": high,
                    "mcnemar_p": mcnemar_exact(
                        correctness[method.key], correctness[BASELINE_METHOD]
                    ),
                }
            )

    pvalues = [row["mcnemar_p"] for row in paired_rows]
    adjusted = bh_adjusted_pvalues(pvalues)
    rejected = bh_fdr(pvalues, alpha=args.alpha)
    for row, adjusted_p, reject in zip(paired_rows, adjusted, rejected):
        row["bh_adjusted_p"] = adjusted_p
        row["bh_reject"] = int(reject)
        row["family_size"] = len(paired_rows)

    def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(output_dir / "method_comparison.csv", summary_rows)
    write_csv(output_dir / "paired_comparisons.csv", paired_rows)
    write_csv(output_dir / "per_count_accuracy.csv", per_count_rows)

    payload = {
        "task": args.task,
        "prompt_name": args.prompt_name,
        "split_file": str(args.split_file),
        "n_test": len(test_ids),
        "baseline_method": BASELINE_METHOD,
        "bootstrap_draws": args.n_boot,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bh_family_size": len(paired_rows),
        "bh_alpha": args.alpha,
        "methods": [
            {
                "key": method.key,
                "label": method.label,
                "estimand": method.estimand,
                "supervision": method.supervision,
            }
            for method in METHODS
        ],
        "prediction_sources": provenance,
        "summary": summary_rows,
        "paired": paired_rows,
    }
    (output_dir / "method_comparison.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    write_manifest(
        output_dir / "run_manifest.json",
        args=args,
        repo_root=REPO_ROOT,
        inputs={"split_file": args.split_file},
        outputs={
            name: output_dir / name
            for name in (
                "method_comparison.csv",
                "paired_comparisons.csv",
                "per_count_accuracy.csv",
                "method_comparison.json",
            )
        },
        notes="Paired held-out comparison of raw generation, probes, and both fine-tuning arms.",
    )

    for row in summary_rows:
        print(
            f"{row['model_tag']:<22} {row['method']:<15} "
            f"acc={row['accuracy']:.4f} [{row['accuracy_ci_low']:.4f}, {row['accuracy_ci_high']:.4f}] "
            f"mae={row['mae']:.3f}"
        )
    print(f"Wrote comparison tables to {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results_root", default="results/counting_bias")
    parser.add_argument("--output_dir", default="results/counting_bias/finetuning/method_comparison")
    parser.add_argument("--split_file", default="data/splits/matched_counting_seed42.json")
    parser.add_argument("--task", default="color_count_0distractor_1800")
    parser.add_argument("--prompt_name", default="count_answer")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--model_tags",
        nargs="+",
        default=["Qwen3-VL-2B-Instruct", "Qwen3-VL-8B-Instruct"],
    )
    parser.add_argument("--n_boot", type=int, default=BOOTSTRAP_DRAWS)
    parser.add_argument("--alpha", type=float, default=0.05)
    return parser.parse_args()


def main() -> None:
    build(parse_args())


if __name__ == "__main__":
    main()
