#!/usr/bin/env python3
"""Analyze existing component arms and the d0 transfer collapse.

This post-hoc extension reads only immutable canonical-v1 per-example test
predictions. Component contrasts use paired exact McNemar tests with one Holm
family over the 36 predeclared contrasts. Collapse diagnostics are descriptive
and retain signed errors so that systematic overcounting is not hidden by MAE.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
for candidate in (str(REPO_ROOT), str(SRC_DIR)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from genloss.stats import mcnemar_exact

MODELS = ("Qwen3-VL-2B-Instruct", "Qwen3-VL-8B-Instruct")
DOMAINS = ("d0", "d1", "d2")
COMPONENT_METHODS = (
    "attention_r16",
    "mlp_r16",
    "attention_parameter_matched",
    "full_r16",
)
D0_METHODS = (
    "raw",
    "output_head",
    "full_r16",
    "attention_r16",
    "mlp_r16",
    "attention_parameter_matched",
)
METHOD_LABELS = {
    "raw": "Raw",
    "output_head": "Head",
    "full_r16": "Full",
    "attention_r16": "Att-r16",
    "mlp_r16": "MLP-r16",
    "attention_parameter_matched": "Att-param",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: list[str]) -> None:
    rows = list(rows)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field) for field in fields} for row in rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def holm_adjusted_pvalues(values: list[float]) -> list[float]:
    if not values:
        return []
    array = np.asarray(values, dtype=float)
    if np.any(~np.isfinite(array)) or np.any((array < 0) | (array > 1)):
        raise ValueError("Holm inputs must be finite p-values in [0, 1]")
    order = np.argsort(array)
    ranked = array[order]
    adjusted_ranked = np.maximum.accumulate(
        np.asarray([(len(array) - index) * value for index, value in enumerate(ranked)])
    )
    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = np.minimum(1.0, adjusted_ranked)
    return adjusted.tolist()


def prediction_path(root: Path, model: str, source: str, method: str) -> Path:
    if method == "raw":
        return root / model / "raw" / "seed_42" / "predictions.csv"
    return root / model / source / method / "seed_42" / "predictions.csv"


def paired_rows(path: Path, target: str) -> dict[str, dict[str, str]]:
    rows = [
        row
        for row in read_csv(path)
        if row["domain"] == target and row["split"] == "test"
    ]
    if len(rows) != 360:
        raise ValueError(f"{path} has {len(rows)} {target} test rows, expected 360")
    keyed = {row["id"]: row for row in rows}
    if len(keyed) != len(rows):
        raise ValueError(f"{path} has duplicate test IDs")
    return keyed


def align(
    first: dict[str, dict[str, str]], second: dict[str, dict[str, str]]
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    if set(first) != set(second):
        raise ValueError("Paired prediction IDs differ")
    ids = sorted(first)
    return [first[value] for value in ids], [second[value] for value in ids]


def accuracy(rows: Iterable[dict[str, str]]) -> float:
    values = [int(row["correct"]) for row in rows]
    return float(np.mean(values))


def mae(rows: Iterable[dict[str, str]]) -> float:
    return float(np.mean([float(row["abs_error"]) for row in rows]))


def component_analysis(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[Path]]:
    summary: list[dict[str, Any]] = []
    contrasts: list[dict[str, Any]] = []
    inputs: set[Path] = set()
    cache: dict[tuple[str, str, str, str], dict[str, dict[str, str]]] = {}
    for model in MODELS:
        for source in DOMAINS:
            for target in DOMAINS:
                for method in COMPONENT_METHODS:
                    path = prediction_path(root, model, source, method)
                    inputs.add(path)
                    rows = paired_rows(path, target)
                    cache[(model, source, target, method)] = rows
                    summary.append(
                        {
                            "model_tag": model,
                            "source_domain": source,
                            "target_domain": target,
                            "method": method,
                            "n": len(rows),
                            "n_correct": sum(int(row["correct"]) for row in rows.values()),
                            "accuracy": accuracy(rows.values()),
                            "mae": mae(rows.values()),
                        }
                    )
                for first_method, second_method, contrast_name in (
                    ("attention_r16", "mlp_r16", "attention_r16_minus_mlp_r16"),
                    (
                        "attention_parameter_matched",
                        "mlp_r16",
                        "attention_parameter_matched_minus_mlp_r16",
                    ),
                ):
                    first, second = align(
                        cache[(model, source, target, first_method)],
                        cache[(model, source, target, second_method)],
                    )
                    correct_first = [int(row["correct"]) for row in first]
                    correct_second = [int(row["correct"]) for row in second]
                    n_first_only = sum(a and not b for a, b in zip(correct_first, correct_second))
                    n_second_only = sum(b and not a for a, b in zip(correct_first, correct_second))
                    contrasts.append(
                        {
                            "model_tag": model,
                            "source_domain": source,
                            "target_domain": target,
                            "contrast": contrast_name,
                            "method_a": first_method,
                            "method_b": second_method,
                            "n": len(first),
                            "accuracy_a": float(np.mean(correct_first)),
                            "accuracy_b": float(np.mean(correct_second)),
                            "delta_accuracy_pp": 100.0
                            * (float(np.mean(correct_first)) - float(np.mean(correct_second))),
                            "mae_a": mae(first),
                            "mae_b": mae(second),
                            "delta_mae": mae(first) - mae(second),
                            "a_correct_b_wrong": n_first_only,
                            "a_wrong_b_correct": n_second_only,
                            "mcnemar_p": mcnemar_exact(correct_first, correct_second),
                        }
                    )
    if len(contrasts) != 36:
        raise RuntimeError(f"Expected 36 component contrasts, got {len(contrasts)}")
    adjusted = holm_adjusted_pvalues([row["mcnemar_p"] for row in contrasts])
    for row, value in zip(contrasts, adjusted):
        row["mcnemar_p_holm_36"] = value
        row["reject_holm_0_05"] = value < 0.05
    return summary, contrasts, sorted(inputs)


def load_metadata(data_dir: Path) -> dict[str, dict[str, Any]]:
    rows = {}
    with (data_dir / "metadata.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            rows[str(row["id"])] = row
    return rows


def safe_corr(first: np.ndarray, second: np.ndarray) -> float:
    if np.std(first) == 0 or np.std(second) == 0:
        return float("nan")
    return float(np.corrcoef(first, second)[0, 1])


def d0_diagnostics(
    root: Path, protocol: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[Path]]:
    domain_paths = {
        row["name"]: REPO_ROOT / row["data_dir"] for row in protocol["domains"]
    }
    metadata = {domain: load_metadata(path) for domain, path in domain_paths.items()}
    inputs: set[Path] = {path / "metadata.jsonl" for path in domain_paths.values()}
    diagnostics: list[dict[str, Any]] = []
    per_count: list[dict[str, Any]] = []
    for model in MODELS:
        for target in ("d1", "d2"):
            raw_path = prediction_path(root, model, "d0", "raw")
            inputs.add(raw_path)
            raw = paired_rows(raw_path, target)
            for method in D0_METHODS:
                path = prediction_path(root, model, "d0", method)
                inputs.add(path)
                rows = paired_rows(path, target)
                method_rows, raw_rows = align(rows, raw)
                predicted = np.asarray([int(row["predicted_answer"]) for row in method_rows])
                truth = np.asarray([int(row["true_answer"]) for row in method_rows])
                signed = predicted - truth
                correct = np.asarray([int(row["correct"]) for row in method_rows], dtype=bool)
                distractors = np.asarray(
                    [int(metadata[target][row["id"]]["distractor_count"]) for row in method_rows]
                )
                total_objects = np.asarray(
                    [int(metadata[target][row["id"]]["total_objects"]) for row in method_rows]
                )
                design = np.column_stack(
                    [np.ones(len(rows)), truth.astype(float), distractors.astype(float)]
                )
                coefficients, _, _, _ = np.linalg.lstsq(design, signed.astype(float), rcond=None)
                raw_correct = np.asarray([int(row["correct"]) for row in raw_rows], dtype=bool)
                diagnostics.append(
                    {
                        "model_tag": model,
                        "source_domain": "d0",
                        "target_domain": target,
                        "method": method,
                        "n": len(rows),
                        "accuracy": float(np.mean(correct)),
                        "mae": float(np.mean(np.abs(signed))),
                        "mean_signed_error": float(np.mean(signed)),
                        "median_signed_error": float(np.median(signed)),
                        "undercount_fraction": float(np.mean(signed < 0)),
                        "exact_fraction": float(np.mean(signed == 0)),
                        "overcount_fraction": float(np.mean(signed > 0)),
                        "signed_error_distractor_correlation": safe_corr(signed, distractors),
                        "signed_error_total_object_correlation": safe_corr(signed, total_objects),
                        "partial_signed_error_slope_per_distractor_adjusting_target": float(
                            coefficients[2]
                        ),
                        "raw_wrong_to_method_correct": int(np.sum((~raw_correct) & correct)),
                        "raw_correct_to_method_wrong": int(np.sum(raw_correct & (~correct))),
                    }
                )
                for count in range(1, 21):
                    mask = truth == count
                    per_count.append(
                        {
                            "model_tag": model,
                            "source_domain": "d0",
                            "target_domain": target,
                            "method": method,
                            "target_count": count,
                            "n": int(np.sum(mask)),
                            "accuracy": float(np.mean(correct[mask])),
                            "mae": float(np.mean(np.abs(signed[mask]))),
                            "mean_signed_error": float(np.mean(signed[mask])),
                        }
                    )
    return diagnostics, per_count, sorted(inputs)


def component_plot(rows: list[dict[str, Any]], output: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.1), sharex=True, sharey=True)
    colors = {
        "attention_r16": "#2f6db0",
        "mlp_r16": "#d55e00",
        "attention_parameter_matched": "#009e73",
        "full_r16": "#333333",
    }
    for model_index, model in enumerate(MODELS):
        for source_index, source in enumerate(DOMAINS):
            axis = axes[model_index, source_index]
            for method in COMPONENT_METHODS:
                subset = [
                    row
                    for row in rows
                    if row["model_tag"] == model
                    and row["source_domain"] == source
                    and row["method"] == method
                ]
                subset.sort(key=lambda row: DOMAINS.index(row["target_domain"]))
                axis.plot(
                    range(3),
                    [100 * row["accuracy"] for row in subset],
                    marker="o",
                    color=colors[method],
                    label=METHOD_LABELS[method],
                )
            axis.set_title(f"{model.split('-')[2]} | train {source}")
            axis.set_xticks(range(3), DOMAINS)
            axis.grid(alpha=0.2)
    axes[0, 0].set_ylabel("Accuracy (%)")
    axes[1, 0].set_ylabel("Accuracy (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Canonical component-only transfer (single seed)")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def collapse_plot(rows: list[dict[str, Any]], output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.5), sharex=True, sharey=True)
    shown = ("raw", "output_head", "full_r16", "attention_r16", "mlp_r16")
    for model_index, model in enumerate(MODELS):
        for target_index, target in enumerate(("d1", "d2")):
            axis = axes[model_index, target_index]
            for method in shown:
                subset = [
                    row
                    for row in rows
                    if row["model_tag"] == model
                    and row["target_domain"] == target
                    and row["method"] == method
                ]
                subset.sort(key=lambda row: row["target_count"])
                axis.plot(
                    [row["target_count"] for row in subset],
                    [row["mean_signed_error"] for row in subset],
                    marker=".",
                    linewidth=1.2,
                    label=METHOD_LABELS[method],
                )
            axis.axhline(0, color="black", linewidth=0.7)
            axis.set_title(f"{model.split('-')[2]} | d0 to {target}")
            axis.grid(alpha=0.2)
    axes[0, 0].set_ylabel("Mean prediction - target")
    axes[1, 0].set_ylabel("Mean prediction - target")
    axes[1, 0].set_xlabel("Target count")
    axes[1, 1].set_xlabel("Target count")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False)
    fig.suptitle("Error signature of d0-trained off-domain transfer")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        default="configs/finetuning/canonical_lora_extension_v1.json",
    )
    parser.add_argument("--canonical_root", default="results/canonical_lora_v1")
    parser.add_argument("--output_dir", default="results/canonical_lora_extension_v1/analysis")
    args = parser.parse_args()

    protocol_path = (REPO_ROOT / args.protocol).resolve()
    canonical_root = (REPO_ROOT / args.canonical_root).resolve()
    output_dir = (REPO_ROOT / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))

    component_rows, contrast_rows, component_inputs = component_analysis(canonical_root)
    diagnostic_rows, per_count_rows, diagnostic_inputs = d0_diagnostics(
        canonical_root, protocol
    )
    write_csv(
        output_dir / "component_summary.csv",
        component_rows,
        ["model_tag", "source_domain", "target_domain", "method", "n", "n_correct", "accuracy", "mae"],
    )
    write_csv(
        output_dir / "component_contrasts.csv",
        contrast_rows,
        [
            "model_tag",
            "source_domain",
            "target_domain",
            "contrast",
            "method_a",
            "method_b",
            "n",
            "accuracy_a",
            "accuracy_b",
            "delta_accuracy_pp",
            "mae_a",
            "mae_b",
            "delta_mae",
            "a_correct_b_wrong",
            "a_wrong_b_correct",
            "mcnemar_p",
            "mcnemar_p_holm_36",
            "reject_holm_0_05",
        ],
    )
    write_csv(
        output_dir / "d0_transfer_diagnostics.csv",
        diagnostic_rows,
        list(diagnostic_rows[0]),
    )
    write_csv(
        output_dir / "d0_transfer_per_count.csv",
        per_count_rows,
        list(per_count_rows[0]),
    )
    component_plot(component_rows, output_dir / "component_transfer.pdf")
    collapse_plot(per_count_rows, output_dir / "d0_transfer_signed_error.pdf")

    inputs = sorted(set(component_inputs + diagnostic_inputs + [protocol_path]))
    outputs = [
        output_dir / name
        for name in (
            "component_summary.csv",
            "component_contrasts.csv",
            "d0_transfer_diagnostics.csv",
            "d0_transfer_per_count.csv",
            "component_transfer.pdf",
            "d0_transfer_signed_error.pdf",
        )
    ]
    manifest = {
        "schema_version": "canonical-lora-extension-analysis-v1",
        "analysis_status": "post_hoc_exploratory",
        "single_optimization_seed": True,
        "component_multiplicity": "Holm over 36 predeclared paired exact McNemar contrasts",
        "diagnostic_inference": "descriptive; coefficients do not identify causal effects",
        "inputs": {str(path.relative_to(REPO_ROOT)): sha256_file(path) for path in inputs},
        "outputs": {str(path.relative_to(REPO_ROOT)): sha256_file(path) for path in outputs},
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"Wrote {len(component_rows)} component cells, {len(contrast_rows)} paired "
        f"contrasts, and {len(diagnostic_rows)} d0 diagnostics to {output_dir}"
    )


if __name__ == "__main__":
    main()
