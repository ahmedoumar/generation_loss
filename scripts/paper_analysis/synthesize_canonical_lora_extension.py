#!/usr/bin/env python3
"""Synthesize completed schedule and intervention extension results.

Schedule inference uses one Holm family over all 36 paired arm contrasts.
Layerwise inference uses a separate Holm family over the 72 predeclared
knockout/restoration contrasts. Dose curves are descriptive.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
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
SCHEDULES = (
    "d2_only",
    "balanced_mixed",
    "curriculum_easy_to_hard",
    "curriculum_hard_to_easy",
)
SCHEDULE_LABELS = {
    "d2_only": "d2 only",
    "balanced_mixed": "Balanced mix",
    "curriculum_easy_to_hard": "Easy to hard",
    "curriculum_hard_to_easy": "Hard to easy",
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
    array = np.asarray(values, dtype=float)
    order = np.argsort(array)
    ranked = array[order]
    adjusted_ranked = np.maximum.accumulate(
        np.asarray([(len(array) - index) * value for index, value in enumerate(ranked)])
    )
    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = np.minimum(1.0, adjusted_ranked)
    return adjusted.tolist()


def keyed(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    result = {row["id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Prediction IDs are not unique")
    return result


def align(
    first: dict[str, dict[str, str]], second: dict[str, dict[str, str]]
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    if set(first) != set(second):
        raise ValueError("Paired prediction IDs differ")
    ids = sorted(first)
    return [first[value] for value in ids], [second[value] for value in ids]


def summarize(rows: list[dict[str, str]]) -> dict[str, Any]:
    if len(rows) != 360:
        raise ValueError(f"Expected 360 predictions, got {len(rows)}")
    correct = [int(row["correct"]) for row in rows]
    errors = [float(row["abs_error"]) for row in rows]
    return {
        "n": len(rows),
        "n_correct": sum(correct),
        "accuracy": float(np.mean(correct)),
        "mae": float(np.mean(errors)),
    }


def schedule_prediction_path(extension: Path, canonical: Path, model: str, arm: str) -> Path:
    if arm == "d2_only":
        return canonical / model / "d2/full_r16/seed_42/predictions.csv"
    return extension / "training" / model / arm / "seed_42/predictions.csv"


def schedule_checkpoint(extension: Path, canonical: Path, model: str, arm: str) -> int:
    if arm == "d2_only":
        path = canonical / model / "d2/full_r16/seed_42/summary.json"
        return int(json.loads(path.read_text(encoding="utf-8"))["selected_epoch"])
    path = extension / "training" / model / arm / "seed_42/summary.json"
    return int(json.loads(path.read_text(encoding="utf-8"))["selected_macro_checkpoint"])


def schedule_analysis(
    extension: Path, canonical: Path
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[Path]]:
    inputs: set[Path] = set()
    summaries: list[dict[str, Any]] = []
    contrasts: list[dict[str, Any]] = []
    cache = {}
    for model in MODELS:
        for arm in SCHEDULES:
            path = schedule_prediction_path(extension, canonical, model, arm)
            inputs.add(path)
            checkpoint = schedule_checkpoint(extension, canonical, model, arm)
            inputs.add(path.parent / "summary.json")
            all_rows = read_csv(path)
            for target in DOMAINS:
                rows = [
                    row
                    for row in all_rows
                    if row["domain"] == target and row["split"] == "test"
                ]
                cache[(model, arm, target)] = keyed(rows)
                summaries.append(
                    {
                        "model_tag": model,
                        "schedule": arm,
                        "selected_checkpoint": checkpoint,
                        "target_domain": target,
                        **summarize(rows),
                    }
                )
        for target in DOMAINS:
            for arm_a, arm_b in itertools.combinations(SCHEDULES, 2):
                rows_a, rows_b = align(
                    cache[(model, arm_a, target)],
                    cache[(model, arm_b, target)],
                )
                correct_a = [int(row["correct"]) for row in rows_a]
                correct_b = [int(row["correct"]) for row in rows_b]
                contrasts.append(
                    {
                        "model_tag": model,
                        "target_domain": target,
                        "schedule_a": arm_a,
                        "schedule_b": arm_b,
                        "n": len(rows_a),
                        "accuracy_a": float(np.mean(correct_a)),
                        "accuracy_b": float(np.mean(correct_b)),
                        "delta_accuracy_pp": 100
                        * (float(np.mean(correct_a)) - float(np.mean(correct_b))),
                        "a_correct_b_wrong": sum(
                            a and not b for a, b in zip(correct_a, correct_b)
                        ),
                        "a_wrong_b_correct": sum(
                            b and not a for a, b in zip(correct_a, correct_b)
                        ),
                        "mcnemar_p": mcnemar_exact(correct_a, correct_b),
                    }
                )
    if len(contrasts) != 36:
        raise RuntimeError(f"Expected 36 schedule contrasts, got {len(contrasts)}")
    adjusted = holm_adjusted_pvalues([row["mcnemar_p"] for row in contrasts])
    for row, value in zip(contrasts, adjusted):
        row["mcnemar_p_holm_36"] = value
        row["reject_holm_0_05"] = value < 0.05
    return summaries, contrasts, sorted(inputs)


def canonical_knockout_rows(
    canonical: Path, model: str, target: str, variant: str
) -> list[dict[str, str]]:
    path = canonical / model / "d2/full_r16_knockouts/seed_42/predictions.csv"
    rows = [
        row
        for row in read_csv(path)
        if row["variant"] == variant
        and int(row["train_distractor_groups"]) == 2
        and int(row["test_distractor_groups"]) == int(target[1])
    ]
    if len(rows) != 360:
        raise ValueError(f"Canonical knockout endpoint has {len(rows)} rows")
    return rows


def new_intervention_rows(
    extension: Path, model: str, target: str, variant: str
) -> list[dict[str, str]]:
    path = extension / "interventions" / model / "d2_full_r16/seed_42/predictions.csv"
    rows = [
        row
        for row in read_csv(path)
        if row["variant"] == variant and row["target_domain"] == target
    ]
    if len(rows) != 360:
        raise ValueError(f"New intervention cell has {len(rows)} rows")
    return rows


def endpoint_rows(
    extension: Path,
    canonical: Path,
    model: str,
    target: str,
    family: str,
    dose: float,
) -> list[dict[str, str]]:
    if dose == 0.0:
        return canonical_knockout_rows(
            canonical, model, target, f"full_lora_no_{family}"
        )
    if dose == 1.0:
        return canonical_knockout_rows(
            canonical, model, target, "full_lora_reproduced"
        )
    token = str(dose).replace(".", "p")
    return new_intervention_rows(
        extension, model, target, f"{family}_scale_{token}"
    )


def intervention_analysis(
    extension: Path, canonical: Path
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[Path],
]:
    inputs: set[Path] = set()
    dose_rows: list[dict[str, Any]] = []
    block_rows: list[dict[str, Any]] = []
    contrasts: list[dict[str, Any]] = []
    for model in MODELS:
        new_path = (
            extension / "interventions" / model / "d2_full_r16/seed_42/predictions.csv"
        )
        knockout_path = (
            canonical / model / "d2/full_r16_knockouts/seed_42/predictions.csv"
        )
        full_path = (
            canonical / model / "d2/full_r16/seed_42/predictions.csv"
        )
        inputs.update(
            {
                new_path,
                new_path.parent / "summary.json",
                knockout_path,
                knockout_path.parent / "summary.json",
                full_path,
            }
        )
        full_all = read_csv(full_path)
        knockout_all = read_csv(knockout_path)
        for target in DOMAINS:
            full = [
                row
                for row in full_all
                if row["domain"] == target and row["split"] == "test"
            ]
            reproduced = [
                row
                for row in knockout_all
                if row["variant"] == "full_lora_reproduced"
                and row["test_distractor_groups"] == target[1]
            ]
            full_rows, reproduced_rows = align(keyed(full), keyed(reproduced))
            if any(
                first["predicted_answer"] != second["predicted_answer"]
                for first, second in zip(full_rows, reproduced_rows)
            ):
                raise RuntimeError(
                    f"Intact endpoint does not reproduce Full LoRA: {model} {target}"
                )
        for family in ("attention", "mlp"):
            for target in DOMAINS:
                for dose in (0.0, 0.25, 0.5, 0.75, 1.0):
                    rows = endpoint_rows(
                        extension, canonical, model, target, family, dose
                    )
                    dose_rows.append(
                        {
                            "model_tag": model,
                            "source_domain": "d2",
                            "target_domain": target,
                            "family": family,
                            "relative_scale": dose,
                            **summarize(rows),
                        }
                    )
                intact = keyed(
                    endpoint_rows(extension, canonical, model, target, family, 1.0)
                )
                family_off = keyed(
                    endpoint_rows(extension, canonical, model, target, family, 0.0)
                )
                for kind, baseline_name, baseline in (
                    ("block_knockout", "intact_full", intact),
                    ("block_restore", "family_off", family_off),
                ):
                    for block in ("early", "middle", "late"):
                        suffix = "knockout" if kind == "block_knockout" else "restore"
                        variant = f"{family}_{block}_{suffix}"
                        rows = new_intervention_rows(
                            extension, model, target, variant
                        )
                        metrics = summarize(rows)
                        block_rows.append(
                            {
                                "model_tag": model,
                                "source_domain": "d2",
                                "target_domain": target,
                                "family": family,
                                "block": block,
                                "kind": kind,
                                "baseline": baseline_name,
                                "variant": variant,
                                **metrics,
                            }
                        )
                        variant_rows, baseline_rows = align(keyed(rows), baseline)
                        correct_variant = [
                            int(row["correct"]) for row in variant_rows
                        ]
                        correct_baseline = [
                            int(row["correct"]) for row in baseline_rows
                        ]
                        contrasts.append(
                            {
                                "model_tag": model,
                                "target_domain": target,
                                "family": family,
                                "block": block,
                                "kind": kind,
                                "variant": variant,
                                "baseline": baseline_name,
                                "n": len(rows),
                                "accuracy_variant": float(np.mean(correct_variant)),
                                "accuracy_baseline": float(np.mean(correct_baseline)),
                                "delta_accuracy_pp": 100
                                * (
                                    float(np.mean(correct_variant))
                                    - float(np.mean(correct_baseline))
                                ),
                                "variant_correct_baseline_wrong": sum(
                                    a and not b
                                    for a, b in zip(
                                        correct_variant, correct_baseline
                                    )
                                ),
                                "variant_wrong_baseline_correct": sum(
                                    b and not a
                                    for a, b in zip(
                                        correct_variant, correct_baseline
                                    )
                                ),
                                "mcnemar_p": mcnemar_exact(
                                    correct_variant, correct_baseline
                                ),
                            }
                        )
    if len(contrasts) != 72:
        raise RuntimeError(f"Expected 72 block contrasts, got {len(contrasts)}")
    adjusted = holm_adjusted_pvalues([row["mcnemar_p"] for row in contrasts])
    for row, value in zip(contrasts, adjusted):
        row["mcnemar_p_holm_72"] = value
        row["reject_holm_0_05"] = value < 0.05
    return dose_rows, block_rows, contrasts, sorted(inputs)


def schedule_plot(rows: list[dict[str, Any]], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    colors = ("#333333", "#0072b2", "#009e73", "#d55e00")
    for axis, model in zip(axes, MODELS):
        for arm, color in zip(SCHEDULES, colors):
            subset = [
                row
                for row in rows
                if row["model_tag"] == model and row["schedule"] == arm
            ]
            subset.sort(key=lambda row: DOMAINS.index(row["target_domain"]))
            axis.plot(
                range(3),
                [100 * row["accuracy"] for row in subset],
                marker="o",
                color=color,
                label=SCHEDULE_LABELS[arm],
            )
        axis.set_title(model.split("-")[2])
        axis.set_xticks(range(3), DOMAINS)
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Fixed-protocol schedule comparison (single seed)")
    fig.tight_layout(rect=(0, 0.14, 1, 0.93))
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def dose_plot(rows: list[dict[str, Any]], output: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10.3, 6.0), sharex=True, sharey=True)
    for model_index, model in enumerate(MODELS):
        for target_index, target in enumerate(DOMAINS):
            axis = axes[model_index, target_index]
            for family, color in (("attention", "#0072b2"), ("mlp", "#d55e00")):
                subset = [
                    row
                    for row in rows
                    if row["model_tag"] == model
                    and row["target_domain"] == target
                    and row["family"] == family
                ]
                subset.sort(key=lambda row: row["relative_scale"])
                axis.plot(
                    [row["relative_scale"] for row in subset],
                    [100 * row["accuracy"] for row in subset],
                    marker="o",
                    color=color,
                    label=family,
                )
            axis.set_title(f"{model.split('-')[2]} | {target}")
            axis.grid(alpha=0.2)
    axes[0, 0].set_ylabel("Accuracy (%)")
    axes[1, 0].set_ylabel("Accuracy (%)")
    for axis in axes[1]:
        axis.set_xlabel("Relative family scale")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("d2-trained Full-LoRA family dose response")
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--extension_root", default="results/canonical_lora_extension_v1"
    )
    parser.add_argument("--canonical_root", default="results/canonical_lora_v1")
    parser.add_argument(
        "--output_dir", default="results/canonical_lora_extension_v1/analysis"
    )
    args = parser.parse_args()
    extension = (REPO_ROOT / args.extension_root).resolve()
    canonical = (REPO_ROOT / args.canonical_root).resolve()
    output = (REPO_ROOT / args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)

    schedule_rows, schedule_contrasts, schedule_inputs = schedule_analysis(
        extension, canonical
    )
    dose_rows, block_rows, block_contrasts, intervention_inputs = (
        intervention_analysis(extension, canonical)
    )
    write_csv(
        output / "schedule_summary.csv",
        schedule_rows,
        [
            "model_tag",
            "schedule",
            "selected_checkpoint",
            "target_domain",
            "n",
            "n_correct",
            "accuracy",
            "mae",
        ],
    )
    write_csv(
        output / "schedule_contrasts.csv",
        schedule_contrasts,
        list(schedule_contrasts[0]),
    )
    write_csv(
        output / "intervention_dose_summary.csv",
        dose_rows,
        list(dose_rows[0]),
    )
    write_csv(
        output / "intervention_block_summary.csv",
        block_rows,
        list(block_rows[0]),
    )
    write_csv(
        output / "intervention_block_contrasts.csv",
        block_contrasts,
        list(block_contrasts[0]),
    )
    schedule_plot(schedule_rows, output / "schedule_accuracy.pdf")
    dose_plot(dose_rows, output / "intervention_dose_response.pdf")

    outputs = [
        output / name
        for name in (
            "schedule_summary.csv",
            "schedule_contrasts.csv",
            "intervention_dose_summary.csv",
            "intervention_block_summary.csv",
            "intervention_block_contrasts.csv",
            "schedule_accuracy.pdf",
            "intervention_dose_response.pdf",
        )
    ]
    inputs = sorted(set(schedule_inputs + intervention_inputs))
    manifest = {
        "schema_version": "canonical-lora-extension-synthesis-v1",
        "analysis_status": "post_hoc_exploratory",
        "single_training_seed": True,
        "schedule_multiplicity": "Holm over 36 paired exact McNemar contrasts",
        "layer_multiplicity": "Holm over 72 paired exact McNemar contrasts",
        "dose_inference": "descriptive",
        "inputs": {
            str(path.relative_to(REPO_ROOT)): sha256_file(path) for path in inputs
        },
        "outputs": {
            str(path.relative_to(REPO_ROOT)): sha256_file(path) for path in outputs
        },
    }
    (output / "synthesis_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"Wrote {len(schedule_rows)} schedule cells, {len(schedule_contrasts)} "
        f"schedule contrasts, {len(dose_rows)} dose cells, and "
        f"{len(block_contrasts)} block contrasts to {output}"
    )


if __name__ == "__main__":
    main()
