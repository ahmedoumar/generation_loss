#!/usr/bin/env python3
"""Build canonical LoRA comparison tables and figures from validated run artifacts.

This script never evaluates a model or recomputes predictions. By default it
fails unless the full locked matrix, shared raw baselines, and full-LoRA family
knockouts are complete. Probe artifacts are intentionally excluded.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from genloss.experiment_contract import expand_runs, load_protocol, validate_protocol
from genloss.finetuning_style import (
    ATTENTION_BLUE,
    LORA_ORANGE,
    MLP_PURPLE,
    OUTPUT_HEAD_GREEN,
    RAW_GRAY,
)
from genloss.manifest import write_manifest
from genloss.run_artifacts import read_jsonl, validate_canonical_run
from scripts.finetuning.run_canonical_lora_matrix import validate_knockout_run

DEFAULT_PROTOCOL = (
    REPO_ROOT / "configs/finetuning/canonical_lora_counting_v1.json"
)
METHOD_ORDER = (
    "raw",
    "output_head",
    "full_r16",
    "attention_r16",
    "mlp_r16",
    "attention_parameter_matched",
)
METHOD_LABELS = {
    "raw": "Raw (shared)",
    "output_head": "Output head (readout)",
    "full_r16": "Full LoRA, r=16",
    "attention_r16": "Attention, r=16",
    "mlp_r16": "MLP, r=16",
    "attention_parameter_matched": "Attention, parameter-matched",
}
METHOD_COLORS = {
    "raw": RAW_GRAY,
    "output_head": OUTPUT_HEAD_GREEN,
    "full_r16": LORA_ORANGE,
    "attention_r16": ATTENTION_BLUE,
    "mlp_r16": MLP_PURPLE,
    "attention_parameter_matched": ATTENTION_BLUE,
}
METHOD_LINESTYLES = {
    "raw": "--",
    "output_head": "-.",
    "full_r16": "-",
    "attention_r16": "-",
    "mlp_r16": "-",
    "attention_parameter_matched": ":",
}
METHOD_MARKERS = {
    "raw": "o",
    "output_head": "D",
    "full_r16": "o",
    "attention_r16": "^",
    "mlp_r16": "s",
    "attention_parameter_matched": "v",
}
KNOCKOUT_ORDER = (
    "full_lora_reproduced",
    "full_lora_no_attention",
    "full_lora_no_mlp",
)
KNOCKOUT_LABELS = {
    "full_lora_reproduced": "Full LoRA",
    "full_lora_no_attention": "Attention residual off",
    "full_lora_no_mlp": "MLP residual off",
}
KNOCKOUT_COLORS = {
    "full_lora_reproduced": LORA_ORANGE,
    "full_lora_no_attention": MLP_PURPLE,
    "full_lora_no_mlp": ATTENTION_BLUE,
}
KNOCKOUT_MARKERS = {
    "full_lora_reproduced": "o",
    "full_lora_no_attention": "s",
    "full_lora_no_mlp": "^",
}
MODEL_SHORT = {
    "Qwen3-VL-2B-Instruct": "Qwen3-VL 2B",
    "Qwen3-VL-8B-Instruct": "Qwen3-VL 8B",
}


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"{path} must contain a JSON object")
    return payload


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def require_identity(summary: dict[str, Any], run) -> None:
    expected = {
        "model_id": run.model_id,
        "model_tag": run.model_tag,
        "canonical_method": run.method,
        "source_domain": run.source_domain,
        "seed": run.seed,
        "requested_model_revision": run.model_revision,
        "resolved_model_revision": run.model_revision,
    }
    drift = {
        key: (summary.get(key), value)
        for key, value in expected.items()
        if summary.get(key) != value
    }
    if drift:
        raise ValueError(f"Canonical summary identity drift in {run.output_dir}: {drift}")


def collect_artifacts(
    protocol: dict[str, Any],
    *,
    results_root: Path,
    allow_incomplete: bool,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Path],
    list[str],
]:
    domains = [domain["name"] for domain in protocol["domains"]]
    n_test = int(protocol["split"]["expected_sizes"]["test"])
    n_val = int(protocol["split"]["expected_sizes"]["val"])
    seed = int(protocol["training_seed"])
    rows: list[dict[str, Any]] = []
    loss_rows: list[dict[str, Any]] = []
    knockout_rows: list[dict[str, Any]] = []
    inputs: dict[str, Path] = {}
    missing: list[str] = []

    for model in protocol["models"]:
        run_dir = results_root / model["model_tag"] / "raw" / f"seed_{seed}"
        if not (run_dir / "summary.json").is_file():
            missing.append(f"raw:{model['model_tag']}")
            continue
        validate_canonical_run(
            run_dir,
            require_checkpoint=False,
            expected_test_domains=domains,
            expected_test_per_domain=n_test,
        )
        summary = read_json(run_dir / "summary.json")
        raw_expected = {
            "model_id": model["model_id"],
            "model_tag": model["model_tag"],
            "seed": seed,
            "requested_model_revision": model["revision"],
            "resolved_model_revision": model["revision"],
        }
        drift = {
            key: (summary.get(key), value)
            for key, value in raw_expected.items()
            if summary.get(key) != value
        }
        if drift:
            raise ValueError(f"Raw summary identity drift in {run_dir}: {drift}")
        for target_domain in domains:
            metrics = summary["test_domains"][target_domain]
            rows.append(
                {
                    "model_id": model["model_id"],
                    "model_tag": model["model_tag"],
                    "source_domain": "shared",
                    "target_domain": target_domain,
                    "method": "raw",
                    "comparison": "shared untrained baseline",
                    "rank": "",
                    "trainable_parameters": 0,
                    **{
                        key: metrics.get(key)
                        for key in (
                            "n",
                            "n_correct",
                            "accuracy",
                            "n_parsed",
                            "n_unparsed",
                            "mae",
                        )
                    },
                }
            )
        inputs[f"raw_{model['model_tag']}_summary"] = run_dir / "summary.json"
        inputs[f"raw_{model['model_tag']}_predictions"] = run_dir / "predictions.csv"

    runs = expand_runs(protocol)
    for run in runs:
        run_dir = REPO_ROOT / run.output_dir
        if results_root != REPO_ROOT / "results/canonical_lora_v1":
            relative = Path(run.output_dir).relative_to("results/canonical_lora_v1")
            run_dir = results_root / relative
        if not (run_dir / "summary.json").is_file():
            missing.append(
                f"training:{run.model_tag}:{run.source_domain}:{run.method}"
            )
            continue
        validate_canonical_run(
            run_dir,
            expected_test_domains=domains,
            expected_test_per_domain=n_test,
            expected_validation=(run.source_domain, n_val),
        )
        summary = read_json(run_dir / "summary.json")
        require_identity(summary, run)
        if run.method == "output_head":
            comparison = "readout comparator; not parameter/compute matched"
            parameter_count = int(summary["head_parameters"])
        elif run.method in {"attention_r16", "mlp_r16"}:
            comparison = "same rank"
            parameter_count = int(summary["trainable_parameters"])
        elif run.method == "attention_parameter_matched":
            comparison = "closest trainable-parameter match to mlp_r16"
            parameter_count = int(summary["trainable_parameters"])
        else:
            comparison = "full decoder LoRA reference"
            parameter_count = int(summary["trainable_parameters"])
        if (
            run.expected_trainable_parameters is not None
            and parameter_count != run.expected_trainable_parameters
        ):
            raise ValueError(
                f"Trainable parameter drift in {run_dir}: {parameter_count} != "
                f"{run.expected_trainable_parameters}"
            )
        for target_domain in domains:
            metrics = summary["test_domains"][target_domain]
            rows.append(
                {
                    "model_id": run.model_id,
                    "model_tag": run.model_tag,
                    "source_domain": run.source_domain,
                    "target_domain": target_domain,
                    "method": run.method,
                    "comparison": comparison,
                    "rank": run.lora_rank if run.lora_rank is not None else "",
                    "trainable_parameters": parameter_count,
                    **{
                        key: metrics.get(key)
                        for key in (
                            "n",
                            "n_correct",
                            "accuracy",
                            "n_parsed",
                            "n_unparsed",
                            "mae",
                        )
                    },
                }
            )
        for event in read_jsonl(run_dir / "metrics.jsonl"):
            if event.get("event") != "train_step":
                continue
            loss_rows.append(
                {
                    "model_tag": run.model_tag,
                    "source_domain": run.source_domain,
                    "method": run.method,
                    "objective_group": (
                        "output_head_cross_entropy"
                        if run.method == "output_head"
                        else "lora_supervised_token_nll"
                    ),
                    "step": event["step"],
                    "epoch": event.get("epoch"),
                    "loss": event["loss"],
                    "learning_rate": event.get("learning_rate"),
                }
            )
        prefix = f"{run.model_tag}_{run.source_domain}_{run.method}"
        inputs[f"{prefix}_summary"] = run_dir / "summary.json"
        inputs[f"{prefix}_metrics"] = run_dir / "metrics.jsonl"
        inputs[f"{prefix}_predictions"] = run_dir / "predictions.csv"

    for run in (item for item in runs if item.method == "full_r16"):
        relative = (
            Path(run.model_tag)
            / run.source_domain
            / "full_r16_knockouts"
            / f"seed_{run.seed}"
        )
        run_dir = results_root / relative
        if not (run_dir / "summary.json").is_file():
            missing.append(f"knockout:{run.model_tag}:{run.source_domain}")
            continue
        validate_knockout_run(run_dir, expected_test_per_domain=n_test)
        summary = read_json(run_dir / "summary.json")
        expected = {
            "model_id": run.model_id,
            "model_tag": run.model_tag,
            "train_distractor_groups": int(run.source_domain[1:]),
            "seed": run.seed,
            "requested_model_revision": run.model_revision,
            "resolved_model_revision": run.model_revision,
        }
        drift = {
            key: (summary.get(key), value)
            for key, value in expected.items()
            if summary.get(key) != value
        }
        if drift:
            raise ValueError(f"Knockout summary identity drift in {run_dir}: {drift}")
        for cell in summary["results"]:
            knockout_rows.append(
                {
                    "model_id": run.model_id,
                    "model_tag": run.model_tag,
                    "source_domain": run.source_domain,
                    "target_domain": f"d{cell['test_distractor_groups']}",
                    "variant": cell["variant"],
                    "disabled_family": cell["disabled_family"],
                    "active_lora_module_count": cell["active_lora_module_count"],
                    **{
                        key: cell.get(key)
                        for key in (
                            "n",
                            "n_correct",
                            "accuracy",
                            "n_parsed",
                            "n_unparsed",
                            "mae",
                            "mean_signed_error",
                            "off_by_one_fraction",
                        )
                    },
                }
            )
        prefix = f"{run.model_tag}_{run.source_domain}_knockout"
        inputs[f"{prefix}_summary"] = run_dir / "summary.json"
        inputs[f"{prefix}_predictions"] = run_dir / "predictions.csv"

    if missing and not allow_incomplete:
        raise FileNotFoundError(
            "Canonical matrix is incomplete; missing "
            f"{len(missing)} cells: {missing[:10]}"
        )
    if not rows:
        raise FileNotFoundError("No validated canonical result artifacts were found")
    return rows, loss_rows, knockout_rows, inputs, missing


def panel_grid(
    model_tags: list[str],
    domains: list[str],
) -> tuple[Any, np.ndarray]:
    figure, axes = plt.subplots(
        len(domains),
        len(model_tags),
        figsize=(10.8, 9.2),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    figure.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.12, hspace=0.18)
    return figure, axes


def style_panel(axis, *, source_domain: str, model_tag: str, left: bool) -> None:
    axis.set_ylim(-0.03, 1.03)
    axis.set_xticks(range(3), ["d0", "d1", "d2"])
    axis.grid(axis="y", color="#dddddd", linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_title(
        f"{MODEL_SHORT.get(model_tag, model_tag)} | train {source_domain}",
        fontsize=10,
    )
    if left:
        axis.set_ylabel("Exact-match accuracy")
    axis.axvline(int(source_domain[1:]), color="#bbbbbb", linewidth=0.8, zorder=0)


def plot_accuracy(
    rows: list[dict[str, Any]],
    *,
    model_tags: list[str],
    domains: list[str],
    output_dir: Path,
) -> Path:
    figure, axes = panel_grid(model_tags, domains)
    for row_index, source in enumerate(domains):
        for column_index, model in enumerate(model_tags):
            axis = axes[row_index, column_index]
            style_panel(
                axis,
                source_domain=source,
                model_tag=model,
                left=column_index == 0,
            )
            for method in METHOD_ORDER:
                relevant = [
                    row
                    for row in rows
                    if row["model_tag"] == model
                    and row["method"] == method
                    and (
                        row["source_domain"] == source
                        or row["source_domain"] == "shared"
                    )
                ]
                if not relevant:
                    continue
                by_target = {row["target_domain"]: row for row in relevant}
                if set(by_target) != set(domains):
                    raise ValueError(
                        f"Incomplete plotted transfer row for {model}/{source}/{method}"
                    )
                axis.plot(
                    range(3),
                    [float(by_target[target]["accuracy"]) for target in domains],
                    color=METHOD_COLORS[method],
                    linestyle=METHOD_LINESTYLES[method],
                    marker=METHOD_MARKERS[method],
                    linewidth=1.7,
                    markersize=4.5,
                    label=METHOD_LABELS[method],
                )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.53, 0.965),
    )
    figure.supxlabel("Test domain (number of distractor groups)")
    figure.text(
        0.5,
        0.035,
        "Single optimization seed (42); lines are descriptive, with no run-variance intervals. "
        "Output head is a readout comparator, not parameter/compute matched.",
        ha="center",
        fontsize=8.5,
        color="#555555",
    )
    pdf = output_dir / "canonical_accuracy_transfer.pdf"
    figure.savefig(pdf)
    plt.close(figure)
    return pdf


def plot_knockouts(
    rows: list[dict[str, Any]],
    *,
    baseline_rows: list[dict[str, Any]],
    model_tags: list[str],
    domains: list[str],
    output_dir: Path,
) -> Path | None:
    if not rows:
        return None
    figure, axes = panel_grid(model_tags, domains)
    for row_index, source in enumerate(domains):
        for column_index, model in enumerate(model_tags):
            axis = axes[row_index, column_index]
            style_panel(
                axis,
                source_domain=source,
                model_tag=model,
                left=column_index == 0,
            )
            raw_relevant = [
                row
                for row in baseline_rows
                if row["model_tag"] == model and row["method"] == "raw"
            ]
            raw_by_target = {
                row["target_domain"]: row for row in raw_relevant
            }
            if set(raw_by_target) != set(domains):
                raise ValueError(f"Incomplete raw baseline row for {model}")
            axis.plot(
                range(3),
                [float(raw_by_target[target]["accuracy"]) for target in domains],
                color=METHOD_COLORS["raw"],
                marker=METHOD_MARKERS["raw"],
                linestyle=METHOD_LINESTYLES["raw"],
                linewidth=1.7,
                markersize=4.5,
                label="Raw pretrained",
            )
            for variant in KNOCKOUT_ORDER:
                relevant = [
                    row
                    for row in rows
                    if row["model_tag"] == model
                    and row["source_domain"] == source
                    and row["variant"] == variant
                ]
                if not relevant:
                    continue
                by_target = {row["target_domain"]: row for row in relevant}
                if set(by_target) != set(domains):
                    raise ValueError(
                        f"Incomplete knockout row for {model}/{source}/{variant}"
                    )
                axis.plot(
                    range(3),
                    [float(by_target[target]["accuracy"]) for target in domains],
                    color=KNOCKOUT_COLORS[variant],
                    marker=KNOCKOUT_MARKERS[variant],
                    linestyle="-" if variant == "full_lora_reproduced" else ":",
                    linewidth=1.8,
                    markersize=5,
                    label=KNOCKOUT_LABELS[variant],
                )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.53, 0.965),
    )
    figure.supxlabel("Test domain (number of distractor groups)")
    figure.text(
        0.5,
        0.035,
        "Raw pretrained is shared across source rows. Residual knockouts are applied to "
        "the selected full-LoRA checkpoint, with no retraining. Single optimization seed (42).",
        ha="center",
        fontsize=8.5,
        color="#555555",
    )
    pdf = output_dir / "canonical_full_lora_knockouts.pdf"
    figure.savefig(pdf)
    plt.close(figure)
    return pdf


def plot_losses(
    rows: list[dict[str, Any]],
    *,
    model_tags: list[str],
    domains: list[str],
    methods: tuple[str, ...],
    filename: str,
    title: str,
    output_dir: Path,
) -> Path | None:
    relevant_rows = [row for row in rows if row["method"] in methods]
    if not relevant_rows:
        return None
    figure, axes = plt.subplots(
        len(domains),
        len(model_tags),
        figsize=(10.8, 8.6),
        sharey=True,
        squeeze=False,
    )
    plotted_loss_maxima: list[float] = []
    for row_index, source in enumerate(domains):
        for column_index, model in enumerate(model_tags):
            axis = axes[row_index, column_index]
            for method in methods:
                points = sorted(
                    (
                        row
                        for row in relevant_rows
                        if row["model_tag"] == model
                        and row["source_domain"] == source
                        and row["method"] == method
                    ),
                    key=lambda row: int(row["step"]),
                )
                if not points:
                    continue
                x = np.asarray([int(point["step"]) for point in points])
                y = np.asarray([float(point["loss"]) for point in points])
                window = min(25, len(y))
                if window > 1:
                    kernel = np.ones(window) / window
                    plotted_y = np.convolve(y, kernel, mode="valid")
                    plotted_x = x[window - 1 :]
                else:
                    plotted_x, plotted_y = x, y
                finite_y = plotted_y[np.isfinite(plotted_y)]
                if finite_y.size:
                    plotted_loss_maxima.append(float(finite_y.max()))
                axis.plot(
                    plotted_x,
                    plotted_y,
                    color=METHOD_COLORS[method],
                    linestyle=METHOD_LINESTYLES[method],
                    linewidth=1.4,
                    label=METHOD_LABELS[method],
                )
            axis.set_title(
                f"{MODEL_SHORT.get(model, model)} | train {source}",
                fontsize=10,
            )
            axis.grid(axis="y", color="#e2e2e2", linewidth=0.7)
            axis.spines[["top", "right"]].set_visible(False)
            if column_index == 0:
                axis.set_ylabel("Training loss")
            if row_index == len(domains) - 1:
                axis.set_xlabel("Optimizer step")
    if not plotted_loss_maxima:
        raise ValueError(f"No finite loss values were available for {title}")
    shared_upper = max(plotted_loss_maxima) * 1.05
    if shared_upper <= 0.0:
        shared_upper = 1.0
    for axis in axes.flat:
        axis.set_ylim(0.0, shared_upper)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        ncol=max(1, min(4, len(methods))),
        frameon=False,
        bbox_to_anchor=(0.53, 0.98),
    )
    figure.suptitle(title, y=1.02, fontsize=12)
    figure.text(
        0.5,
        0.015,
        "25-step trailing-window display (or all available points); raw per-step values are in "
        "canonical_optimizer_loss.csv. All panels share a zero-based y-axis; curves are "
        "descriptive for seed 42.",
        ha="center",
        fontsize=8.5,
        color="#555555",
    )
    figure.tight_layout(rect=(0.03, 0.04, 0.99, 0.92))
    pdf = output_dir / f"{filename}.pdf"
    figure.savefig(pdf)
    plt.close(figure)
    return pdf


def build(args: argparse.Namespace) -> None:
    protocol_path = Path(args.protocol).resolve()
    protocol = load_protocol(protocol_path)
    validate_protocol(protocol, REPO_ROOT)
    results_root = Path(args.results_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows, loss_rows, knockout_rows, inputs, missing = collect_artifacts(
        protocol,
        results_root=results_root,
        allow_incomplete=args.allow_incomplete,
    )
    result_fields = [
        "model_id",
        "model_tag",
        "source_domain",
        "target_domain",
        "method",
        "comparison",
        "rank",
        "trainable_parameters",
        "n",
        "n_correct",
        "accuracy",
        "n_parsed",
        "n_unparsed",
        "mae",
    ]
    loss_fields = [
        "model_tag",
        "source_domain",
        "method",
        "objective_group",
        "step",
        "epoch",
        "loss",
        "learning_rate",
    ]
    knockout_fields = [
        "model_id",
        "model_tag",
        "source_domain",
        "target_domain",
        "variant",
        "disabled_family",
        "active_lora_module_count",
        "n",
        "n_correct",
        "accuracy",
        "n_parsed",
        "n_unparsed",
        "mae",
        "mean_signed_error",
        "off_by_one_fraction",
    ]
    result_csv = output_dir / "canonical_results.csv"
    loss_csv = output_dir / "canonical_optimizer_loss.csv"
    knockout_csv = output_dir / "canonical_knockouts.csv"
    write_csv(result_csv, rows, result_fields)
    write_csv(loss_csv, loss_rows, loss_fields)
    write_csv(knockout_csv, knockout_rows, knockout_fields)

    model_tags = [model["model_tag"] for model in protocol["models"]]
    domains = [domain["name"] for domain in protocol["domains"]]
    outputs: dict[str, Path] = {
        "canonical_results": result_csv,
        "optimizer_loss": loss_csv,
        "knockout_results": knockout_csv,
    }
    for key, path in (
        (
            "accuracy",
            plot_accuracy(
                rows,
                model_tags=model_tags,
                domains=domains,
                output_dir=output_dir,
            ),
        ),
        (
            "knockouts",
            plot_knockouts(
                knockout_rows,
                baseline_rows=rows,
                model_tags=model_tags,
                domains=domains,
                output_dir=output_dir,
            ),
        ),
        (
            "lora_loss",
            plot_losses(
                loss_rows,
                model_tags=model_tags,
                domains=domains,
                methods=(
                    "full_r16",
                    "attention_r16",
                    "mlp_r16",
                    "attention_parameter_matched",
                ),
                filename="canonical_lora_optimizer_loss",
                title="LoRA supervised-token loss",
                output_dir=output_dir,
            ),
        ),
        (
            "output_head_loss",
            plot_losses(
                loss_rows,
                model_tags=model_tags,
                domains=domains,
                methods=("output_head",),
                filename="canonical_output_head_optimizer_loss",
                title="Output-head readout cross-entropy",
                output_dir=output_dir,
            ),
        ),
    ):
        if path is not None:
            outputs[f"{key}_pdf"] = path

    inputs = {"protocol": protocol_path, **inputs}
    write_manifest(
        output_dir / "manifest.json",
        args=args,
        repo_root=REPO_ROOT,
        inputs=inputs,
        outputs=outputs,
        notes=(
            "Artifact-only canonical comparison. No probes, model evaluation, "
            "prediction recomputation, or cross-seed uncertainty."
        ),
        extra={
            "schema_version": "canonical-lora-analysis-v1",
            "missing_cells": missing,
            "complete": not missing,
            "single_training_seed": True,
        },
    )
    print(
        f"Wrote {len(rows)} performance rows, {len(loss_rows)} optimizer events, "
        f"and {len(knockout_rows)} knockout rows to {output_dir}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", default=str(DEFAULT_PROTOCOL))
    parser.add_argument(
        "--results_root",
        default=str(REPO_ROOT / "results/canonical_lora_v1"),
    )
    parser.add_argument(
        "--output_dir",
        default=str(REPO_ROOT / "results/canonical_lora_v1/analysis"),
    )
    parser.add_argument("--allow_incomplete", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    build(parse_args())
