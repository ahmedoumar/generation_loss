#!/usr/bin/env python3
"""Generate provenance-bound, publication figures for canonical LoRA results.

The figures are claim-centered views of immutable canonical-v1 and locked
post-hoc extension artifacts. The script emits vector PDFs for the manuscript,
PNG previews for visual audit, and a SHA-256 manifest. It performs no model
evaluation and no new statistical analysis.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS = ("Qwen3-VL-2B-Instruct", "Qwen3-VL-8B-Instruct")
MODEL_SHORT = {
    "Qwen3-VL-2B-Instruct": "2B",
    "Qwen3-VL-8B-Instruct": "8B",
}
DOMAINS = ("d0", "d1", "d2")
SCHEDULES = (
    "d2_only",
    "balanced_mixed",
    "curriculum_easy_to_hard",
    "curriculum_hard_to_easy",
)
SCHEDULE_LABELS = {
    "d2_only": r"$d_2$ only",
    "balanced_mixed": "Balanced mix",
    "curriculum_easy_to_hard": r"Easy $\rightarrow$ hard",
    "curriculum_hard_to_easy": r"Hard $\rightarrow$ easy",
}
FAMILIES = ("attention", "mlp")
BLOCKS = ("early", "middle", "late")
BLUE = "#0072B2"
ORANGE = "#D55E00"
PURPLE = "#7B3294"
GRAY = "#5B5B5B"
LIGHT_GRID = "#D9D9D9"
PDF_METADATA = {
    "Creator": "generation_loss canonical LoRA paper figure generator",
    "Producer": "Matplotlib",
    "CreationDate": None,
    "ModDate": None,
}
PNG_METADATA = {
    "Software": "generation_loss canonical LoRA paper figure generator"
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.8,
            "lines.markersize": 5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No rows in {path}")
    return rows


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def as_bool(value: str) -> bool:
    return value.strip().lower() in {"true", "1", "yes"}


def require_exact_keys(observed: Iterable[Any], expected: Iterable[Any], label: str) -> None:
    observed_set = set(observed)
    expected_set = set(expected)
    if observed_set != expected_set:
        raise ValueError(
            f"{label} keys differ: missing={sorted(expected_set - observed_set)}, "
            f"extra={sorted(observed_set - expected_set)}"
        )


def panel_label(index: int) -> str:
    return f"({chr(ord('a') + index)})"


def add_heatmap_annotations(
    axis: plt.Axes,
    matrix: np.ndarray,
    labels: list[list[str]],
    *,
    significance: np.ndarray | None = None,
    diagonal: bool = False,
    white_threshold: float | None = None,
) -> None:
    rows, columns = matrix.shape
    for row in range(rows):
        for column in range(columns):
            value = float(matrix[row, column])
            color = (
                "white"
                if white_threshold is not None and abs(value) >= white_threshold
                else "#111111"
            )
            is_significant = bool(
                significance is not None and significance[row, column]
            )
            axis.text(
                column,
                row,
                labels[row][column],
                ha="center",
                va="center",
                fontsize=8.3,
                color=color,
                fontweight="bold" if is_significant else "normal",
            )
            if is_significant:
                axis.add_patch(
                    Rectangle(
                        (column - 0.48, row - 0.48),
                        0.96,
                        0.96,
                        fill=False,
                        edgecolor="#111111",
                        linewidth=2.0,
                    )
                )
            if diagonal and row == column:
                axis.add_patch(
                    Rectangle(
                        (column - 0.46, row - 0.46),
                        0.92,
                        0.92,
                        fill=False,
                        edgecolor="#111111",
                        linewidth=1.2,
                        linestyle="--",
                    )
                )


def save_figure(
    figure: plt.Figure,
    stem: str,
    paper_dir: Path,
    preview_dir: Path,
) -> tuple[Path, Path]:
    paper_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)
    pdf = paper_dir / f"{stem}.pdf"
    png = preview_dir / f"{stem}.png"
    figure.savefig(
        pdf,
        bbox_inches="tight",
        pad_inches=0.04,
        metadata=PDF_METADATA,
    )
    figure.savefig(
        png,
        dpi=220,
        bbox_inches="tight",
        pad_inches=0.04,
        metadata=PNG_METADATA,
    )
    plt.close(figure)
    if pdf.read_bytes()[:5] != b"%PDF-" or pdf.stat().st_size < 1_000:
        raise ValueError(f"Invalid PDF output: {pdf}")
    if png.read_bytes()[:8] != b"\x89PNG\r\n\x1a\n" or png.stat().st_size < 1_000:
        raise ValueError(f"Invalid PNG output: {png}")
    return pdf, png


def plot_canonical_transfer(
    canonical_rows: list[dict[str, str]],
    paper_dir: Path,
    preview_dir: Path,
) -> tuple[Path, Path]:
    raw = {
        (row["model_tag"], row["target_domain"]): float(row["accuracy"])
        for row in canonical_rows
        if row["method"] == "raw"
    }
    full = {
        (row["model_tag"], row["source_domain"], row["target_domain"]): float(
            row["accuracy"]
        )
        for row in canonical_rows
        if row["method"] == "full_r16"
    }
    require_exact_keys(
        raw,
        ((model, target) for model in MODELS for target in DOMAINS),
        "raw",
    )
    require_exact_keys(
        full,
        (
            (model, source, target)
            for model in MODELS
            for source in DOMAINS
            for target in DOMAINS
        ),
        "full",
    )

    figure, axes = plt.subplots(
        1, 2, figsize=(9.0, 3.7), constrained_layout=True
    )
    norm = TwoSlopeNorm(vmin=-65, vcenter=0, vmax=65)
    image = None
    for index, (axis, model) in enumerate(zip(axes, MODELS)):
        accuracy = np.asarray(
            [
                [100 * full[(model, source, target)] for target in DOMAINS]
                for source in DOMAINS
            ]
        )
        delta = np.asarray(
            [
                [
                    100
                    * (
                        full[(model, source, target)]
                        - raw[(model, target)]
                    )
                    for target in DOMAINS
                ]
                for source in DOMAINS
            ]
        )
        image = axis.imshow(delta, cmap="RdBu", norm=norm, aspect="equal")
        labels = [
            [
                f"{accuracy[row, column]:.1f}%\n({delta[row, column]:+.1f} pp)"
                for column in range(3)
            ]
            for row in range(3)
        ]
        add_heatmap_annotations(
            axis,
            delta,
            labels,
            diagonal=True,
            white_threshold=43,
        )
        axis.set_xticks(range(3), [rf"$d_{i}$" for i in range(3)])
        axis.set_yticks(range(3), [rf"$d_{i}$" for i in range(3)])
        axis.set_xlabel("Test domain")
        if index == 0:
            axis.set_ylabel("Training source")
        axis.set_title(f"{panel_label(index)} Qwen3-VL-{MODEL_SHORT[model]}")
    assert image is not None
    colorbar = figure.colorbar(image, ax=axes, shrink=0.88, pad=0.03)
    colorbar.set_label("Full LoRA minus raw accuracy (pp)")
    figure.text(
        0.5,
        -0.01,
        "Cell text: Full-LoRA accuracy; parentheses: change from the target-specific raw baseline. "
        "Dashed boxes mark in-domain cells.",
        ha="center",
        fontsize=8,
        color=GRAY,
    )
    return save_figure(
        figure, "canonical_full_lora_transfer", paper_dir, preview_dir
    )


def plot_component_contrasts(
    rows: list[dict[str, str]],
    paper_dir: Path,
    preview_dir: Path,
) -> tuple[Path, Path]:
    contrasts = (
        "attention_r16_minus_mlp_r16",
        "attention_parameter_matched_minus_mlp_r16",
    )
    contrast_labels = {
        contrasts[0]: "Att-r16 minus MLP-r16",
        contrasts[1]: "PM-Att minus MLP-r16",
    }
    keyed = {
        (
            row["model_tag"],
            row["contrast"],
            row["source_domain"],
            row["target_domain"],
        ): row
        for row in rows
    }
    require_exact_keys(
        keyed,
        (
            (model, contrast, source, target)
            for model in MODELS
            for contrast in contrasts
            for source in DOMAINS
            for target in DOMAINS
        ),
        "component contrasts",
    )

    figure, axes = plt.subplots(
        2, 2, figsize=(8.6, 7.0), constrained_layout=True
    )
    norm = TwoSlopeNorm(vmin=-24, vcenter=0, vmax=24)
    image = None
    index = 0
    for model_index, model in enumerate(MODELS):
        for contrast_index, contrast in enumerate(contrasts):
            axis = axes[model_index, contrast_index]
            matrix = np.asarray(
                [
                    [
                        float(
                            keyed[(model, contrast, source, target)][
                                "delta_accuracy_pp"
                            ]
                        )
                        for target in DOMAINS
                    ]
                    for source in DOMAINS
                ]
            )
            significant = np.asarray(
                [
                    [
                        as_bool(
                            keyed[(model, contrast, source, target)][
                                "reject_holm_0_05"
                            ]
                        )
                        for target in DOMAINS
                    ]
                    for source in DOMAINS
                ],
                dtype=bool,
            )
            image = axis.imshow(
                matrix, cmap="RdBu", norm=norm, aspect="equal"
            )
            text = [
                [f"{matrix[row, column]:+.1f}" for column in range(3)]
                for row in range(3)
            ]
            add_heatmap_annotations(
                axis,
                matrix,
                text,
                significance=significant,
                white_threshold=17,
            )
            axis.set_xticks(range(3), [rf"$d_{i}$" for i in range(3)])
            axis.set_yticks(range(3), [rf"$d_{i}$" for i in range(3)])
            if model_index == 1:
                axis.set_xlabel("Test domain")
            if contrast_index == 0:
                axis.set_ylabel("Training source")
            axis.set_title(
                f"{panel_label(index)} {MODEL_SHORT[model]} | "
                f"{contrast_labels[contrast]}"
            )
            index += 1
    assert image is not None
    colorbar = figure.colorbar(image, ax=axes, shrink=0.82, pad=0.03)
    colorbar.set_label("Attention comparator minus MLP accuracy (pp)")
    figure.text(
        0.5,
        -0.005,
        "Black outline: two-sided exact McNemar contrast survives Holm correction over all 36 comparisons.",
        ha="center",
        fontsize=8,
        color=GRAY,
    )
    return save_figure(
        figure, "extension_component_contrasts", paper_dir, preview_dir
    )


def prediction_rows(path: Path, target: str) -> dict[str, dict[str, str]]:
    rows = [
        row
        for row in read_csv(path)
        if row["domain"] == target and row["split"] == "test"
    ]
    if len(rows) != 360:
        raise ValueError(
            f"{path}: expected 360 {target} test rows, got {len(rows)}"
        )
    keyed = {row["id"]: row for row in rows}
    if len(keyed) != len(rows):
        raise ValueError(f"{path}: duplicate prediction IDs")
    for sample_id, row in keyed.items():
        if not row["predicted_answer"].strip():
            raise ValueError(f"{path}: missing parsed prediction for {sample_id}")
    return keyed


def grouped_error_curve(
    predictions: dict[str, dict[str, str]],
    metadata: dict[str, dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    groups: dict[int, list[float]] = defaultdict(list)
    if set(predictions) - set(metadata):
        raise ValueError("Predictions contain IDs missing from metadata")
    for sample_id, row in predictions.items():
        meta = metadata[sample_id]
        distractors = int(meta["distractor_count"])
        error = float(row["predicted_answer"]) - float(row["true_answer"])
        groups[distractors].append(error)
    x = np.asarray(sorted(groups), dtype=float)
    mean = np.asarray(
        [np.mean(groups[int(value)]) for value in x], dtype=float
    )
    sem = np.asarray(
        [
            (
                np.std(groups[int(value)], ddof=1)
                / math.sqrt(len(groups[int(value)]))
                if len(groups[int(value)]) > 1
                else 0.0
            )
            for value in x
        ],
        dtype=float,
    )
    return x, mean, sem


def plot_d0_error_signature(
    canonical_root: Path,
    protocol: dict[str, Any],
    diagnostics: list[dict[str, str]],
    paper_dir: Path,
    preview_dir: Path,
) -> tuple[tuple[Path, Path], list[Path]]:
    domain_specs = {row["name"]: row for row in protocol["domains"]}
    metadata_paths = {
        target: REPO_ROOT
        / domain_specs[target]["data_dir"]
        / "metadata.jsonl"
        for target in ("d1", "d2")
    }
    metadata = {
        target: {row["id"]: row for row in read_jsonl(path)}
        for target, path in metadata_paths.items()
    }
    diagnostic = {
        (row["model_tag"], row["target_domain"], row["method"]): row
        for row in diagnostics
    }
    curves: dict[
        tuple[str, str, str], tuple[np.ndarray, np.ndarray, np.ndarray]
    ] = {}
    input_paths: list[Path] = list(metadata_paths.values())
    for model in MODELS:
        paths = {
            "raw": canonical_root
            / model
            / "raw"
            / "seed_42"
            / "predictions.csv",
            "full_r16": canonical_root
            / model
            / "d0"
            / "full_r16"
            / "seed_42"
            / "predictions.csv",
        }
        input_paths.extend(paths.values())
        for target in ("d1", "d2"):
            for method, path in paths.items():
                predictions = prediction_rows(path, target)
                curves[(model, target, method)] = grouped_error_curve(
                    predictions, metadata[target]
                )

    figure, axes = plt.subplots(
        2,
        2,
        figsize=(9.2, 6.4),
        sharey=True,
        constrained_layout=True,
    )
    all_means = np.concatenate([value[1] for value in curves.values()])
    lower = math.floor(float(np.min(all_means)) - 1)
    upper = math.ceil(float(np.max(all_means)) + 1)
    panel = 0
    for model_index, model in enumerate(MODELS):
        for target_index, target in enumerate(("d1", "d2")):
            axis = axes[model_index, target_index]
            for method, color, linestyle, label in (
                ("raw", GRAY, "--", "Raw pretrained"),
                ("full_r16", PURPLE, "-", r"$d_0$-trained Full LoRA"),
            ):
                x, mean, sem = curves[(model, target, method)]
                axis.plot(
                    x,
                    mean,
                    color=color,
                    linestyle=linestyle,
                    marker="o",
                    markersize=3.3,
                    label=label,
                )
                axis.fill_between(
                    x,
                    mean - 1.96 * sem,
                    mean + 1.96 * sem,
                    color=color,
                    alpha=0.10,
                    linewidth=0,
                )
            axis.axhline(0, color="#222222", linewidth=0.8)
            axis.grid(axis="y", color=LIGHT_GRID, linewidth=0.7)
            axis.set_ylim(lower, upper)
            axis.set_title(
                f"{panel_label(panel)} {MODEL_SHORT[model]} | "
                f"test $d_{target[-1]}$"
            )
            panel += 1
            if model_index == 1:
                axis.set_xlabel("Number of distractor objects")
            if target_index == 0:
                axis.set_ylabel("Prediction minus target")
            row = diagnostic[(model, target, "full_r16")]
            axis.text(
                0.03,
                0.95,
                "Full LoRA: "
                f"over={100 * float(row['overcount_fraction']):.1f}%, "
                f"$r$={float(row['signed_error_distractor_correlation']):.2f}, "
                f"$\\beta_{{D\\mid y}}$="
                f"{float(row['partial_signed_error_slope_per_distractor_adjusting_target']):.2f}",
                transform=axis.transAxes,
                ha="left",
                va="top",
                fontsize=7.7,
                color="#222222",
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.78,
                    "pad": 1.5,
                },
            )
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        legend_labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 1.035),
    )
    figure.text(
        0.5,
        -0.01,
        "Points are means at each distractor count; bands are 1.96 descriptive standard errors. "
        r"$\beta_{D\mid y}$ adjusts linearly for target count and is not a causal coefficient.",
        ha="center",
        fontsize=8,
        color=GRAY,
    )
    return (
        save_figure(
            figure, "extension_d0_error_signature", paper_dir, preview_dir
        ),
        input_paths,
    )


def plot_schedule_transfer(
    rows: list[dict[str, str]],
    paper_dir: Path,
    preview_dir: Path,
) -> tuple[Path, Path]:
    keyed = {
        (row["model_tag"], row["schedule"], row["target_domain"]): row
        for row in rows
    }
    require_exact_keys(
        keyed,
        (
            (model, schedule, target)
            for model in MODELS
            for schedule in SCHEDULES
            for target in DOMAINS
        ),
        "schedule summary",
    )
    figure, axes = plt.subplots(
        1, 2, figsize=(9.4, 4.4), constrained_layout=True
    )
    norm = Normalize(vmin=20, vmax=100)
    image = None
    for index, (axis, model) in enumerate(zip(axes, MODELS)):
        target_values = np.asarray(
            [
                [
                    100
                    * float(keyed[(model, schedule, target)]["accuracy"])
                    for target in DOMAINS
                ]
                for schedule in SCHEDULES
            ]
        )
        means = np.mean(target_values, axis=1, keepdims=True)
        matrix = np.concatenate([target_values, means], axis=1)
        image = axis.imshow(
            matrix, cmap="YlGnBu", norm=norm, aspect="auto"
        )
        column_best = np.argmax(matrix, axis=0)
        for row_index in range(4):
            for column in range(4):
                value = matrix[row_index, column]
                axis.text(
                    column,
                    row_index,
                    f"{value:.1f}",
                    ha="center",
                    va="center",
                    fontsize=8.4,
                    color="white" if value >= 63 else "#111111",
                    fontweight=(
                        "bold"
                        if row_index == column_best[column]
                        else "normal"
                    ),
                )
        checkpoints = [
            int(keyed[(model, schedule, "d0")]["selected_checkpoint"])
            for schedule in SCHEDULES
        ]
        axis.set_yticks(
            range(4),
            [
                f"{SCHEDULE_LABELS[schedule]}  [CP{checkpoint}]"
                for schedule, checkpoint in zip(SCHEDULES, checkpoints)
            ],
        )
        axis.set_xticks(
            range(4),
            [r"$d_0$", r"$d_1$", r"$d_2$", "Mean"],
        )
        axis.axvline(2.5, color="white", linewidth=2.2)
        axis.set_xlabel("Test domain")
        if index == 0:
            axis.set_ylabel("Training schedule")
        axis.set_title(f"{panel_label(index)} Qwen3-VL-{MODEL_SHORT[model]}")
    assert image is not None
    colorbar = figure.colorbar(image, ax=axes, shrink=0.86, pad=0.03)
    colorbar.set_label("Generated-answer accuracy (%)")
    figure.text(
        0.5,
        -0.01,
        "Bold: column maximum. CP: checkpoint selected by $d_2$ validation accuracy. "
        "Means are descriptive; all optimization arms use one nominal seed.",
        ha="center",
        fontsize=8,
        color=GRAY,
    )
    return save_figure(
        figure, "extension_schedule_transfer", paper_dir, preview_dir
    )


def plot_family_dose(
    rows: list[dict[str, str]],
    paper_dir: Path,
    preview_dir: Path,
) -> tuple[Path, Path]:
    keyed = {
        (
            row["model_tag"],
            row["target_domain"],
            row["family"],
            float(row["relative_scale"]),
        ): float(row["accuracy"])
        for row in rows
    }
    scales = (0.0, 0.25, 0.5, 0.75, 1.0)
    require_exact_keys(
        keyed,
        (
            (model, target, family, scale)
            for model in MODELS
            for target in DOMAINS
            for family in FAMILIES
            for scale in scales
        ),
        "dose summary",
    )
    figure, axes = plt.subplots(
        2,
        3,
        figsize=(9.7, 6.0),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    panel = 0
    for model_index, model in enumerate(MODELS):
        for target_index, target in enumerate(DOMAINS):
            axis = axes[model_index, target_index]
            for family, color, marker, label in (
                ("attention", BLUE, "o", "Attention"),
                ("mlp", ORANGE, "s", "MLP"),
            ):
                accuracy = [
                    100 * keyed[(model, target, family, scale)]
                    for scale in scales
                ]
                axis.plot(
                    scales,
                    accuracy,
                    color=color,
                    marker=marker,
                    label=label,
                )
            axis.grid(axis="y", color=LIGHT_GRID, linewidth=0.7)
            axis.set_ylim(30, 90)
            axis.set_xticks(scales)
            axis.set_title(
                f"{panel_label(panel)} {MODEL_SHORT[model]} | "
                f"test $d_{target[-1]}$"
            )
            panel += 1
            if model_index == 1:
                axis.set_xlabel("Relative family scale")
            if target_index == 0:
                axis.set_ylabel("Accuracy (%)")
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        legend_labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 1.035),
    )
    figure.text(
        0.5,
        -0.01,
        "The other LoRA family remains at scale 1. Curves are descriptive interventions "
        "on one selected $d_2$-trained checkpoint per model; no run-variance intervals are implied.",
        ha="center",
        fontsize=8,
        color=GRAY,
    )
    return save_figure(
        figure, "extension_family_dose_response", paper_dir, preview_dir
    )


def plot_layer_blocks(
    rows: list[dict[str, str]],
    paper_dir: Path,
    preview_dir: Path,
) -> tuple[Path, Path]:
    kinds = ("block_knockout", "block_restore")
    keyed = {
        (
            row["model_tag"],
            row["kind"],
            row["family"],
            row["block"],
            row["target_domain"],
        ): row
        for row in rows
    }
    require_exact_keys(
        keyed,
        (
            (model, kind, family, block, target)
            for model in MODELS
            for kind in kinds
            for family in FAMILIES
            for block in BLOCKS
            for target in DOMAINS
        ),
        "layer-block contrasts",
    )
    figure, axes = plt.subplots(
        2, 2, figsize=(8.7, 7.4), constrained_layout=True
    )
    norm = TwoSlopeNorm(vmin=-32, vcenter=0, vmax=32)
    image = None
    row_labels = [
        f"{'Attention' if family == 'attention' else 'MLP'} {block}"
        for family in FAMILIES
        for block in BLOCKS
    ]
    panel = 0
    for model_index, model in enumerate(MODELS):
        for kind_index, kind in enumerate(kinds):
            axis = axes[model_index, kind_index]
            matrix = np.asarray(
                [
                    [
                        float(
                            keyed[(model, kind, family, block, target)][
                                "delta_accuracy_pp"
                            ]
                        )
                        for target in DOMAINS
                    ]
                    for family in FAMILIES
                    for block in BLOCKS
                ]
            )
            significant = np.asarray(
                [
                    [
                        as_bool(
                            keyed[(model, kind, family, block, target)][
                                "reject_holm_0_05"
                            ]
                        )
                        for target in DOMAINS
                    ]
                    for family in FAMILIES
                    for block in BLOCKS
                ],
                dtype=bool,
            )
            image = axis.imshow(
                matrix, cmap="RdBu", norm=norm, aspect="auto"
            )
            text = [
                [f"{matrix[row, column]:+.1f}" for column in range(3)]
                for row in range(6)
            ]
            add_heatmap_annotations(
                axis,
                matrix,
                text,
                significance=significant,
                white_threshold=21,
            )
            axis.axhline(2.5, color="#222222", linewidth=1.0)
            axis.set_xticks(range(3), [rf"$d_{i}$" for i in range(3)])
            axis.set_yticks(range(6), row_labels)
            if model_index == 1:
                axis.set_xlabel("Test domain")
            if kind_index == 0:
                axis.set_ylabel("Intervened family and decoder third")
            baseline = (
                "knockout minus intact"
                if kind == "block_knockout"
                else "restoration minus family-off"
            )
            axis.set_title(
                f"{panel_label(panel)} {MODEL_SHORT[model]} | {baseline}"
            )
            panel += 1
    assert image is not None
    colorbar = figure.colorbar(image, ax=axes, shrink=0.84, pad=0.03)
    colorbar.set_label("Accuracy change (pp)")
    figure.text(
        0.5,
        -0.005,
        "Black outline: paired exact McNemar contrast survives Holm correction over all 72 block tests. "
        "Restoration is conditional on the other family remaining intact.",
        ha="center",
        fontsize=8,
        color=GRAY,
    )
    return save_figure(
        figure, "extension_layer_block_interventions", paper_dir, preview_dir
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--canonical_root",
        default="results/canonical_lora_v1",
    )
    parser.add_argument(
        "--extension_analysis",
        default="results/canonical_lora_extension_v1/analysis",
    )
    parser.add_argument(
        "--protocol",
        default="configs/finetuning/canonical_lora_extension_v1.json",
    )
    parser.add_argument(
        "--paper_dir",
        default="paper/figures/canonical_lora",
    )
    parser.add_argument(
        "--preview_dir",
        default=(
            "results/canonical_lora_extension_v1/analysis/"
            "paper_figure_previews"
        ),
    )
    args = parser.parse_args()

    configure_style()
    canonical_root = (REPO_ROOT / args.canonical_root).resolve()
    extension = (REPO_ROOT / args.extension_analysis).resolve()
    protocol_path = (REPO_ROOT / args.protocol).resolve()
    paper_dir = (REPO_ROOT / args.paper_dir).resolve()
    preview_dir = (REPO_ROOT / args.preview_dir).resolve()
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))

    core_inputs = {
        "canonical_results": canonical_root
        / "analysis"
        / "canonical_results.csv",
        "component_contrasts": extension / "component_contrasts.csv",
        "d0_diagnostics": extension / "d0_transfer_diagnostics.csv",
        "schedule_summary": extension / "schedule_summary.csv",
        "dose_summary": extension / "intervention_dose_summary.csv",
        "block_contrasts": extension / "intervention_block_contrasts.csv",
        "extension_protocol": protocol_path,
        "producer": Path(__file__).resolve(),
    }
    canonical_rows = read_csv(core_inputs["canonical_results"])
    component_rows = read_csv(core_inputs["component_contrasts"])
    diagnostic_rows = read_csv(core_inputs["d0_diagnostics"])
    schedule_rows = read_csv(core_inputs["schedule_summary"])
    dose_rows = read_csv(core_inputs["dose_summary"])
    block_rows = read_csv(core_inputs["block_contrasts"])

    outputs: list[Path] = []
    outputs.extend(
        plot_canonical_transfer(canonical_rows, paper_dir, preview_dir)
    )
    outputs.extend(
        plot_component_contrasts(component_rows, paper_dir, preview_dir)
    )
    d0_outputs, d0_inputs = plot_d0_error_signature(
        canonical_root,
        protocol,
        diagnostic_rows,
        paper_dir,
        preview_dir,
    )
    outputs.extend(d0_outputs)
    outputs.extend(
        plot_schedule_transfer(schedule_rows, paper_dir, preview_dir)
    )
    outputs.extend(
        plot_family_dose(dose_rows, paper_dir, preview_dir)
    )
    outputs.extend(
        plot_layer_blocks(block_rows, paper_dir, preview_dir)
    )

    inputs = list(core_inputs.values()) + d0_inputs
    unique_inputs = sorted(set(path.resolve() for path in inputs))
    expected_pdfs = {
        "canonical_full_lora_transfer.pdf",
        "extension_component_contrasts.pdf",
        "extension_d0_error_signature.pdf",
        "extension_schedule_transfer.pdf",
        "extension_family_dose_response.pdf",
        "extension_layer_block_interventions.pdf",
    }
    actual_pdfs = {path.name for path in paper_dir.glob("*.pdf")}
    if actual_pdfs != expected_pdfs:
        raise ValueError(
            f"Paper figure namespace mismatch: expected={sorted(expected_pdfs)}, "
            f"actual={sorted(actual_pdfs)}"
        )
    manifest = {
        "schema_version": "canonical-lora-paper-figures-v1",
        "status": (
            "generated_from_hash_bound_canonical_and_locked_extension_artifacts"
        ),
        "canonical_scope": ["canonical_full_lora_transfer.pdf"],
        "post_hoc_exploratory_scope": sorted(
            expected_pdfs - {"canonical_full_lora_transfer.pdf"}
        ),
        "single_optimization_seed": True,
        "inference_guardrails": {
            "component": (
                "Black outlines show Holm-adjusted paired exact McNemar "
                "p < .05 over 36 contrasts."
            ),
            "d0_error": (
                "Binned traces and coefficients are descriptive; "
                "the adjusted slope is not causal."
            ),
            "schedule": (
                "Means are descriptive; paired tests are conditional on "
                "selected single-seed checkpoints."
            ),
            "dose": (
                "Intermediate family scales are descriptive post-hoc interventions."
            ),
            "layer": (
                "Black outlines show Holm-adjusted paired exact McNemar "
                "p < .05 over 72 contrasts; restoration is conditional."
            ),
        },
        "inputs": {
            str(path.relative_to(REPO_ROOT)): sha256_file(path)
            for path in unique_inputs
        },
        "outputs": {
            str(path.relative_to(REPO_ROOT)): sha256_file(path)
            for path in sorted(outputs)
        },
    }
    manifest_path = extension / "paper_figure_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"Wrote {len(expected_pdfs)} paper PDFs, "
        f"{len(expected_pdfs)} PNG previews, and "
        f"{manifest_path.relative_to(REPO_ROOT)}"
    )


if __name__ == "__main__":
    main()

