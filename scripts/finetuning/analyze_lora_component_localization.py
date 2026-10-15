#!/usr/bin/env python3
"""Analyze decoder Attention/MLP LoRA sufficiency, necessity, and transfer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from genloss.artifacts import prepare_output_dir
from genloss.finetuning_style import (
    COMPONENT_HATCHES,
    COMPONENT_LINESTYLES,
    COMPONENT_MARKERS,
    METHOD_COLORS,
)
from genloss.manifest import write_manifest
from genloss.stats import mcnemar_exact

SCHEMA_VERSION = "lora-component-localization-analysis-v3-reproduced-full"
N_TEST = 360
MODELS = (
    ("Qwen/Qwen3-VL-2B-Instruct", "Qwen3-VL 2B", "Qwen3-VL-2B-Instruct"),
    ("Qwen/Qwen3-VL-8B-Instruct", "Qwen3-VL 8B", "Qwen3-VL-8B-Instruct"),
)
METHODS = (
    "Raw",
    "Full LoRA",
    "Attention-only",
    "MLP-only",
    "Full, Attention off",
    "Full, MLP off",
)
INDEPENDENT_METHODS = ("Raw", "Full LoRA", "Attention-only", "MLP-only")
INTERVENTION_METHODS = (
    "Raw",
    "Full LoRA",
    "Full, Attention off",
    "Full, MLP off",
)
TRAINABLE_PARAMETERS = {
    "Qwen3-VL 2B": {
        "Attention-only": 6_422_528,
        "MLP-only": 11_010_048,
        "Full LoRA": 17_432_576,
    },
    "Qwen3-VL 8B": {
        "Attention-only": 15_335_424,
        "MLP-only": 28_311_552,
        "Full LoRA": 43_646_976,
    },
}
PRIMARY_CONTRASTS = (
    ("Attention-only", "MLP-only", "Attention-only − MLP-only"),
    ("Attention-only", "Full LoRA", "Attention-only − Full LoRA"),
    ("MLP-only", "Full LoRA", "MLP-only − Full LoRA"),
    ("Full LoRA", "Full, Attention off", "Full − Attention-off"),
    ("Full LoRA", "Full, MLP off", "Full − MLP-off"),
)


def holm_adjusted_pvalues(pvalues: Sequence[float]) -> list[float]:
    values = np.asarray(pvalues, dtype=np.float64)
    if values.ndim != 1 or np.any((values < 0) | (values > 1) | ~np.isfinite(values)):
        raise ValueError("Holm inputs must be finite p-values in [0, 1].")
    order = np.argsort(values)
    adjusted_sorted = np.empty(len(values), dtype=np.float64)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(values) - rank) * values[index])
        adjusted_sorted[rank] = min(1.0, running)
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = adjusted_sorted
    return adjusted.tolist()


def bootstrap_indices(
    truth: Sequence[int],
    *,
    samples: int,
    seed: int,
) -> np.ndarray:
    labels = np.asarray(truth, dtype=np.int64)
    rng = np.random.default_rng(seed)
    pieces = []
    for label in sorted(np.unique(labels).tolist()):
        positions = np.flatnonzero(labels == label)
        pieces.append(
            rng.choice(positions, size=(samples, len(positions)), replace=True)
        )
    return np.concatenate(pieces, axis=1)


def percentile_interval(values: np.ndarray) -> tuple[float, float]:
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def normalize_prediction_frame(
    frame: pd.DataFrame,
    *,
    model_id: str,
    model_label: str,
    domain: int,
    method: str,
    predicted_column: str,
    correct_column: str,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model_id": model_id,
            "model": model_label,
            "test_distractor_groups": domain,
            "method": method,
            "id": frame["id"].astype(str),
            "true_answer": pd.to_numeric(frame["true_answer"]).astype(int),
            "predicted_answer": pd.to_numeric(
                frame[predicted_column], errors="coerce"
            ),
            "correct": pd.to_numeric(frame[correct_column]).astype(int),
        }
    )


def ordered(
    frame: pd.DataFrame,
    *,
    expected_ids: Sequence[str],
    source: Path,
) -> pd.DataFrame:
    if frame["id"].duplicated().any():
        raise ValueError(f"Duplicate IDs in {source}")
    by_id = frame.set_index("id", drop=False)
    missing = set(expected_ids) - set(by_id.index)
    extra = set(by_id.index) - set(expected_ids)
    if missing or extra:
        raise ValueError(
            f"ID mismatch in {source}: missing={len(missing)}, extra={len(extra)}"
        )
    return by_id.loc[list(expected_ids)].reset_index(drop=True)


def load_long_predictions(
    *,
    results_root: Path,
    expected_ids: Sequence[str],
    source_domain: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Path]]:
    matrix_path = (
        results_root
        / "lora_0d_1d_2d_train_condition_transfer"
        / "comparison"
        / "per_example_predictions.csv"
    )
    matrix = pd.read_csv(matrix_path)
    frames: list[pd.DataFrame] = []
    reproduction_rows: list[dict[str, Any]] = []
    inputs: dict[str, Path] = {"existing_transfer_matrix": matrix_path}

    for model_id, model_label, model_tag in MODELS:
        model_matrix = matrix.loc[matrix["model_id"] == model_id].copy()
        model_matrix["id"] = model_matrix["id"].astype(str)
        model_matrix = ordered(
            model_matrix,
            expected_ids=expected_ids,
            source=matrix_path,
        )
        for domain in (0, 1, 2):
            frames.append(
                normalize_prediction_frame(
                    model_matrix,
                    model_id=model_id,
                    model_label=model_label,
                    domain=domain,
                    method="Raw",
                    predicted_column=f"d{domain}_raw_predicted",
                    correct_column=f"d{domain}_raw_correct",
                )
            )

        for family, method in (
            ("attention", "Attention-only"),
            ("mlp", "MLP-only"),
        ):
            path = (
                results_root
                / f"lora_{source_domain}d_component_transfer"
                / f"{family}_r16"
                / model_tag
                / "predictions.csv"
            )
            inputs[f"{model_tag}_{family}_component_predictions"] = path
            component = pd.read_csv(path)
            component["id"] = component["id"].astype(str)
            for domain in (0, 1, 2):
                selected = component.loc[
                    component["test_distractor_groups"].astype(int) == domain
                ].copy()
                selected = ordered(selected, expected_ids=expected_ids, source=path)
                frames.append(
                    normalize_prediction_frame(
                        selected,
                        model_id=model_id,
                        model_label=model_label,
                        domain=domain,
                        method=method,
                        predicted_column="predicted_answer",
                        correct_column="correct",
                    )
                )

        intervention_path = (
            results_root
            / f"lora_{source_domain}d_full_family_interventions"
            / model_tag
            / "predictions.csv"
        )
        inputs[f"{model_tag}_full_family_interventions"] = intervention_path
        interventions = pd.read_csv(intervention_path)
        interventions["id"] = interventions["id"].astype(str)
        variant_methods = {
            "full_lora_reproduced": "Full LoRA",
            "full_lora_no_attention": "Full, Attention off",
            "full_lora_no_mlp": "Full, MLP off",
        }
        for variant, method in variant_methods.items():
            for domain in (0, 1, 2):
                selected = interventions.loc[
                    (interventions["variant"] == variant)
                    & (
                        interventions["test_distractor_groups"].astype(int)
                        == domain
                    )
                ].copy()
                selected = ordered(
                    selected,
                    expected_ids=expected_ids,
                    source=intervention_path,
                )
                normalized = normalize_prediction_frame(
                    selected,
                    model_id=model_id,
                    model_label=model_label,
                    domain=domain,
                    method=method,
                    predicted_column="predicted_answer",
                    correct_column="correct",
                )
                if method == "Full LoRA":
                    expected_full = normalize_prediction_frame(
                        model_matrix,
                        model_id=model_id,
                        model_label=model_label,
                        domain=domain,
                        method=method,
                        predicted_column=(
                            f"d{domain}_lora_train_d{source_domain}_predicted"
                        ),
                        correct_column=(
                            f"d{domain}_lora_train_d{source_domain}_correct"
                        ),
                    )
                    expected_full = ordered(
                        expected_full,
                        expected_ids=expected_ids,
                        source=matrix_path,
                    )
                    if not normalized[["id", "true_answer"]].equals(
                        expected_full[["id", "true_answer"]]
                    ):
                        raise ValueError(
                            "Reproduced full-LoRA IDs or labels differ from the "
                            f"stored matrix for {model_label}, {domain}D"
                        )
                    current_predictions = normalized["predicted_answer"].to_numpy()
                    stored_predictions = expected_full["predicted_answer"].to_numpy()
                    prediction_matches = (
                        current_predictions == stored_predictions
                    ) | (
                        np.isnan(current_predictions)
                        & np.isnan(stored_predictions)
                    )
                    correctness_matches = (
                        normalized["correct"].to_numpy()
                        == expected_full["correct"].to_numpy()
                    )
                    reproduction_rows.append(
                        {
                            "model": model_label,
                            "train_distractor_groups": source_domain,
                            "test_distractor_groups": domain,
                            "n": len(normalized),
                            "stored_accuracy": float(expected_full["correct"].mean()),
                            "reproduced_accuracy": float(normalized["correct"].mean()),
                            "n_prediction_disagreements": int((~prediction_matches).sum()),
                            "prediction_agreement": float(prediction_matches.mean()),
                            "n_correctness_disagreements": int((~correctness_matches).sum()),
                            "exact_prediction_match": bool(prediction_matches.all()),
                        }
                    )
                frames.append(normalized)

    long = pd.concat(frames, ignore_index=True)
    long["signed_error"] = long["predicted_answer"] - long["true_answer"]
    long["abs_error"] = long["signed_error"].abs()
    expected_rows = len(MODELS) * 3 * len(METHODS) * N_TEST
    if len(long) != expected_rows:
        raise RuntimeError(f"Expected {expected_rows} rows, found {len(long)}")

    for model_id, model_label, _ in MODELS:
        for domain in (0, 1, 2):
            reference = ordered(
                long.loc[
                    (long["model_id"] == model_id)
                    & (long["test_distractor_groups"] == domain)
                    & (long["method"] == "Raw")
                ],
                expected_ids=expected_ids,
                source=matrix_path,
            )
            for method in METHODS:
                current = ordered(
                    long.loc[
                        (long["model_id"] == model_id)
                        & (long["test_distractor_groups"] == domain)
                        & (long["method"] == method)
                    ],
                    expected_ids=expected_ids,
                    source=matrix_path,
                )
                if not np.array_equal(
                    current["true_answer"].to_numpy(),
                    reference["true_answer"].to_numpy(),
                ):
                    raise ValueError(
                        f"Truth mismatch for {model_label}, {domain}D, {method}"
                    )

    return long, pd.DataFrame(reproduction_rows), inputs


def group_frame(
    long: pd.DataFrame,
    *,
    model: str,
    domain: int,
    method: str,
    expected_ids: Sequence[str],
) -> pd.DataFrame:
    selected = long.loc[
        (long["model"] == model)
        & (long["test_distractor_groups"] == domain)
        & (long["method"] == method)
    ].copy()
    return selected.set_index("id", drop=False).loc[list(expected_ids)].reset_index(drop=True)


def build_accuracy_and_bootstrap(
    long: pd.DataFrame,
    *,
    expected_ids: Sequence[str],
    samples: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[tuple[str, int], dict[str, np.ndarray]]]:
    rows: list[dict[str, Any]] = []
    cache: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    for model_index, (_, model_label, _) in enumerate(MODELS):
        for domain in (0, 1, 2):
            method_arrays = {}
            reference = group_frame(
                long,
                model=model_label,
                domain=domain,
                method="Raw",
                expected_ids=expected_ids,
            )
            indices = bootstrap_indices(
                reference["true_answer"].to_numpy(),
                samples=samples,
                seed=seed + model_index * 10 + domain,
            )
            for method in METHODS:
                current = group_frame(
                    long,
                    model=model_label,
                    domain=domain,
                    method=method,
                    expected_ids=expected_ids,
                )
                values = current["correct"].to_numpy(dtype=np.float64)
                draws = values[indices].mean(axis=1)
                low, high = percentile_interval(draws)
                method_arrays[method] = values
                method_arrays[f"{method}__bootstrap"] = draws
                rows.append(
                    {
                        "model": model_label,
                        "test_distractor_groups": domain,
                        "method": method,
                        "n": len(values),
                        "n_correct": int(values.sum()),
                        "accuracy": float(values.mean()),
                        "accuracy_ci_low": low,
                        "accuracy_ci_high": high,
                        "ci_method": (
                            "95% target-count-stratified percentile bootstrap"
                        ),
                        "bootstrap_samples": samples,
                    }
                )
            cache[(model_label, domain)] = method_arrays
    return pd.DataFrame(rows), cache


def discordance(a: np.ndarray, b: np.ndarray) -> tuple[int, int]:
    a_bool = a.astype(bool)
    b_bool = b.astype(bool)
    return (
        int(np.sum(a_bool & ~b_bool)),
        int(np.sum(~a_bool & b_bool)),
    )


def contrast_row(
    *,
    model: str,
    domain: int,
    method_a: str,
    method_b: str,
    label: str,
    arrays: dict[str, np.ndarray],
) -> dict[str, Any]:
    a = arrays[method_a]
    b = arrays[method_b]
    bootstrap_delta = arrays[f"{method_a}__bootstrap"] - arrays[
        f"{method_b}__bootstrap"
    ]
    low, high = percentile_interval(bootstrap_delta)
    a_only, b_only = discordance(a, b)
    return {
        "model": model,
        "test_distractor_groups": domain,
        "contrast": label,
        "method_a": method_a,
        "method_b": method_b,
        "accuracy_a": float(a.mean()),
        "accuracy_b": float(b.mean()),
        "delta_accuracy": float((a - b).mean()),
        "delta_ci_low": low,
        "delta_ci_high": high,
        "a_correct_b_wrong": a_only,
        "a_wrong_b_correct": b_only,
        "discordant_pairs": a_only + b_only,
        "mcnemar_p": mcnemar_exact(a, b),
    }


def build_primary_and_secondary(
    bootstrap_cache: dict[tuple[str, int], dict[str, np.ndarray]],
    *,
    source_domain: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    primary_rows = []
    secondary_rows = []
    for _, model_label, _ in MODELS:
        for method_a, method_b, label in PRIMARY_CONTRASTS:
            primary_rows.append(
                contrast_row(
                    model=model_label,
                    domain=source_domain,
                    method_a=method_a,
                    method_b=method_b,
                    label=label,
                    arrays=bootstrap_cache[(model_label, source_domain)],
                )
            )
        for domain in sorted({0, 1, 2} - {source_domain}):
            for method_a, method_b, label in PRIMARY_CONTRASTS:
                row = contrast_row(
                    model=model_label,
                    domain=domain,
                    method_a=method_a,
                    method_b=method_b,
                    label=label,
                    arrays=bootstrap_cache[(model_label, domain)],
                )
                row["analysis_role"] = "exploratory transfer contrast"
                secondary_rows.append(row)
    adjusted = holm_adjusted_pvalues([row["mcnemar_p"] for row in primary_rows])
    for row, value in zip(primary_rows, adjusted, strict=True):
        row["mcnemar_p_holm_10"] = value
        row["reject_holm_0_05"] = bool(value <= 0.05)
        row["analysis_role"] = "preregistered primary"
    return pd.DataFrame(primary_rows), pd.DataFrame(secondary_rows)


def build_transfer_degradation(
    bootstrap_cache: dict[tuple[str, int], dict[str, np.ndarray]],
    *,
    source_domain: int,
) -> pd.DataFrame:
    rows = []
    for _, model_label, _ in MODELS:
        source = bootstrap_cache[(model_label, source_domain)]
        for method in METHODS:
            for target_domain in sorted({0, 1, 2} - {source_domain}):
                target = bootstrap_cache[(model_label, target_domain)]
                observed = source[method].mean() - target[method].mean()
                draws = (
                    source[f"{method}__bootstrap"]
                    - target[f"{method}__bootstrap"]
                )
                low, high = percentile_interval(draws)
                rows.append(
                    {
                        "model": model_label,
                        "method": method,
                        "source_domain": source_domain,
                        "target_domain": target_domain,
                        "source_accuracy": float(source[method].mean()),
                        "target_accuracy": float(target[method].mean()),
                        "source_minus_target": float(observed),
                        "degradation_ci_low": low,
                        "degradation_ci_high": high,
                    }
                )
    return pd.DataFrame(rows)


def build_error_tables(long: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    error_rows = []
    per_count_rows = []
    digit_rows = []
    for (model, domain, method), group in long.groupby(
        ["model", "test_distractor_groups", "method"],
        sort=False,
    ):
        parsed = group["predicted_answer"].notna()
        errors = group.loc[parsed & (group["correct"] == 0), "signed_error"]
        error_rows.append(
            {
                "model": model,
                "test_distractor_groups": int(domain),
                "method": method,
                "n": len(group),
                "accuracy": float(group["correct"].mean()),
                "parse_rate": float(parsed.mean()),
                "mae": float(group.loc[parsed, "abs_error"].mean()),
                "mean_signed_error": float(group.loc[parsed, "signed_error"].mean()),
                "error_overcount_fraction": (
                    float((errors > 0).mean()) if len(errors) else np.nan
                ),
                "error_undercount_fraction": (
                    float((errors < 0).mean()) if len(errors) else np.nan
                ),
                "off_by_one_fraction_all": float(
                    (group.loc[parsed, "abs_error"] == 1).mean()
                ),
            }
        )
        for count, count_group in group.groupby("true_answer"):
            per_count_rows.append(
                {
                    "model": model,
                    "test_distractor_groups": int(domain),
                    "method": method,
                    "true_answer": int(count),
                    "n": len(count_group),
                    "accuracy": float(count_group["correct"].mean()),
                    "mae": float(count_group["abs_error"].mean()),
                }
            )
        digit_group = np.where(group["true_answer"] <= 9, "1–9", "10–20")
        for label in ("1–9", "10–20"):
            selected = group.loc[digit_group == label]
            digit_rows.append(
                {
                    "model": model,
                    "test_distractor_groups": int(domain),
                    "method": method,
                    "count_group": label,
                    "n": len(selected),
                    "accuracy": float(selected["correct"].mean()),
                    "mae": float(selected["abs_error"].mean()),
                }
            )
    return (
        pd.DataFrame(error_rows),
        pd.DataFrame(per_count_rows),
        pd.DataFrame(digit_rows),
    )


def build_efficiency_and_interaction(
    accuracy: pd.DataFrame,
    *,
    source_domain: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    efficiency_rows = []
    interaction_rows = []
    for _, model_label, _ in MODELS:
        source = accuracy.loc[
            (accuracy["model"] == model_label)
            & (accuracy["test_distractor_groups"] == source_domain)
        ].set_index("method")
        raw = float(source.loc["Raw", "accuracy"])
        for method, parameters in TRAINABLE_PARAMETERS[model_label].items():
            value = float(source.loc[method, "accuracy"])
            efficiency_rows.append(
                {
                    "model": model_label,
                    "method": method,
                    "trainable_parameters": parameters,
                    "accuracy": value,
                    "gain_over_raw": value - raw,
                    "gain_per_million_trainable_parameters": (
                        (value - raw) / (parameters / 1_000_000)
                    ),
                }
            )
        for domain in (0, 1, 2):
            values = accuracy.loc[
                (accuracy["model"] == model_label)
                & (accuracy["test_distractor_groups"] == domain)
            ].set_index("method")["accuracy"]
            interaction_rows.append(
                {
                    "model": model_label,
                    "test_distractor_groups": domain,
                    "full_accuracy": float(values["Full LoRA"]),
                    "attention_off_accuracy": float(
                        values["Full, Attention off"]
                    ),
                    "mlp_off_accuracy": float(values["Full, MLP off"]),
                    "raw_accuracy": float(values["Raw"]),
                    "accuracy_scale_nonadditivity": float(
                        values["Full LoRA"]
                        - values["Full, Attention off"]
                        - values["Full, MLP off"]
                        + values["Raw"]
                    ),
                    "interpretation_limit": (
                        "Descriptive accuracy-scale nonadditivity; not a "
                        "parameter-level interaction or causal synergy estimate."
                    ),
                }
            )
    return pd.DataFrame(efficiency_rows), pd.DataFrame(interaction_rows)


def build_trigger_audit(results_root: Path, *, source_domain: int) -> tuple[pd.DataFrame, dict[str, Path]]:
    rows = []
    inputs = {}
    for _, model_label, model_tag in MODELS:
        values = {}
        for family in ("attention", "mlp"):
            path = (
                results_root
                / f"lora_{source_domain}d_components"
                / f"{family}_r16"
                / model_tag
                / "summary.json"
            )
            inputs[f"{model_tag}_{family}_training_summary"] = path
            summary = json.loads(path.read_text(encoding="utf-8"))
            values[family] = float(summary["selected_val_accuracy"])
        gap = abs(values["attention"] - values["mlp"])
        rows.append(
            {
                "model": model_label,
                "attention_selected_val_accuracy": values["attention"],
                "mlp_selected_val_accuracy": values["mlp"],
                "absolute_gap": gap,
                "trigger_threshold": 0.05,
                "budget_matched_sensitivity_triggered": bool(gap >= 0.05),
            }
        )
    return pd.DataFrame(rows), inputs


def plot_transfer(
    accuracy: pd.DataFrame,
    *,
    methods: Sequence[str],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6), sharey=True)
    for axis, (_, model_label, _) in zip(axes, MODELS, strict=True):
        model_rows = accuracy.loc[accuracy["model"] == model_label]
        for method in methods:
            rows = model_rows.loc[model_rows["method"] == method].sort_values(
                "test_distractor_groups"
            )
            values = rows["accuracy"].to_numpy()
            low = rows["accuracy_ci_low"].to_numpy()
            high = rows["accuracy_ci_high"].to_numpy()
            axis.errorbar(
                rows["test_distractor_groups"].to_numpy(),
                values,
                yerr=np.vstack([values - low, high - values]),
                color=METHOD_COLORS[method],
                linestyle=COMPONENT_LINESTYLES[method],
                marker=COMPONENT_MARKERS[method],
                markersize=5,
                linewidth=2,
                capsize=3,
                label=method,
            )
        axis.set_title(model_label, fontsize=12, pad=8)
        axis.set_xticks([0, 1, 2], ["0D", "1D", "2D"])
        axis.set_xlabel("Held-out test condition")
        axis.grid(axis="y", alpha=0.25)
        axis.set_ylim(-0.03, 1.04)
    axes[0].set_ylabel("Exact generation accuracy")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1.0))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, title="Adaptation condition",
        loc="center left", bbox_to_anchor=(0.80, 0.50),
        ncol=1, frameon=False, fontsize=9, title_fontsize=9.5,
    )
    fig.subplots_adjust(
        bottom=0.14, left=0.08, right=0.77, top=0.90, wspace=0.16
    )
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_source_domain(
    accuracy: pd.DataFrame,
    output_path: Path,
    *,
    source_domain: int,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.6), sharey=True)
    panel_methods = (
        ("Raw", "Attention-only", "MLP-only", "Full LoRA"),
        ("Raw", "Full, Attention off", "Full, MLP off", "Full LoRA"),
    )
    titles = (
        "Independent training: sufficiency screen",
        "Full-checkpoint knockouts: necessity screen",
    )
    width = 0.36
    x = np.arange(2)
    for axis, methods, title in zip(axes, panel_methods, titles, strict=True):
        for method_index, method in enumerate(methods):
            positions = x + (method_index - 1.5) * width / 1.45
            values = []
            lows = []
            highs = []
            for _, model_label, _ in MODELS:
                row = accuracy.loc[
                    (accuracy["model"] == model_label)
                    & (accuracy["test_distractor_groups"] == source_domain)
                    & (accuracy["method"] == method)
                ].iloc[0]
                values.append(float(row["accuracy"]))
                lows.append(float(row["accuracy_ci_low"]))
                highs.append(float(row["accuracy_ci_high"]))
            values_array = np.asarray(values)
            axis.bar(
                positions,
                values_array,
                width=width / 1.55,
                color=METHOD_COLORS[method],
                label=method,
                edgecolor="#374151",
                linewidth=0.55,
                hatch=COMPONENT_HATCHES[method],
            )
            axis.errorbar(
                positions,
                values_array,
                yerr=np.vstack(
                    [
                        values_array - np.asarray(lows),
                        np.asarray(highs) - values_array,
                    ]
                ),
                fmt="none",
                ecolor="#111827",
                capsize=2,
                linewidth=1,
            )
        axis.set_title(title, fontsize=11, pad=8)
        axis.set_xticks(x, [model[1] for model in MODELS])
        axis.grid(axis="y", alpha=0.22)
        axis.set_ylim(0, 1.05)
        axis.legend(
            title="Adaptation condition", frameon=False, fontsize=8,
            title_fontsize=8.5, loc="upper center",
            bbox_to_anchor=(0.5, -0.14), ncol=2,
        )
    axes[0].set_ylabel(f"{source_domain}D held-out exact accuracy")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1.0))
    fig.subplots_adjust(
        left=0.08, right=0.99, bottom=0.30, top=0.88, wspace=0.15
    )
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def write_summary(
    path: Path,
    *,
    accuracy: pd.DataFrame,
    primary: pd.DataFrame,
    trigger: pd.DataFrame,
    reproduction: pd.DataFrame,
    bootstrap_samples: int,
    seed: int,
    source_domain: int,
) -> None:
    source = accuracy.loc[accuracy["test_distractor_groups"] == source_domain]
    transfer = accuracy.loc[accuracy["test_distractor_groups"] != source_domain]
    payload = {
        "schema_version": SCHEMA_VERSION,
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": seed,
        "primary_family_size": 10,
        "budget_sensitivity_triggered_any_model": bool(
            trigger["budget_matched_sensitivity_triggered"].any()
        ),
        "trigger_audit": trigger.to_dict(orient="records"),
        "full_lora_reproduction_audit": reproduction.to_dict(orient="records"),
        "source_domain": source_domain,
        "source_domain_accuracy": source[
            ["model", "method", "accuracy", "accuracy_ci_low", "accuracy_ci_high"]
        ].to_dict(orient="records"),
        "transfer_accuracy": transfer[
            [
                "model",
                "test_distractor_groups",
                "method",
                "accuracy",
                "accuracy_ci_low",
                "accuracy_ci_high",
            ]
        ].to_dict(orient="records"),
        "primary_tests": primary.to_dict(orient="records"),
        "interpretation_limits": [
            "One optimization seed; uncertainty intervals resample examples, not training runs.",
            "Rank-16 Attention and MLP adapters are not parameter matched.",
            "Independent adapters test sufficiency; full-adapter knockouts test dependence after co-training.",
            "New paired contrasts use the same-run reproduced full adapter; prior full predictions are concordance-audit references only.",
            "Accuracy-scale nonadditivity is descriptive and is not mechanistic synergy.",
            "Representation similarity is analyzed separately and is not causal evidence.",
        ],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def analyze(args: argparse.Namespace) -> None:
    source_domain = int(args.train_distractor_groups)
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

    long, reproduction, input_paths = load_long_predictions(
        results_root=results_root,
        expected_ids=expected_ids,
        source_domain=source_domain,
    )
    accuracy, bootstrap_cache = build_accuracy_and_bootstrap(
        long,
        expected_ids=expected_ids,
        samples=args.bootstrap_samples,
        seed=args.seed,
    )
    primary, secondary = build_primary_and_secondary(
        bootstrap_cache, source_domain=source_domain
    )
    degradation = build_transfer_degradation(
        bootstrap_cache, source_domain=source_domain
    )
    errors, per_count, digit_group = build_error_tables(long)
    efficiency, interactions = build_efficiency_and_interaction(
        accuracy, source_domain=source_domain
    )
    trigger, trigger_inputs = build_trigger_audit(
        results_root, source_domain=source_domain
    )
    input_paths.update(trigger_inputs)

    tables = {
        "per_example_predictions.csv": long,
        "accuracy_summary.csv": accuracy,
        "primary_source_domain_tests.csv": primary,
        "exploratory_transfer_contrasts.csv": secondary,
        "source_to_transfer_degradation.csv": degradation,
        "error_summary.csv": errors,
        "per_count_accuracy.csv": per_count,
        "digit_group_accuracy.csv": digit_group,
        "parameter_efficiency.csv": efficiency,
        "full_adapter_nonadditivity.csv": interactions,
        "full_lora_reproduction_audit.csv": reproduction,
        "budget_sensitivity_trigger.csv": trigger,
    }
    for filename, frame in tables.items():
        frame.to_csv(output_dir / filename, index=False)

    independent_pdf = output_dir / "independent_component_transfer_accuracy.pdf"
    intervention_pdf = output_dir / "full_adapter_family_interventions_accuracy.pdf"
    source_pdf = output_dir / "source_domain_sufficiency_and_necessity.pdf"
    plot_transfer(
        accuracy,
        methods=INDEPENDENT_METHODS,
        output_path=independent_pdf,
    )
    plot_transfer(
        accuracy,
        methods=INTERVENTION_METHODS,
        output_path=intervention_pdf,
    )
    plot_source_domain(accuracy, source_pdf, source_domain=source_domain)

    summary_path = output_dir / "summary.json"
    write_summary(
        summary_path,
        accuracy=accuracy,
        primary=primary,
        reproduction=reproduction,
        trigger=trigger,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
        source_domain=source_domain,
    )
    outputs = {
        name.replace(".", "_"): output_dir / name for name in tables
    }
    outputs.update(
        {
            "independent_component_transfer_pdf": independent_pdf,
            "full_adapter_interventions_pdf": intervention_pdf,
            "source_domain_summary_pdf": source_pdf,
            "summary_json": summary_path,
        }
    )
    write_manifest(
        output_dir / "run_manifest.json",
        args=args,
        repo_root=REPO_ROOT,
        inputs={
            "split_file": split_path,
            "protocol": (
                REPO_ROOT
                / "docs/preregistration_amendments/"
                "2026-08-04_one_two_distractor_lora_component_localization.md"
            ),
            "analysis_script": Path(__file__).resolve(),
            **input_paths,
        },
        outputs=outputs,
        notes=(
            "Preregistered same-rank decoder component-LoRA sufficiency, "
            "necessity, frozen transfer, and PDF-only visualization analysis."
        ),
        extra={
            "schema_version": SCHEMA_VERSION,
            "bootstrap_samples": args.bootstrap_samples,
            "primary_family_size": 10,
        },
    )
    print(accuracy.to_string(index=False), flush=True)
    print(f"\nPrimary {source_domain}D tests", flush=True)
    print(primary.to_string(index=False), flush=True)
    print(f"\nWrote component-localization analysis to {output_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train_distractor_groups",
        type=int,
        choices=(0, 1, 2),
        default=0,
    )
    parser.add_argument(
        "--results_root",
        default="results/counting_bias/finetuning",
    )
    parser.add_argument(
        "--split_file",
        default="data/splits/matched_counting_seed42.json",
    )
    parser.add_argument(
        "--output_dir",
        default=(
            "results/counting_bias/finetuning/"
            "lora_0d_component_localization/comparison"
        ),
    )
    parser.add_argument("--bootstrap_samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    analyze(parse_args())
