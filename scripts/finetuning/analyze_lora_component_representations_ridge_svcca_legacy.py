#!/usr/bin/env python3
"""Paired representation analysis for decoder component-LoRA experiments."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from genloss.artifacts import prepare_output_dir
from genloss.manifest import write_manifest

SCHEMA = "lora-component-representation-analysis-v1"
MODELS = (
    ("Qwen/Qwen3-VL-2B-Instruct", "Qwen3-VL 2B", "Qwen3-VL-2B-Instruct"),
    ("Qwen/Qwen3-VL-8B-Instruct", "Qwen3-VL 8B", "Qwen3-VL-8B-Instruct"),
)
METHODS = (
    ("Raw", "full", "raw"),
    ("Full LoRA", "full", "full_lora"),
    ("Attention-only", "attention", "attention_only"),
    ("MLP-only", "mlp", "mlp_only"),
    ("Full, Attention off", "full", "full_lora_no_attention"),
    ("Full, MLP off", "full", "full_lora_no_mlp"),
)
ADAPTED = tuple(x[0] for x in METHODS if x[0] != "Raw")
TOKENS = ("prompt_final", "visual_mean")
COLORS = {
    "Raw": "#6B7280",
    "Full LoRA": "#111827",
    "Attention-only": "#2563EB",
    "MLP-only": "#D97706",
    "Full, Attention off": "#7C3AED",
    "Full, MLP off": "#059669",
}
METRIC_LABELS = {
    "linear_cka": "Linear CKA to pretrained",
    "svcca_mean": "SVCCA to pretrained",
    "normalized_drift": "Normalized activation drift",
    "probe_accuracy": "0D-trained count-probe accuracy",
}


def load(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def path_for(
    root: Path,
    tag: str,
    source: str,
    variant: str,
    split: str,
    domain: int,
) -> Path:
    return (
        root / tag / source
        / f"representations__{variant}__{split}__d{domain}.pt"
    )


def validate_pair(
    raw: dict[str, Any],
    other: dict[str, Any],
    raw_path: Path,
    other_path: Path,
) -> None:
    for key in ("ids", "true_answer", "shape", "split", "test_distractor_groups"):
        a, b = raw[key], other[key]
        equal = torch.equal(a, b) if isinstance(a, torch.Tensor) else a == b
        if not equal:
            raise ValueError(f"Unpaired field {key}: {raw_path} vs {other_path}")


def centered_gram(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    x -= x.mean(0, keepdim=True)
    return x @ x.T


def cka(k: torch.Tensor, ell: torch.Tensor) -> float:
    denominator = ((k * k).sum() * (ell * ell).sum()).sqrt()
    if float(denominator) <= 0 or not torch.isfinite(denominator):
        return float("nan")
    return float(((k * ell).sum() / denominator).clamp(0, 1))


def drift(raw: torch.Tensor, other: torch.Tensor) -> float:
    raw, other = raw.float(), other.float()
    denominator = torch.linalg.vector_norm(raw)
    if float(denominator) <= 0 or not torch.isfinite(denominator):
        return float("nan")
    return float(torch.linalg.vector_norm(other - raw) / denominator)


def pca_subspace(
    gram: torch.Tensor,
    variance_threshold: float,
    cap: int,
) -> tuple[torch.Tensor, int, float, bool]:
    values, vectors = torch.linalg.eigh(gram)
    values, vectors = values.flip(0).clamp_min(0), vectors.flip(1)
    total = values.sum()
    if float(total) <= 0:
        return vectors[:, :0], 0, 0.0, False
    cumulative = values.cumsum(0) / total
    crossings = torch.nonzero(cumulative >= variance_threshold)
    required = int(crossings[0, 0]) + 1 if crossings.numel() else len(values)
    retained = max(1, min(required, cap, len(values)))
    return (
        vectors[:, :retained],
        retained,
        float(cumulative[retained - 1]),
        required <= cap,
    )


def svcca(left: torch.Tensor, right: torch.Tensor) -> tuple[float, float, int]:
    correlations = torch.linalg.svdvals(left.T @ right).clamp(0, 1)
    if not len(correlations):
        return float("nan"), float("nan"), 0
    return (
        float(correlations.mean()),
        float(correlations.median()),
        len(correlations),
    )


def inventory(trace_root: Path) -> pd.DataFrame:
    rows = []
    for model_id, model, tag in MODELS:
        for method, source, variant in METHODS:
            for split, domains in (("train", (0,)), ("test", (0, 1, 2))):
                for domain in domains:
                    path = path_for(
                        trace_root, tag, source, variant, split, domain
                    )
                    if not path.is_file() or not path.stat().st_size:
                        raise FileNotFoundError(path)
                    payload = load(path)
                    prompt = payload["prompt_final"]
                    visual = payload["visual_mean"]
                    if prompt.shape != visual.shape:
                        raise ValueError(f"Token summary shape mismatch: {path}")
                    if not torch.isfinite(prompt).all() or not torch.isfinite(visual).all():
                        raise ValueError(f"Non-finite representation: {path}")
                    rows.append(
                        {
                            "model_id": model_id,
                            "model": model,
                            "method": method,
                            "source": source,
                            "variant": variant,
                            "split": split,
                            "test_distractor_groups": domain,
                            "n": prompt.shape[0],
                            "n_layers": prompt.shape[1],
                            "hidden_size": prompt.shape[2],
                            "bytes": path.stat().st_size,
                            "path": str(path),
                        }
                    )
                    del payload
    return pd.DataFrame(rows)


def compute_similarity(
    trace_root: Path,
    device: torch.device,
    variance_threshold: float,
    cap: int,
) -> pd.DataFrame:
    rows = []
    for model_id, model, tag in MODELS:
        for domain in (0, 1, 2):
            raw_path = path_for(trace_root, tag, "full", "raw", "test", domain)
            raw_payload = load(raw_path)
            for token in TOKENS:
                raw_all = raw_payload[token]
                n_layers = raw_all.shape[1]
                raw_cache = []
                for layer in range(n_layers):
                    gram = centered_gram(raw_all[:, layer].to(device))
                    raw_cache.append(
                        (gram, *pca_subspace(gram, variance_threshold, cap))
                    )
                for method, source, variant in METHODS:
                    other_path = path_for(
                        trace_root, tag, source, variant, "test", domain
                    )
                    payload = raw_payload if method == "Raw" else load(other_path)
                    validate_pair(raw_payload, payload, raw_path, other_path)
                    other_all = payload[token]
                    for layer in range(n_layers):
                        raw_layer = raw_all[:, layer].to(device)
                        other_layer = other_all[:, layer].to(device)
                        other_gram = centered_gram(other_layer)
                        other_sub, other_n, other_var, other_reached = (
                            pca_subspace(
                                other_gram, variance_threshold, cap
                            )
                        )
                        cc_mean, cc_median, n_cc = svcca(
                            raw_cache[layer][1], other_sub
                        )
                        rows.append(
                            {
                                "model_id": model_id,
                                "model": model,
                                "test_distractor_groups": domain,
                                "token_type": token,
                                "method": method,
                                "layer_index": layer,
                                "layer_fraction": layer / max(n_layers - 1, 1),
                                "n": raw_all.shape[0],
                                "hidden_size": raw_all.shape[2],
                                "linear_cka": cka(
                                    raw_cache[layer][0], other_gram
                                ),
                                "normalized_drift": drift(
                                    raw_layer, other_layer
                                ),
                                "svcca_mean": cc_mean,
                                "svcca_median": cc_median,
                                "svcca_n_canonical": n_cc,
                                "raw_pca_components": raw_cache[layer][2],
                                "adapted_pca_components": other_n,
                                "raw_pca_retained_variance": raw_cache[layer][3],
                                "adapted_pca_retained_variance": other_var,
                                "raw_pca_reached_threshold_before_cap": (
                                    raw_cache[layer][4]
                                ),
                                "adapted_pca_reached_threshold_before_cap": (
                                    other_reached
                                ),
                            }
                        )
                    if method != "Raw":
                        del payload
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                del raw_cache
            del raw_payload
    return pd.DataFrame(rows)


def ridge_probe(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_sets: list[tuple[int, torch.Tensor, torch.Tensor]],
    ridge_fraction: float,
) -> list[dict[str, float | int]]:
    train_x, train_y = train_x.float(), train_y.float()
    mean = train_x.mean(0, keepdim=True)
    std = train_x.std(0, unbiased=False, keepdim=True).clamp_min(1e-5)
    train_z = (train_x - mean) / std
    target_mean = train_y.mean()
    gram = train_z @ train_z.T
    scale = torch.diagonal(gram).mean().clamp_min(1e-8)
    ridge_lambda = ridge_fraction * scale
    regularized = gram + ridge_lambda * torch.eye(
        len(gram), device=gram.device
    )
    centered_y = train_y - target_mean
    try:
        factor = torch.linalg.cholesky(regularized)
        dual = torch.cholesky_solve(centered_y[:, None], factor)[:, 0]
    except torch.linalg.LinAlgError:
        dual = torch.linalg.solve(regularized, centered_y)
    low, high = int(train_y.min()), int(train_y.max())
    rows = []
    for domain, test_x, test_y in test_sets:
        test_z = (test_x.float() - mean) / std
        continuous = (test_z @ train_z.T) @ dual + target_mean
        discrete = continuous.round().clamp(low, high)
        error = discrete - test_y.float()
        rows.append(
            {
                "test_distractor_groups": domain,
                "n": len(test_y),
                "accuracy": float((discrete == test_y).float().mean()),
                "mae": float(error.abs().mean()),
                "rmse": float(error.square().mean().sqrt()),
                "continuous_mae": float(
                    (continuous - test_y.float()).abs().mean()
                ),
                "ridge_lambda": float(ridge_lambda),
                "ridge_scale": float(scale),
                "minimum_count": low,
                "maximum_count": high,
            }
        )
    return rows


def compute_probes(
    trace_root: Path,
    device: torch.device,
    ridge_fraction: float,
) -> pd.DataFrame:
    rows = []
    for model_id, model, tag in MODELS:
        for method, source, variant in METHODS:
            train = load(path_for(trace_root, tag, source, variant, "train", 0))
            tests = {
                domain: load(
                    path_for(
                        trace_root, tag, source, variant, "test", domain
                    )
                )
                for domain in (0, 1, 2)
            }
            for domain, payload in tests.items():
                raw_path = path_for(
                    trace_root, tag, "full", "raw", "test", domain
                )
                raw = payload if method == "Raw" else load(raw_path)
                validate_pair(
                    raw,
                    payload,
                    raw_path,
                    path_for(
                        trace_root, tag, source, variant, "test", domain
                    ),
                )
                if method != "Raw":
                    del raw
            train_y = train["true_answer"].to(device)
            for token in TOKENS:
                train_all = train[token]
                n_layers = train_all.shape[1]
                for layer in range(n_layers):
                    test_sets = [
                        (
                            domain,
                            payload[token][:, layer].to(device),
                            payload["true_answer"].to(device),
                        )
                        for domain, payload in tests.items()
                    ]
                    for result in ridge_probe(
                        train_all[:, layer].to(device),
                        train_y,
                        test_sets,
                        ridge_fraction,
                    ):
                        rows.append(
                            {
                                "model_id": model_id,
                                "model": model,
                                "method": method,
                                "train_distractor_groups": 0,
                                "token_type": token,
                                "layer_index": layer,
                                "layer_fraction": layer / max(n_layers - 1, 1),
                                "hidden_size": train_all.shape[2],
                                "ridge_fraction": ridge_fraction,
                                **result,
                            }
                        )
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            del train, tests
    return pd.DataFrame(rows).rename(columns={"accuracy": "probe_accuracy"})


def compute_associations(
    similarity: pd.DataFrame,
    probes: pd.DataFrame,
    behavior: pd.DataFrame,
) -> pd.DataFrame:
    keys = [
        "model",
        "method",
        "test_distractor_groups",
        "token_type",
        "layer_index",
    ]
    merged = similarity.merge(
        probes[keys + ["probe_accuracy"]],
        on=keys,
        validate="one_to_one",
    ).merge(
        behavior[
            ["model", "method", "test_distractor_groups", "accuracy"]
        ].rename(columns={"accuracy": "behavioral_accuracy"}),
        on=["model", "method", "test_distractor_groups"],
        validate="many_to_one",
    )
    group_keys = [
        "model",
        "test_distractor_groups",
        "token_type",
        "layer_index",
        "layer_fraction",
    ]
    rows = []
    for key, group in merged[merged.method.isin(ADAPTED)].groupby(group_keys):
        for metric in (
            "linear_cka",
            "svcca_mean",
            "normalized_drift",
            "probe_accuracy",
        ):
            valid = group[[metric, "behavioral_accuracy"]].dropna()
            if len(valid) >= 3 and valid[metric].nunique() >= 2:
                result = spearmanr(valid[metric], valid.behavioral_accuracy)
                rho, pvalue = float(result.statistic), float(result.pvalue)
            else:
                rho, pvalue = float("nan"), float("nan")
            rows.append(
                {
                    **dict(zip(group_keys, key)),
                    "metric": metric,
                    "n_adapter_conditions": len(valid),
                    "spearman_rho": rho,
                    "unadjusted_pvalue": pvalue,
                    "scope": "descriptive; five adapted conditions",
                }
            )
    return pd.DataFrame(rows)


def plot_grid(
    frame: pd.DataFrame,
    token: str,
    value: str,
    path: Path,
    include_raw: bool,
) -> None:
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(13.6, 7.2),
        sharex=True,
        sharey=value != "normalized_drift",
    )
    methods = tuple(x[0] for x in METHODS) if include_raw else ADAPTED
    for row, (_, model, _) in enumerate(MODELS):
        for column, domain in enumerate((0, 1, 2)):
            axis = axes[row, column]
            selected = frame[
                (frame.model == model)
                & (frame.test_distractor_groups == domain)
                & (frame.token_type == token)
            ]
            for method in methods:
                line = selected[selected.method == method].sort_values(
                    "layer_index"
                )
                axis.plot(
                    line.layer_fraction,
                    line[value],
                    label=method,
                    color=COLORS[method],
                    linewidth=1.6,
                )
            axis.set_title(f"{model} · {domain}D test", fontsize=10, pad=7)
            axis.grid(alpha=0.22, linewidth=0.6)
            if row == 1:
                axis.set_xlabel("Normalized decoder depth")
            if column == 0:
                axis.set_ylabel(
                    "Exact rounded-count accuracy"
                    if value == "probe_accuracy"
                    else METRIC_LABELS[value]
                )
            if value != "normalized_drift":
                axis.set_ylim(-0.02, 1.02)
            if value == "probe_accuracy":
                axis.yaxis.set_major_formatter(PercentFormatter(1))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, title="Adapter condition",
        loc="center left", bbox_to_anchor=(0.825, 0.50),
        ncol=1, frameon=False, fontsize=8.7, title_fontsize=9.2,
    )
    title = (
        "0D-trained full-dimensional linear count probe"
        if value == "probe_accuracy"
        else METRIC_LABELS[value]
    )
    token_label = (
        "Final prompt token" if token == "prompt_final" else "Visual-token mean"
    )
    fig.suptitle(
        f"{title}\nToken summary: {token_label}", fontsize=13, y=0.985,
    )
    fig.subplots_adjust(
        left=0.075, right=0.80, bottom=0.10, top=0.84,
        wspace=0.22, hspace=0.30,
    )
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_associations(frame: pd.DataFrame, token: str, path: Path) -> None:
    metrics = tuple(METRIC_LABELS)
    fig, axes = plt.subplots(
        4,
        2,
        figsize=(12.2, 12.8),
        sharex=True,
        sharey=True,
    )
    for row, metric in enumerate(metrics):
        for column, (_, model, _) in enumerate(MODELS):
            axis = axes[row, column]
            selected = frame[
                (frame.model == model)
                & (frame.token_type == token)
                & (frame.metric == metric)
            ]
            for domain, style in ((0, "-"), (1, "--"), (2, ":")):
                line = selected[
                    selected.test_distractor_groups == domain
                ].sort_values("layer_index")
                axis.plot(
                    line.layer_fraction,
                    line.spearman_rho,
                    label=f"test {domain}D",
                    color="#111827",
                    linestyle=style,
                    linewidth=1.7,
                )
            axis.axhline(0, color="#9CA3AF", linewidth=0.7)
            axis.set_ylim(-1.04, 1.04)
            axis.grid(alpha=0.22, linewidth=0.6)
            if row == 0:
                axis.set_title(model)
            if column == 0:
                axis.set_ylabel(
                    f"{METRIC_LABELS[metric]}\nSpearman ρ with accuracy",
                    fontsize=9,
                )
            if row == 3:
                axis.set_xlabel("Normalized decoder depth")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, title="Held-out condition",
        loc="center left", bbox_to_anchor=(0.825, 0.50),
        ncol=1, frameon=False, title_fontsize=9.5,
    )
    token_label = (
        "Final prompt token" if token == "prompt_final" else "Visual-token mean"
    )
    fig.suptitle(
        "Descriptive metric–behavior association across five adapter "
        f"conditions\nToken summary: {token_label}",
        fontsize=12.5, y=0.985,
    )
    fig.subplots_adjust(
        left=0.18, right=0.79, bottom=0.07, top=0.91,
        wspace=0.25, hspace=0.24,
    )
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def last_layer(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.sort_values("layer_index")
        .groupby(
            ["model", "test_distractor_groups", "token_type", "method"],
            sort=False,
        )
        .tail(1)
    )


def copy_provenance(trace_root: Path, output_dir: Path) -> list[Path]:
    copied = []
    for _, _, tag in MODELS:
        for source in ("full", "attention", "mlp"):
            destination = output_dir / "trace_provenance" / tag / source
            destination.mkdir(parents=True, exist_ok=True)
            for name in ("summary.json", "run_manifest.json"):
                target = destination / name
                shutil.copy2(trace_root / tag / source / name, target)
                copied.append(target)
    return copied


def run(args: argparse.Namespace) -> None:
    trace_root = Path(args.trace_root).resolve()
    output_dir = prepare_output_dir(
        Path(args.output_dir).resolve(), overwrite=args.overwrite
    )
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print("Validating representation inventory...", flush=True)
    trace_inventory = inventory(trace_root)
    inventory_path = output_dir / "trace_inventory.csv"
    trace_inventory.to_csv(inventory_path, index=False)

    print("Computing paired representation geometry...", flush=True)
    similarity = compute_similarity(
        trace_root,
        device,
        args.svcca_variance_threshold,
        args.svcca_max_components,
    )
    similarity_path = output_dir / "representation_similarity_by_layer.csv"
    similarity.to_csv(similarity_path, index=False)

    print("Fitting fixed 0D-source linear probes...", flush=True)
    probes = compute_probes(trace_root, device, args.ridge_fraction)
    probe_path = output_dir / "count_probe_transfer_by_layer.csv"
    probes.to_csv(probe_path, index=False)

    behavior_path = Path(args.behavior_accuracy).resolve()
    associations = compute_associations(
        similarity, probes, pd.read_csv(behavior_path)
    )
    association_path = output_dir / "metric_behavior_associations_by_layer.csv"
    associations.to_csv(association_path, index=False)

    final_similarity, final_probes = last_layer(similarity), last_layer(probes)
    final_similarity_path = output_dir / "final_layer_similarity.csv"
    final_probe_path = output_dir / "final_layer_probe_transfer.csv"
    final_similarity.to_csv(final_similarity_path, index=False)
    final_probes.to_csv(final_probe_path, index=False)

    outputs = {
        "trace_inventory": inventory_path,
        "similarity": similarity_path,
        "probes": probe_path,
        "associations": association_path,
        "final_similarity": final_similarity_path,
        "final_probes": final_probe_path,
    }
    for token in TOKENS:
        for metric in ("linear_cka", "svcca_mean", "normalized_drift"):
            path = output_dir / f"{token}__{metric}_by_layer.pdf"
            plot_grid(similarity, token, metric, path, include_raw=False)
            outputs[f"{token}_{metric}_pdf"] = path
        path = output_dir / f"{token}__count_probe_transfer.pdf"
        plot_grid(probes, token, "probe_accuracy", path, include_raw=True)
        outputs[f"{token}_probe_pdf"] = path
        path = output_dir / f"{token}__metric_behavior_association.pdf"
        plot_associations(associations, token, path)
        outputs[f"{token}_association_pdf"] = path

    maxima = []
    for key, group in associations.dropna(subset=["spearman_rho"]).groupby(
        ["model", "test_distractor_groups", "token_type", "metric"]
    ):
        row = group.loc[group.spearman_rho.abs().idxmax()]
        maxima.append(
            {
                "model": key[0],
                "test_distractor_groups": int(key[1]),
                "token_type": key[2],
                "metric": key[3],
                "layer_index": int(row.layer_index),
                "layer_fraction": float(row.layer_fraction),
                "spearman_rho": float(row.spearman_rho),
                "warning": "Layer-selected description; n=5; not causal.",
            }
        )
    summary = {
        "schema_version": SCHEMA,
        "device": str(device),
        "ridge_probe": {
            "kind": "full-dimensional dual linear ridge",
            "train_domain": "0D only",
            "feature_scaling": "0D-train per-feature z-score",
            "ridge_fraction": args.ridge_fraction,
            "lambda": "fraction * mean diagonal of train linear kernel",
            "selection": "fixed globally; no condition-specific tuning",
        },
        "svcca": {
            "variance_threshold": args.svcca_variance_threshold,
            "maximum_components": args.svcca_max_components,
            "method": "exact sample-Gram PCA followed by whitened CCA",
        },
        "final_layer_similarity": final_similarity.to_dict(orient="records"),
        "final_layer_probe_accuracy": final_probes.to_dict(orient="records"),
        "largest_absolute_descriptive_associations": maxima,
        "interpretation_limits": [
            "One optimization seed; no run-to-run uncertainty.",
            "Similarity and probe accessibility are not causal-use evidence.",
            "Within-domain correlations use only five adapted conditions.",
            "SVCCA is capped at the configured maximum components.",
            "The source probe is never refit on 1D or 2D.",
        ],
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    outputs["summary"] = summary_path
    for index, path in enumerate(copy_provenance(trace_root, output_dir)):
        outputs[f"trace_provenance_{index:02d}"] = path

    write_manifest(
        output_dir / "run_manifest.json",
        args=args,
        repo_root=ROOT,
        inputs={
            "behavior_accuracy": behavior_path,
            "protocol": ROOT / "docs/preregistration_amendments/"
            "2026-07-29_zero_distractor_lora_component_localization.md",
            "analyzer": Path(__file__).resolve(),
            **{
                f"{tag}_{source}_trace_manifest":
                trace_root / tag / source / "run_manifest.json"
                for _, _, tag in MODELS
                for source in ("full", "attention", "mlp")
            },
        },
        outputs=outputs,
        notes=(
            "Paired representation geometry, fixed 0D-source linear probes, "
            "descriptive metric-behavior associations, and PDF-only figures."
        ),
        extra={"schema_version": SCHEMA},
    )
    print(f"Wrote representation analysis to {output_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trace_root", default="/tmp/lora_component_representations"
    )
    parser.add_argument(
        "--behavior_accuracy",
        default="results/counting_bias/finetuning/"
        "lora_0d_component_localization/comparison/accuracy_summary.csv",
    )
    parser.add_argument(
        "--output_dir",
        default="results/counting_bias/finetuning/"
        "lora_0d_component_localization/representation_analysis",
    )
    parser.add_argument("--ridge_fraction", type=float, default=1e-2)
    parser.add_argument("--svcca_variance_threshold", type=float, default=0.99)
    parser.add_argument("--svcca_max_components", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
