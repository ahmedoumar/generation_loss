#!/usr/bin/env python3
"""Analyze component-LoRA representations with CKA, drift, and logistic probes.

The active v2 analysis deliberately excludes SVCCA. Count accessibility is
measured with a full-dimensional 20-class multinomial logistic probe trained
only on the declared source-domain representations and evaluated without
refitting on matched 0D/1D/2D examples.
"""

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
from genloss.finetuning_style import COMPONENT_LINESTYLES, METHOD_COLORS
from genloss.manifest import write_manifest

SCHEMA = "lora-component-representation-analysis-v3-source-domain-logistic"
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
ADAPTED = tuple(item[0] for item in METHODS if item[0] != "Raw")
TOKENS = ("prompt_final", "visual_mean")
METRIC_LABELS = {
    "linear_cka": "Linear CKA to pretrained",
    "normalized_drift": "Normalized activation drift",
    "logistic_probe_accuracy": "Source-trained logistic-probe accuracy",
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
        root
        / tag
        / source
        / f"representations__{variant}__{split}__d{domain}.pt"
    )


def validate_pair(
    raw: dict[str, Any],
    other: dict[str, Any],
    raw_path: Path,
    other_path: Path,
) -> None:
    for key in ("ids", "true_answer", "shape", "split", "test_distractor_groups"):
        left, right = raw[key], other[key]
        equal = (
            torch.equal(left, right)
            if isinstance(left, torch.Tensor)
            else left == right
        )
        if not equal:
            raise ValueError(f"Unpaired field {key}: {raw_path} vs {other_path}")


def centered_gram(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    x = x - x.mean(dim=0, keepdim=True)
    return x @ x.T


def cka(k: torch.Tensor, ell: torch.Tensor) -> float:
    denominator = torch.sqrt(torch.sum(k * k) * torch.sum(ell * ell))
    if float(denominator) <= 0 or not torch.isfinite(denominator):
        return float("nan")
    return float(((k * ell).sum() / denominator).clamp(0, 1))


def drift(raw: torch.Tensor, other: torch.Tensor) -> float:
    raw, other = raw.float(), other.float()
    denominator = torch.linalg.vector_norm(raw)
    if float(denominator) <= 0 or not torch.isfinite(denominator):
        return float("nan")
    return float(torch.linalg.vector_norm(other - raw) / denominator)


def inventory(trace_root: Path, *, source_domain: int) -> pd.DataFrame:
    rows = []
    for model_id, model, tag in MODELS:
        for method, source, variant in METHODS:
            for split, domains in (("train", (source_domain,)), ("test", (0, 1, 2))):
                for domain in domains:
                    path = path_for(
                        trace_root,
                        tag,
                        source,
                        variant,
                        split,
                        domain,
                    )
                    if not path.is_file() or not path.stat().st_size:
                        raise FileNotFoundError(path)
                    payload = load(path)
                    prompt = payload["prompt_final"]
                    visual = payload["visual_mean"]
                    if prompt.shape != visual.shape:
                        raise ValueError(f"Token-summary shape mismatch: {path}")
                    if not torch.isfinite(prompt).all():
                        raise ValueError(f"Non-finite prompt representation: {path}")
                    if not torch.isfinite(visual).all():
                        raise ValueError(f"Non-finite visual representation: {path}")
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
) -> pd.DataFrame:
    rows = []
    for model_id, model, tag in MODELS:
        for domain in (0, 1, 2):
            raw_path = path_for(trace_root, tag, "full", "raw", "test", domain)
            raw_payload = load(raw_path)
            for token in TOKENS:
                raw_all = raw_payload[token]
                n_layers = raw_all.shape[1]
                raw_grams = [
                    centered_gram(raw_all[:, layer].to(device))
                    for layer in range(n_layers)
                ]
                for method, source, variant in METHODS:
                    other_path = path_for(
                        trace_root,
                        tag,
                        source,
                        variant,
                        "test",
                        domain,
                    )
                    payload = raw_payload if method == "Raw" else load(other_path)
                    validate_pair(raw_payload, payload, raw_path, other_path)
                    other_all = payload[token]
                    for layer in range(n_layers):
                        raw_layer = raw_all[:, layer].to(device)
                        other_layer = other_all[:, layer].to(device)
                        other_gram = centered_gram(other_layer)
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
                                    raw_grams[layer],
                                    other_gram,
                                ),
                                "normalized_drift": drift(
                                    raw_layer,
                                    other_layer,
                                ),
                            }
                        )
                    if method != "Raw":
                        del payload
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                del raw_grams
            del raw_payload
    return pd.DataFrame(rows)


from genloss.logistic_probe import (
    class_indices as class_indices,
    evaluate_multinomial_logistic_layers as evaluate_multinomial_logistic_layers,
    fit_multinomial_logistic_layers as fit_multinomial_logistic_layers,
)

def compute_probes(
    trace_root: Path,
    device: torch.device,
    args: argparse.Namespace,
    *,
    source_domain: int,
) -> pd.DataFrame:
    rows = []
    for model_id, model, tag in MODELS:
        for method, source, variant in METHODS:
            train_path = path_for(
                trace_root,
                tag,
                source,
                variant,
                "train",
                source_domain,
            )
            train = load(train_path)
            tests = {
                domain: load(
                    path_for(
                        trace_root,
                        tag,
                        source,
                        variant,
                        "test",
                        domain,
                    )
                )
                for domain in (0, 1, 2)
            }
            for domain, payload in tests.items():
                raw_path = path_for(
                    trace_root,
                    tag,
                    "full",
                    "raw",
                    "test",
                    domain,
                )
                raw = payload if method == "Raw" else load(raw_path)
                validate_pair(
                    raw,
                    payload,
                    raw_path,
                    path_for(
                        trace_root,
                        tag,
                        source,
                        variant,
                        "test",
                        domain,
                    ),
                )
                if method != "Raw":
                    del raw

            for token in TOKENS:
                print(
                    f"  logistic probe: {model}, {method}, {token}",
                    flush=True,
                )
                train_states = train[token]
                n_layers = train_states.shape[1]
                fit = fit_multinomial_logistic_layers(
                    train_states,
                    train["true_answer"],
                    device=device,
                    l2_strength=args.logistic_l2,
                    max_iter=args.logistic_max_iter,
                    max_eval=args.logistic_max_eval,
                    history_size=args.logistic_history_size,
                    tolerance_grad=args.logistic_tolerance_grad,
                    tolerance_change=args.logistic_tolerance_change,
                )
                evaluations = {
                    domain: evaluate_multinomial_logistic_layers(
                        fit,
                        payload[token],
                        payload["true_answer"],
                        device=device,
                    )
                    for domain, payload in tests.items()
                }
                print(
                    "    "
                    f"iterations={fit['optimizer_iterations']}, "
                    f"function_evaluations="
                    f"{fit['optimizer_function_evaluations']}, "
                    f"max_gradient="
                    f"{float(fit['gradient_inf_norm'].max()):.3e}",
                    flush=True,
                )
                for layer in range(n_layers):
                    for domain, result in evaluations.items():
                        rows.append(
                            {
                                "model_id": model_id,
                                "model": model,
                                "method": method,
                                "train_distractor_groups": source_domain,
                                "test_distractor_groups": domain,
                                "token_type": token,
                                "layer_index": layer,
                                "layer_fraction": layer
                                / max(n_layers - 1, 1),
                                "hidden_size": train_states.shape[2],
                                "n_classes": len(fit["classes"]),
                                "minimum_count": int(fit["classes"].min()),
                                "maximum_count": int(fit["classes"].max()),
                                "n_train": len(train["true_answer"]),
                                "n": len(tests[domain]["true_answer"]),
                                "logistic_probe_accuracy": float(
                                    result["accuracy"][layer]
                                ),
                                "logistic_probe_nll": float(
                                    result["nll"][layer]
                                ),
                                "logistic_probe_mean_max_probability": float(
                                    result["mean_max_probability"][layer]
                                ),
                                "train_accuracy": float(
                                    fit["train_accuracy"][layer]
                                ),
                                "train_nll": float(fit["train_nll"][layer]),
                                "weight_norm": float(
                                    fit["weight_norm"][layer]
                                ),
                                "gradient_inf_norm": float(
                                    fit["gradient_inf_norm"][layer]
                                ),
                                "logistic_l2_strength": args.logistic_l2,
                                "optimizer": "torch_lbfgs_strong_wolfe",
                                "optimizer_iterations": fit[
                                    "per_layer_optimizer_iterations"
                                ][layer],
                                "optimizer_function_evaluations": fit[
                                    "per_layer_optimizer_function_evaluations"
                                ][layer],
                                "closure_calls_including_final_audit": fit[
                                    "per_layer_closure_calls_including_final_audit"
                                ][layer],
                                "final_objective": float(
                                    fit["per_layer_final_objective"][layer]
                                ),
                            }
                        )
                del fit, evaluations
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            del train, tests
    return pd.DataFrame(rows)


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
        probes[keys + ["logistic_probe_accuracy"]],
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
        for metric in METRIC_LABELS:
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
    methods = tuple(item[0] for item in METHODS) if include_raw else ADAPTED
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
                    color=METHOD_COLORS[method],
                    linestyle=COMPONENT_LINESTYLES[method],
                    linewidth=1.6,
                )
            axis.set_title(f"{model} · {domain}D test", fontsize=10, pad=7)
            axis.grid(alpha=0.22, linewidth=0.6)
            if row == 1:
                axis.set_xlabel("Normalized decoder depth")
            if column == 0:
                axis.set_ylabel(
                    "Exact 20-class accuracy"
                    if value == "logistic_probe_accuracy"
                    else METRIC_LABELS[value]
                )
            if value != "normalized_drift":
                axis.set_ylim(-0.02, 1.02)
            if value == "logistic_probe_accuracy":
                axis.yaxis.set_major_formatter(PercentFormatter(1))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        title="Adapter condition",
        loc="center left",
        bbox_to_anchor=(0.825, 0.50),
        ncol=1,
        frameon=False,
        fontsize=8.7,
        title_fontsize=9.2,
    )
    title = (
        "Source-trained multinomial logistic count probe"
        if value == "logistic_probe_accuracy"
        else METRIC_LABELS[value]
    )
    token_label = (
        "Final prompt token"
        if token == "prompt_final"
        else "Visual-token mean"
    )
    fig.suptitle(title, fontsize=13, y=0.985)
    fig.text(
        0.5,
        0.935,
        f"Token summary: {token_label}",
        ha="center",
        va="top",
        fontsize=10.5,
    )
    fig.subplots_adjust(
        left=0.075,
        right=0.80,
        bottom=0.10,
        top=0.84,
        wspace=0.22,
        hspace=0.30,
    )
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_associations(
    frame: pd.DataFrame,
    token: str,
    path: Path,
) -> None:
    metrics = tuple(METRIC_LABELS)
    fig, axes = plt.subplots(
        len(metrics),
        2,
        figsize=(12.2, 9.8),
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
            if row == len(metrics) - 1:
                axis.set_xlabel("Normalized decoder depth")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        title="Held-out condition",
        loc="center left",
        bbox_to_anchor=(0.825, 0.50),
        ncol=1,
        frameon=False,
        title_fontsize=9.5,
    )
    token_label = (
        "Final prompt token"
        if token == "prompt_final"
        else "Visual-token mean"
    )
    fig.suptitle(
        "Descriptive metric–behavior association across five adapter conditions",
        fontsize=12.5,
        y=0.985,
    )
    fig.text(
        0.5,
        0.945,
        f"Token summary: {token_label}",
        ha="center",
        va="top",
        fontsize=10.5,
    )
    fig.subplots_adjust(
        left=0.18,
        right=0.79,
        bottom=0.08,
        top=0.89,
        wspace=0.25,
        hspace=0.27,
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
    source_domain = int(args.train_distractor_groups)
    trace_root = Path(args.trace_root).resolve()
    output_dir = prepare_output_dir(
        Path(args.output_dir).resolve(),
        overwrite=args.overwrite,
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
    trace_inventory = inventory(trace_root, source_domain=source_domain)
    inventory_path = output_dir / "trace_inventory.csv"
    trace_inventory.to_csv(inventory_path, index=False)

    print("Computing paired CKA and aligned drift...", flush=True)
    similarity = compute_similarity(trace_root, device)
    similarity_path = output_dir / "representation_similarity_by_layer.csv"
    similarity.to_csv(similarity_path, index=False)

    print(
        f"Fitting fixed {source_domain}D-source multinomial logistic probes...",
        flush=True,
    )
    probes = compute_probes(
        trace_root, device, args, source_domain=source_domain
    )
    probe_path = (
        output_dir / "multinomial_logistic_probe_transfer_by_layer.csv"
    )
    probes.to_csv(probe_path, index=False)

    behavior_path = Path(args.behavior_accuracy).resolve()
    associations = compute_associations(
        similarity,
        probes,
        pd.read_csv(behavior_path),
    )
    association_path = output_dir / "metric_behavior_associations_by_layer.csv"
    associations.to_csv(association_path, index=False)

    final_similarity = last_layer(similarity)
    final_probes = last_layer(probes)
    final_similarity_path = output_dir / "final_layer_similarity.csv"
    final_probe_path = (
        output_dir / "final_layer_multinomial_logistic_probe_transfer.csv"
    )
    final_similarity.to_csv(final_similarity_path, index=False)
    final_probes.to_csv(final_probe_path, index=False)

    outputs = {
        "trace_inventory": inventory_path,
        "similarity": similarity_path,
        "multinomial_logistic_probes": probe_path,
        "associations": association_path,
        "final_similarity": final_similarity_path,
        "final_multinomial_logistic_probes": final_probe_path,
    }
    for token in TOKENS:
        for metric in ("linear_cka", "normalized_drift"):
            path = output_dir / f"{token}__{metric}_by_layer.pdf"
            plot_grid(
                similarity,
                token,
                metric,
                path,
                include_raw=False,
            )
            outputs[f"{token}_{metric}_pdf"] = path
        path = (
            output_dir
            / f"{token}__multinomial_logistic_probe_transfer.pdf"
        )
        plot_grid(
            probes,
            token,
            "logistic_probe_accuracy",
            path,
            include_raw=True,
        )
        outputs[f"{token}_multinomial_logistic_probe_pdf"] = path
        path = output_dir / f"{token}__metric_behavior_association.pdf"
        plot_associations(associations, token, path)
        outputs[f"{token}_association_pdf"] = path

    maxima = []
    valid_associations = associations.dropna(subset=["spearman_rho"])
    for key, group in valid_associations.groupby(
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
        "train_distractor_groups": source_domain,
        "active_metrics": list(METRIC_LABELS),
        "multinomial_logistic_probe": {
            "kind": "full-dimensional 20-class softmax linear classifier",
            "train_domain": f"{source_domain}D only",
            "feature_scaling": f"{source_domain}D-train per-feature z-score",
            "l2_strength": args.logistic_l2,
            "optimizer": "independent per-layer deterministic full-batch torch LBFGS",
            "line_search": "strong_wolfe",
            "max_iter": args.logistic_max_iter,
            "max_eval": args.logistic_max_eval,
            "history_size": args.logistic_history_size,
            "tolerance_grad": args.logistic_tolerance_grad,
            "tolerance_change": args.logistic_tolerance_change,
            "selection": "fixed globally; no condition-specific tuning",
            "target_domain_refitting": False,
        },
        "final_layer_similarity": final_similarity.to_dict(orient="records"),
        "final_layer_logistic_probe": final_probes.to_dict(orient="records"),
        "largest_absolute_descriptive_associations": maxima,
        "interpretation_limits": [
            "One optimization seed; no run-to-run uncertainty.",
            "CKA, drift, and probe accessibility are not causal-use evidence.",
            "Within-domain correlations use only five adapted conditions.",
            "The source logistic probe is never refit on any target domain.",
            "The logistic probe is a post-hoc readout, not a VLM output head.",
        ],
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    outputs["summary"] = summary_path
    for index, path in enumerate(copy_provenance(trace_root, output_dir)):
        outputs[f"trace_provenance_{index:02d}"] = path

    amendment = (
        ROOT
        / "docs/preregistration_amendments/"
        "2026-07-30_component_representation_logistic_supersession.md"
    )
    write_manifest(
        output_dir / "run_manifest.json",
        args=args,
        repo_root=ROOT,
        inputs={
            "behavior_accuracy": behavior_path,
            "protocol": ROOT / "docs/preregistration_amendments/"
            "2026-08-04_one_two_distractor_lora_component_localization.md",
            "metric_supersession": amendment,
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
            "Active v3 paired representation analysis: linear CKA, aligned "
            "drift, and fixed source-domain multinomial logistic probes. "
            "Figures are PDF only."
        ),
        extra={
            "schema_version": SCHEMA,
            "train_distractor_groups": source_domain,
        },
    )
    print(f"Wrote active representation analysis to {output_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train_distractor_groups",
        type=int,
        choices=(0, 1, 2),
        default=0,
    )
    parser.add_argument(
        "--trace_root",
        default="/tmp/lora_component_representations",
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
    parser.add_argument("--logistic_l2", type=float, default=1e-4)
    parser.add_argument("--logistic_max_iter", type=int, default=300)
    parser.add_argument("--logistic_max_eval", type=int, default=375)
    parser.add_argument("--logistic_history_size", type=int, default=20)
    parser.add_argument("--logistic_tolerance_grad", type=float, default=1e-4)
    parser.add_argument(
        "--logistic_tolerance_change",
        type=float,
        default=1e-9,
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
