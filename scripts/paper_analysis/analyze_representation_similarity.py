#!/usr/bin/env python3
"""Analyze compact paired caches and generate PDF-only research figures."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

# Avoid nested BLAS oversubscription during the many small eigendecompositions.
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "4"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from safetensors import safe_open
from threadpoolctl import threadpool_limits

from genloss.artifacts import sha256_file
from genloss.representation_cache import validate_cache
from genloss.representation_similarity import (
    centered_gram, linear_cka, hsic_corrected_cka, pca_spectrum, svcca, permutation_reference,
)
from genloss.run_artifacts import write_json_atomic

DEFAULT_ROOT = ROOT / "results/canonical_representation_similarity_v1"
STYLES = {
    "full_r16": ("Full LoRA", "#202020", "-"),
    "full_r16_attention_off": ("Full: attention LoRA off", "#9467bd", "--"),
    "full_r16_mlp_off": ("Full: MLP LoRA off", "#d62728", "--"),
    "attention_r16": ("Attention LoRA", "#1f77b4", "-"),
    "mlp_r16": ("MLP LoRA", "#ff7f0e", "-"),
    "attention_parameter_matched": ("Attention, parameter matched", "#17a2a2", "-"),
}
EXT_STYLES = {
    "balanced_mixed": ("Balanced mixed", "#2ca02c", "-"),
    "curriculum_easy_to_hard": ("Easy to hard", "#1f77b4", "-"),
    "curriculum_hard_to_easy": ("Hard to easy", "#d62728", "-"),
}
DOMAIN_LABEL = {"d0": "0 distractor groups", "d1": "1 distractor group", "d2": "2 distractor groups"}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(x) for x in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(clean(row) for row in rows)
    temporary.replace(path)


def check_pair(raw, adapted):
    """Reject pairing/configuration errors even when file checksums are valid."""
    for key in ("model_tag", "domain", "ids", "input_identity", "keys", "shape_per_key", "runtime"):
        if raw[key] != adapted[key]:
            raise ValueError(f"Raw/adapted cache mismatch: {key}")
    if raw["condition"] != "raw":
        raise ValueError("Reference must be an actual raw-model cache")
    if len(set(raw["ids"])) != len(raw["ids"]) or len(raw["ids"]) != raw["shape_per_key"][0]:
        raise ValueError("IDs are duplicated or do not match feature rows")


def gram_and_pca(handle, key, threshold):
    features = handle.get_tensor(key).float().numpy()
    gram = centered_gram(features)
    return gram, pca_spectrum(gram, threshold)


def analyze_model(root, size, study, allow_partial=False):
    tag = f"Qwen3-VL-{size}-Instruct"
    model_root = root / tag
    state = json.loads((model_root/"execution_state.json").read_text())
    if state["status"] != "complete" and not allow_partial:
        raise ValueError(f"{tag}: collection is {state['status']}, not complete")
    index = json.loads((model_root/"cache_index.json").read_text())["caches"]
    if not allow_partial and len(index) != 66:
        raise ValueError(f"{tag}: expected 66 caches")
    protocol = study["protocol"]
    records = {}
    for item in index:
        record = validate_cache(root / item["path"])
        if record["sha256"] != item["sha256"]:
            raise ValueError("Index checksum differs from cache checksum")
        if record["ids"] != study["test_ids"]:
            raise ValueError("Cache test IDs differ from registered split")
        if record["checkpoint"] and record["checkpoint_sha256"] != study["checkpoint_hashes"][record["checkpoint"]]:
            raise ValueError("Checkpoint checksum differs from study manifest")
        pair = (record["condition"], record["domain"])
        if pair in records:
            raise ValueError("Duplicate condition/domain")
        records[pair] = (root/item["path"], record)
    output = root/"analysis"/size
    analysis_identity = digest(dict(index=index, protocol=protocol,
        test_ids=study["test_ids"], analyzer_sha256=sha256_file(Path(__file__)),
        metric_sha256=sha256_file(ROOT/"src/genloss/representation_similarity.py"),
        numpy=np.__version__, scipy=__import__("scipy").__version__, torch=torch.__version__))
    per_model_manifest = output/"manifest.json"
    if per_model_manifest.exists():
        saved = json.loads(per_model_manifest.read_text())
        if saved["identity"] == analysis_identity:
            for name, checksum in saved["outputs"].items():
                if sha256_file(output/name) != checksum:
                    raise ValueError(f"Analysis output checksum mismatch: {output/name}")
            print(f"Reuse validated {size} metric tables", flush=True)
            return pd.read_csv(output/"layerwise.csv", float_precision="round_trip").to_dict("records"), index
    rows, sensitivity, spectra = [], [], []
    for domain in protocol["domains"]:
        raw_path, raw_record = records[("raw", domain)]
        with safe_open(str(raw_path), framework="pt", device="cpu") as handle:
            raw_statistics = {key: gram_and_pca(handle, key, protocol["svcca_variance_target"])
                              for key in raw_record["keys"]}
        rng = np.random.default_rng(protocol["shuffle_seed"])
        permutations = [rng.permutation(len(raw_record["ids"]))
                        for _ in range(protocol["shuffle_repetitions"])]
        for (condition, test_domain), (path, record) in records.items():
            if test_domain != domain:
                continue
            check_pair(raw_record, record)
            started = time.monotonic()
            with safe_open(str(path), framework="pt", device="cpu") as handle:
                for key in record["keys"]:
                    kg, kp = raw_statistics[key]
                    lg, lp = (kg, kp) if condition == "raw" else gram_and_pca(
                        handle, key, protocol["svcca_variance_target"])
                    layer = int(key.split("_")[1]) if key.startswith("block_") else (
                        0 if key == "input" else len(record["keys"])-1)
                    base = dict(model=size, model_tag=tag, condition=condition,
                        group=record["group"], source_domain=record["source_domain"],
                        test_domain=domain, method=record["method"],
                        disabled_family=record["disabled_family"], capture_point=key,
                        layer=layer, n_examples=len(record["ids"]),
                        width=record["shape_per_key"][1])
                    primary = svcca(kp, lp, protocol["svcca_primary_cap"])
                    rho = primary.pop("canonical_correlations")
                    is_defined = kp.numerical_rank > 0 and lp.numerical_rank > 0
                    row = dict(**base, status="defined" if is_defined else "zero_sample_variance",
                        linear_cka=linear_cka(kg, lg),
                        hsic_corrected_cka=hsic_corrected_cka(kg, lg),
                        pca_cap=protocol["svcca_primary_cap"], **primary,
                        **permutation_reference(kg, lg, kp, lp, permutations,
                                                protocol["svcca_primary_cap"]))
                    if condition == "raw" and is_defined:
                        if not np.isclose(row["linear_cka"], 1, atol=1e-10) or not np.isclose(
                                row["svcca_mean"], 1, atol=1e-8):
                            raise ValueError("Nonconstant raw self-control failed")
                    rows.append(row)
                    spectra.append(dict(**base, pca_cap=protocol["svcca_primary_cap"],
                                        canonical_correlations=rho))
                    for cap in protocol["svcca_sensitivity_caps"]:
                        result = svcca(kp, lp, cap)
                        result.pop("canonical_correlations")
                        sensitivity.append(dict(**base, pca_cap=cap, **result))
            print(f"Analyzed {size} {condition} {domain} ({time.monotonic()-started:.1f}s)", flush=True)
    output = root/"analysis"/size
    write_csv(output/"layerwise.csv", rows)
    write_csv(output/"svcca_rank_sensitivity.csv", sensitivity)
    temporary = output/"canonical_correlations.jsonl.tmp"
    with temporary.open("w") as handle:
        for row in spectra:
            handle.write(json.dumps(clean(row), allow_nan=False)+"\n")
    temporary.replace(output/"canonical_correlations.jsonl")
    write_json_atomic(per_model_manifest, dict(identity=analysis_identity,
        outputs={name:sha256_file(output/name) for name in
                 ("layerwise.csv", "svcca_rank_sensitivity.csv", "canonical_correlations.jsonl")}))
    return rows, index


def plot_curves(ax, subset, styles, selector, metric, depth):
    norm_x = depth + 3
    for key, (label, color, linestyle) in styles.items():
        selected = subset[selector(subset) == key]
        blocks = selected[selected.capture_point.str.startswith("block_")].sort_values("layer")
        final = selected[selected.capture_point == "final_norm"]
        if len(blocks):
            ax.plot(blocks.layer, blocks[metric], label=label, color=color,
                    linestyle=linestyle, linewidth=1.5)
        if len(final):
            ax.scatter([norm_x], final[metric], color=color, marker="D", s=16)
    ax.axhline(1, color="0.65", linewidth=.6, linestyle=":")
    ax.axvline(depth+.5, color="0.8", linewidth=.6)
    ticks = sorted(set([1, 7, 14, 21, depth, norm_x] if depth == 28 else [1, 9, 18, 27, depth, norm_x]))
    ax.set_xticks(ticks, [str(t) if t <= depth else "Norm" for t in ticks], fontsize=8)
    ax.set_xlim(.5, norm_x+1.2)
    ax.set_ylim(0, 1.025)
    ax.grid(axis="y", color="0.92", linewidth=.5)
    ax.spines[["top", "right"]].set_visible(False)


def figures(root, rows):
    frame = pd.DataFrame(rows)
    out = root/"analysis/figures"
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "savefig.format": "pdf"})
    metric_labels = {"linear_cka": "Linear CKA", "svcca_mean": "SVCCA (99% variance target, rank cap 64)"}
    for size in frame.model.unique():
        model = frame[frame.model == size]
        depth = model[model.capture_point.str.startswith("block_")].layer.max()
        for metric, label in metric_labels.items():
            fig, axes = plt.subplots(3, 3, figsize=(13.2, 9.5), sharey=True)
            for i, train in enumerate(("d0", "d1", "d2")):
                for j, test in enumerate(("d0", "d1", "d2")):
                    ax = axes[i, j]
                    subset = model[(model.group == "canonical") &
                                   (model.source_domain == train) & (model.test_domain == test)]
                    plot_curves(ax, subset, STYLES, lambda x: x.condition.str.split("/").str[-1], metric, depth)
                    ax.set_title(f"Train: {train} | Test: {test} ({DOMAIN_LABEL[test]})", fontsize=10)
                    if j == 0:
                        ax.set_ylabel("Similarity to raw")
                    if i == 2:
                        ax.set_xlabel("Decoder block; Norm = final RMSNorm")
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, .015))
            fig.suptitle(f"Qwen3-VL-{size}: {label}", fontsize=14)
            fig.text(.5, .945, "360 matched test examples per domain; final prompt token; each condition vs. the same raw model",
                     ha="center", fontsize=9)
            fig.tight_layout(rect=(0, .10, 1, .925), h_pad=1.8)
            path = out/f"{size}_{metric}_canonical.pdf"
            fig.savefig(path, format="pdf")
            plt.close(fig)
            paths.append(path)
            if (model.group == "extension").any():
                fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), sharey=True)
                for ax, test in zip(axes, ("d0", "d1", "d2")):
                    subset = model[(model.group == "extension") & (model.test_domain == test)]
                    plot_curves(ax, subset, EXT_STYLES, lambda x: x.source_domain, metric, depth)
                    ax.set_title("Test: "+DOMAIN_LABEL[test])
                    ax.set_xlabel("Decoder block; Norm = final RMSNorm")
                axes[0].set_ylabel("Similarity to raw")
                handles, labels = axes[0].get_legend_handles_labels()
                fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
                fig.suptitle(f"Qwen3-VL-{size}, training schedules: {label}", fontsize=13)
                fig.tight_layout(rect=(0, .09, 1, .94))
                path = out/f"{size}_{metric}_extension.pdf"
                fig.savefig(path, format="pdf")
                plt.close(fig)
                paths.append(path)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--models", nargs="+", choices=["2B", "8B"], default=["2B", "8B"])
    parser.add_argument("--allow-partial", action="store_true", help="Implementation pilot only; manifest labels incomplete grid")
    args = parser.parse_args()
    torch.set_num_threads(4)
    study = json.loads((args.root/"study.json").read_text())
    started = time.monotonic()
    rows, indexes = [], []
    with threadpool_limits(limits=4):
        for size in args.models:
            model_rows, index = analyze_model(args.root, size, study, args.allow_partial)
            rows.extend(model_rows)
            indexes.extend(index)
    out = args.root/"analysis"
    write_csv(out/"layerwise.csv", rows)
    final = [row for row in rows if row["capture_point"] == "final_norm"]
    write_csv(out/"final_norm_summary.csv", final)
    pdfs = figures(args.root, rows)
    defined = [r for r in rows if r["status"] == "defined" and r["group"] != "raw"]
    manifest = dict(status="partial_grid" if args.allow_partial else "complete",
        models=args.models, cache_count=len(indexes), total_cache_bytes=sum(i["bytes"] for i in indexes),
        comparison_rows=len(rows), adapted_comparison_rows=sum(r["group"] != "raw" for r in rows),
        undefined_rows=sum(r["status"] != "defined" for r in rows),
        primary_variance_target_met_fraction=float(np.mean([r["variance_target_met"] for r in defined])),
        raw_retained_variance_range=[min(r["raw_retained_variance"] for r in defined), max(r["raw_retained_variance"] for r in defined)],
        adapted_retained_variance_range=[min(r["adapted_retained_variance"] for r in defined), max(r["adapted_retained_variance"] for r in defined)],
        max_forced_unit_correlations=max(r["forced_unit_correlations"] for r in rows),
        elapsed_seconds=time.monotonic()-started,
        study_sha256=sha256_file(args.root/"study.json"), cache_index_digest=digest(indexes),
        analysis_code={str(p.relative_to(ROOT)):sha256_file(p) for p in
                       (Path(__file__), ROOT/"src/genloss/representation_similarity.py")},
        versions=dict(numpy=np.__version__, scipy=__import__("scipy").__version__,
                      torch=torch.__version__, matplotlib=matplotlib.__version__),
        figures=[dict(path=str(p.relative_to(args.root)), sha256=sha256_file(p)) for p in pdfs],
        tables={str(p.relative_to(args.root)):sha256_file(p) for p in sorted(out.rglob("*.csv"))},
        limitations=study["protocol"]["interpretation_limits"],
        shuffle_reference="20 deterministic example-pairing permutations; reference interval is not a training uncertainty confidence interval")
    write_json_atomic(out/"manifest.json", clean(manifest))
    print(json.dumps(clean(manifest), indent=2), flush=True)


if __name__ == "__main__":
    main()
