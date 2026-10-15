#!/usr/bin/env python3
"""Re-render fine-tuning figures from existing tables with shared styling.

This is intentionally plotting-only: it does not recompute predictions,
bootstrap intervals, tests, representation metrics, or summary tables.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for candidate in (ROOT, ROOT / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from genloss.finetuning_style import LORA_ORANGE, METHOD_COLORS, RAW_GRAY
from scripts.finetuning import analyze_counting_finetuning as baseline
from scripts.finetuning import analyze_distractor_transfer as frozen_transfer
from scripts.finetuning import analyze_lora_2d_train_condition_transfer as transfer_2d
from scripts.finetuning import analyze_lora_component_localization as components
from scripts.finetuning import analyze_lora_component_representations as representations
from scripts.finetuning import analyze_lora_train_condition_transfer as transfer_1d
from scripts.visualization import plot_method_comparison as method_comparison

STYLE_PATH = ROOT / "src/genloss/finetuning_style.py"


def read_rows(path: Path) -> list[dict[str, object]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows: list[dict[str, object]] = list(csv.DictReader(handle))
    for row in rows:
        for key, value in tuple(row.items()):
            if not isinstance(value, str) or not value:
                continue
            try:
                row[key] = float(value) if any(token in value.lower() for token in (".", "e")) else int(value)
            except ValueError:
                pass
    return rows


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_recorded_path(value: str, manifest_path: Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path.resolve()
    return (ROOT / path).resolve()


def refresh_manifest(manifest_path: Path, changed: Iterable[Path]) -> None:
    changed_paths = {path.resolve(): sha256(path.resolve()) for path in changed}
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    for metadata in payload.get("outputs", {}).values():
        if not isinstance(metadata, dict) or "path" not in metadata:
            continue
        output_path = resolve_recorded_path(str(metadata["path"]), manifest_path)
        if output_path in changed_paths:
            metadata["sha256"] = changed_paths[output_path]
    for metadata in payload.get("inputs", {}).values():
        if not isinstance(metadata, dict) or "path" not in metadata:
            continue
        input_path = resolve_recorded_path(str(metadata["path"]), manifest_path)
        if input_path.is_file() and input_path.suffix == ".py":
            metadata["sha256"] = sha256(input_path)
    payload["style_only_refresh"] = {
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "plotting only; numerical tables and statistical analyses unchanged",
        "palette_file": str(STYLE_PATH.relative_to(ROOT)),
        "palette_sha256": sha256(STYLE_PATH),
        "core_mapping": {
            "Raw": RAW_GRAY,
            "LoRA": LORA_ORANGE,
            "Full LoRA": LORA_ORANGE,
        },
        "changed_outputs": {
            str(path.relative_to(ROOT)): digest
            for path, digest in sorted(changed_paths.items(), key=lambda item: str(item[0]))
        },
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def replot_baseline() -> None:
    directory = ROOT / "results/counting_bias/finetuning/comparison"
    rows = read_rows(directory / "comparison_accuracy.csv")
    pdf = directory / "counting_bias__raw_probe_lora_output_finetuning.pdf"
    png = directory / "counting_bias__raw_probe_lora_output_finetuning.png"
    baseline.plot_comparison(rows, pdf, png, bootstrap_samples=20_000)
    refresh_manifest(directory / "run_manifest.json", (pdf, png))

    method_directory = ROOT / "results/counting_bias/finetuning/method_comparison"
    figure_directory = method_directory / "figures"
    method_comparison.build_figure(
        argparse.Namespace(
            comparison_dir=str(method_directory),
            output_dir=str(figure_directory),
            dpi=200,
        )
    )
    refresh_manifest(
        figure_directory / "run_manifest.json",
        (figure_directory / "method_comparison.pdf", figure_directory / "method_comparison.png"),
    )


def replot_frozen_transfer() -> None:
    directory = ROOT / "results/counting_bias/finetuning/distractor_transfer/comparison"
    rows = read_rows(directory / "accuracy_summary.csv")
    transfer_rows = read_rows(directory / "transfer_effects.csv")
    frozen_transfer.plot_accuracy(rows, directory, samples=20_000)
    frozen_transfer.plot_advantage(transfer_rows, directory)
    changed = (
        directory / "frozen_transfer_accuracy.pdf",
        directory / "frozen_transfer_advantage_over_raw.pdf",
    )
    refresh_manifest(directory / "run_manifest.json", changed)


def replot_train_condition_transfer() -> None:
    directory = ROOT / "results/counting_bias/finetuning/lora_train_condition_transfer/comparison"
    rows = read_rows(directory / "accuracy_summary.csv")
    transfer_1d.plot_accuracy(rows, directory, samples=20_000)
    transfer_1d.plot_transfer_matrix(rows, directory)
    transfer_1d.plot_delta(rows, directory)
    changed = (
        directory / "lora_train_condition_transfer_accuracy.pdf",
        directory / "lora_train_condition_transfer_matrix.pdf",
        directory / "lora_train_condition_accuracy_difference.pdf",
    )
    refresh_manifest(directory / "run_manifest.json", changed)

    directory = ROOT / "results/counting_bias/finetuning/lora_0d_1d_2d_train_condition_transfer/comparison"
    rows = read_rows(directory / "accuracy_summary.csv")
    transfer_2d.plot_accuracy(rows, directory, samples=20_000)
    transfer_2d.plot_matrix(rows, directory)
    transfer_2d.plot_delta(rows, directory)
    changed = (
        directory / "lora_0d_1d_2d_train_condition_accuracy.pdf",
        directory / "lora_0d_1d_2d_transfer_matrix.pdf",
        directory / "lora_2d_minus_1d_accuracy_difference.pdf",
    )
    refresh_manifest(directory / "run_manifest.json", changed)


def replot_components() -> None:
    for source_domain in (0, 1, 2):
        directory = ROOT / (
            "results/counting_bias/finetuning/"
            f"lora_{source_domain}d_component_localization/comparison"
        )
        accuracy = pd.read_csv(directory / "accuracy_summary.csv")
        independent = directory / "independent_component_transfer_accuracy.pdf"
        knockout = directory / "full_adapter_family_interventions_accuracy.pdf"
        summary_name = (
            "zero_distractor_sufficiency_and_necessity.pdf"
            if source_domain == 0
            else "source_domain_sufficiency_and_necessity.pdf"
        )
        summary = directory / summary_name
        components.plot_transfer(
            accuracy,
            methods=components.INDEPENDENT_METHODS,
            output_path=independent,
        )
        components.plot_transfer(
            accuracy,
            methods=components.INTERVENTION_METHODS,
            output_path=knockout,
        )
        components.plot_source_domain(
            accuracy,
            summary,
            source_domain=source_domain,
        )
        refresh_manifest(directory / "run_manifest.json", (independent, knockout, summary))


def replot_representation_directory(directory: Path) -> None:
    similarity = pd.read_csv(directory / "representation_similarity_by_layer.csv")
    probes = pd.read_csv(directory / "multinomial_logistic_probe_transfer_by_layer.csv")
    associations = pd.read_csv(directory / "metric_behavior_associations_by_layer.csv")
    changed: list[Path] = []
    for token in representations.TOKENS:
        for metric in ("linear_cka", "normalized_drift"):
            path = directory / f"{token}__{metric}_by_layer.pdf"
            representations.plot_grid(
                similarity,
                token,
                metric,
                path,
                include_raw=False,
            )
            changed.append(path)
        path = directory / f"{token}__multinomial_logistic_probe_transfer.pdf"
        representations.plot_grid(
            probes,
            token,
            "logistic_probe_accuracy",
            path,
            include_raw=True,
        )
        changed.append(path)
        path = directory / f"{token}__metric_behavior_association.pdf"
        representations.plot_associations(associations, token, path)
        changed.append(path)
    refresh_manifest(directory / "run_manifest.json", changed)


def replot_representations() -> None:
    for source_domain in (0, 1, 2):
        replot_representation_directory(
            ROOT
            / (
                "results/counting_bias/finetuning/"
                f"lora_{source_domain}d_component_localization/representation_analysis"
            )
        )
    replot_representation_directory(
        ROOT
        / "results/counting_bias/finetuning/lora_2d_component_localization/"
        "representation_analysis_convergence_sensitivity"
    )


def main() -> None:
    replot_baseline()
    replot_frozen_transfer()
    replot_train_condition_transfer()
    replot_components()
    replot_representations()
    print("Re-rendered fine-tuning figures from existing numerical tables.")


if __name__ == "__main__":
    main()
