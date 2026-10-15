#!/usr/bin/env python3
"""Paired exact McNemar tests for the canonical transfer and knockout tables.

Transfer family (36 contrasts): for each model, source domain, and target
domain, Full LoRA versus Raw and Full LoRA versus the output head.
Knockout family (108 contrasts): for each cell, the attention-off and MLP-off
Full-LoRA variants versus intact Full LoRA, Raw, and the output head.

Holm correction is applied separately within each family. Examples are paired
by ID within each target domain. Outputs are written with a manifest binding
every input and output by SHA-256.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_canonical_lora_extension import holm_adjusted_pvalues  # noqa: E402
from genloss.stats import mcnemar_exact  # noqa: E402

MODELS = ("Qwen3-VL-2B-Instruct", "Qwen3-VL-8B-Instruct")
DOMAINS = ("d0", "d1", "d2")
KNOCKOUTS = {"attention_off": "full_lora_no_attention", "mlp_off": "full_lora_no_mlp"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path: Path, inputs: dict[str, str]) -> list[dict[str, str]]:
    inputs[str(path.relative_to(REPO_ROOT))] = sha256_file(path)
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_correctness(path: Path, inputs: dict[str, str]) -> dict[str, dict[str, bool]]:
    """Map target domain -> example ID -> correctness for test rows."""
    out: dict[str, dict[str, bool]] = {domain: {} for domain in DOMAINS}
    for row in read_rows(path, inputs):
        if row["split"] == "test":
            out[row["domain"]][row["id"]] = row["correct"] == "1"
    return out


def knockout_correctness(
    path: Path, inputs: dict[str, str]
) -> dict[str, dict[str, dict[str, bool]]]:
    """Map variant -> target domain -> example ID -> correctness."""
    out: dict[str, dict[str, dict[str, bool]]] = {}
    for row in read_rows(path, inputs):
        domain = f"d{row['test_distractor_groups']}"
        out.setdefault(row["variant"], {}).setdefault(domain, {})[row["id"]] = (
            row["correct"] == "1"
        )
    return out


def contrast(
    family: str, model: str, source: str, target: str, name: str,
    a: dict[str, bool], b: dict[str, bool],
) -> dict[str, object]:
    if set(a) != set(b) or len(a) != 360:
        raise SystemExit(f"Unpaired or incomplete contrast: {model} {source} {target} {name}")
    ids = sorted(a)
    correct_a = [a[i] for i in ids]
    correct_b = [b[i] for i in ids]
    return {
        "family": family,
        "model_tag": model,
        "source_domain": source,
        "target_domain": target,
        "contrast": name,
        "n": len(ids),
        "accuracy_a": sum(correct_a) / len(ids),
        "accuracy_b": sum(correct_b) / len(ids),
        "delta_accuracy_pp": 100 * (sum(correct_a) - sum(correct_b)) / len(ids),
        "a_correct_b_wrong": sum(x and not y for x, y in zip(correct_a, correct_b)),
        "a_wrong_b_correct": sum(y and not x for x, y in zip(correct_a, correct_b)),
        "mcnemar_p": mcnemar_exact(correct_a, correct_b),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results_root", default="results/canonical_lora_v1")
    parser.add_argument(
        "--output_dir", default="results/canonical_lora_v1/analysis/paired_tests"
    )
    args = parser.parse_args()
    root = REPO_ROOT / args.results_root
    output_dir = REPO_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    inputs: dict[str, str] = {}
    transfer, knockout = [], []
    for model in MODELS:
        raw = test_correctness(root / model / "raw/seed_42/predictions.csv", inputs)
        for source in DOMAINS:
            full = test_correctness(root / model / source / "full_r16/seed_42/predictions.csv", inputs)
            head = test_correctness(root / model / source / "output_head/seed_42/predictions.csv", inputs)
            knock = knockout_correctness(
                root / model / source / "full_r16_knockouts/seed_42/predictions.csv", inputs
            )
            for target in DOMAINS:
                if knock["full_lora_reproduced"][target] != full[target]:
                    raise SystemExit(f"Reproduced Full LoRA differs: {model} {source} {target}")
                transfer.append(contrast("transfer", model, source, target, "full_minus_raw", full[target], raw[target]))
                transfer.append(contrast("transfer", model, source, target, "full_minus_head", full[target], head[target]))
                for label, variant in KNOCKOUTS.items():
                    k = knock[variant][target]
                    knockout.append(contrast("knockout", model, source, target, f"{label}_minus_full", k, full[target]))
                    knockout.append(contrast("knockout", model, source, target, f"{label}_minus_raw", k, raw[target]))
                    knockout.append(contrast("knockout", model, source, target, f"{label}_minus_head", k, head[target]))

    outputs = {}
    for name, rows, size in (("transfer", transfer, 36), ("knockout", knockout, 108)):
        if len(rows) != size:
            raise SystemExit(f"{name}: expected {size} contrasts, found {len(rows)}")
        for row, value in zip(rows, holm_adjusted_pvalues([r["mcnemar_p"] for r in rows])):
            row[f"mcnemar_p_holm_{size}"] = value
            row["reject_holm_0_05"] = value < 0.05
        path = output_dir / f"{name}_contrasts.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        outputs[str(path.relative_to(REPO_ROOT))] = sha256_file(path)

    manifest = {
        "schema_version": "canonical-lora-paired-tests-v1",
        "producer": "scripts/paper_analysis/analyze_canonical_lora_paired_tests.py",
        "producer_sha256": sha256_file(Path(__file__).resolve()),
        "test": "two-sided exact McNemar on paired per-example test correctness",
        "multiplicity": {"transfer": "Holm over 36", "knockout": "Holm over 108"},
        "inputs": inputs,
        "outputs": outputs,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()
