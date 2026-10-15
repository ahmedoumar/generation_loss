#!/usr/bin/env python3
"""Evaluate family knockouts in an existing full decoder LoRA adapter.

The same selected checkpoint is evaluated with all LoRA residuals active,
attention-family residuals zeroed, and MLP-family residuals zeroed. No
parameters are retrained, merged, or otherwise modified.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
GENERATION_DIR = SCRIPTS_DIR / "generate_response_and_activation"
for candidate in (str(SRC_DIR), str(SCRIPTS_DIR), str(GENERATION_DIR)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from genloss.artifacts import dataset_fingerprint, fingerprint_id, prepare_output_dir
from genloss.finetuning import (
    greedy_responses,
    load_counting_examples,
    score_responses,
    split_examples,
    summarize_records,
)
from genloss.lora import (
    ATTENTION_TARGET_MODULES,
    DEFAULT_TARGET_MODULES,
    MLP_TARGET_MODULES,
    LoRAConfig,
    LoRALinear,
    inject_lora,
    load_lora_state_dict,
)
from genloss.manifest import write_manifest
from genloss.splits import load_split_file

METHOD_VERSION = "source-domain-full-lora-family-intervention-v2"
KNOCKOUT_SCHEMA_VERSION = "counting-lora-knockout-v1"
FAMILY_TARGETS = {
    "attention": ATTENTION_TARGET_MODULES,
    "mlp": MLP_TARGET_MODULES,
}
EXPECTED_FULL_TARGETS = set(DEFAULT_TARGET_MODULES)
VARIANTS = (
    ("full_lora_reproduced", None),
    ("full_lora_no_attention", "attention"),
    ("full_lora_no_mlp", "mlp"),
)
PREDICTION_FIELDS = [
    "model_id",
    "model_tag",
    "variant",
    "disabled_family",
    "train_distractor_groups",
    "test_distractor_groups",
    "dataset",
    "method",
    "id",
    "true_answer",
    "predicted_answer",
    "correct",
    "abs_error",
    "signed_error",
    "off_by_one",
    "model_response",
    "parse_status",
    "parse_rule",
    "parser_version",
]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def language_model_root(model: torch.nn.Module) -> torch.nn.Module:
    inner = getattr(model, "model", None)
    language_model = getattr(inner, "language_model", None)
    if language_model is None:
        raise ValueError("Expected model.model.language_model on a Qwen3-VL checkpoint.")
    return language_model


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def collect_lora_modules(model: torch.nn.Module) -> dict[str, LoRALinear]:
    modules = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, LoRALinear)
    }
    if not modules:
        raise RuntimeError("No LoRA modules found after adapter injection.")
    return modules


def projection_name(module_name: str) -> str:
    return module_name.rsplit(".", 1)[-1]


def validate_full_decoder_adapter(
    modules: dict[str, LoRALinear],
    configured_targets: set[str],
) -> dict[str, Any]:
    if configured_targets != EXPECTED_FULL_TARGETS:
        raise ValueError(
            "Expected all seven decoder projections, found "
            f"{sorted(configured_targets)}"
        )
    counts: Counter[str] = Counter()
    unexpected: list[str] = []
    for name in modules:
        target = projection_name(name)
        counts[target] += 1
        if "language_model" not in name:
            unexpected.append(name)
        if target not in EXPECTED_FULL_TARGETS:
            unexpected.append(name)
        if any(token in name.lower() for token in ("visual", "vision", "lm_head")):
            unexpected.append(name)
    if unexpected:
        raise RuntimeError(
            "Found non-decoder or unexpected LoRA modules: "
            + ", ".join(sorted(set(unexpected))[:20])
        )
    missing = EXPECTED_FULL_TARGETS - set(counts)
    if missing:
        raise RuntimeError(f"Missing target projections: {sorted(missing)}")
    return {
        "module_count": len(modules),
        "module_count_by_projection": dict(sorted(counts.items())),
        "all_modules_under_language_model": True,
        "vision_lora_module_count": 0,
        "lm_head_lora_module_count": 0,
    }


def set_disabled_family(
    modules: dict[str, LoRALinear],
    original_scalings: dict[str, float],
    disabled_family: str | None,
) -> None:
    disabled_targets = (
        frozenset() if disabled_family is None else set(FAMILY_TARGETS[disabled_family])
    )
    for name, module in modules.items():
        module.scaling = (
            0.0
            if projection_name(name) in disabled_targets
            else original_scalings[name]
        )


def evaluate(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    source_domain = int(args.train_distractor_groups)
    output_dir = prepare_output_dir(
        Path(args.output_dir).resolve(),
        overwrite=args.overwrite,
    )
    split_path = Path(args.split_file).resolve()
    split = load_split_file(split_path)
    test_ids = [str(value) for value in split["test"]]
    if len(test_ids) != 360:
        raise ValueError(f"Expected 360 test IDs, found {len(test_ids)}")

    conditions = [
        (0, Path(args.zero_distractor_dir).resolve()),
        (1, Path(args.one_distractor_dir).resolve()),
        (2, Path(args.two_distractor_dir).resolve()),
    ]
    examples_by_level = {}
    fingerprints = {}
    for level, data_dir in conditions:
        examples = split_examples(
            load_counting_examples(
                data_dir,
                prompt_name=args.prompt_name,
                label_key=args.label_key,
            ),
            test_ids,
        )
        if [example.sample_id for example in examples] != test_ids:
            raise ValueError(f"Test order mismatch for {data_dir}")
        examples_by_level[level] = examples
        fingerprints[level] = dataset_fingerprint(data_dir)

    import get_activation_counting as gac
    from counting_vlm_backend import normalize_model_tag

    if args.model_revision is None:
        model, processor = gac.load_qwen_model_and_processor(args.model_id)
    else:
        model, processor = gac.load_qwen_model_and_processor(
            args.model_id,
            revision=args.model_revision,
        )
    device = gac.get_model_device(model)
    model.config.use_cache = True
    model_tag = normalize_model_tag(args.model_id)

    adapter_path = Path(args.lora_adapter).resolve()
    adapter_payload = torch_load(adapter_path)
    checkpoint_model_id = adapter_payload.get("model_id")
    if checkpoint_model_id is not None and checkpoint_model_id != args.model_id:
        raise ValueError("Adapter and requested base-model IDs differ")
    checkpoint_source = adapter_payload.get("source_domain")
    expected_source = f"d{source_domain}"
    if (
        checkpoint_source is not None
        and checkpoint_source != expected_source
    ):
        raise ValueError("Adapter and requested source domains differ")
    checkpoint_revision = adapter_payload.get("model_revision")
    if (
        args.model_revision is not None
        and checkpoint_revision is not None
        and checkpoint_revision != args.model_revision
    ):
        raise ValueError("Adapter and requested base-model revisions differ")
    config_payload = adapter_payload.get("lora_config", {})
    config = LoRAConfig(
        rank=int(config_payload["rank"]),
        alpha=float(config_payload["alpha"]),
        dropout=float(config_payload["dropout"]),
        target_modules=tuple(config_payload["target_modules"]),
    )
    injected = inject_lora(language_model_root(model), config)
    load_lora_state_dict(model, adapter_payload["state_dict"])
    model.to(device)
    model.eval()

    modules = collect_lora_modules(model)
    scope_audit = validate_full_decoder_adapter(
        modules,
        set(config.target_modules),
    )
    if len(injected) != len(modules):
        raise RuntimeError(
            f"Injection count mismatch: injected={len(injected)}, modules={len(modules)}"
        )
    original_scalings = {
        name: float(module.scaling) for name, module in modules.items()
    }

    all_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for variant, disabled_family in VARIANTS:
            set_disabled_family(modules, original_scalings, disabled_family)
            active_modules = sum(
                int(module.scaling != 0.0) for module in modules.values()
            )
            for level, data_dir in conditions:
                print(
                    f"{model_tag}: evaluating {variant} on d={level}",
                    flush=True,
                )
                responses = greedy_responses(
                    model,
                    processor,
                    examples_by_level[level],
                    build_messages=gac.build_qwen_messages,
                    device=device,
                    batch_size=args.eval_batch_size,
                    max_new_tokens=args.max_new_tokens,
                    prompt_name=args.prompt_name,
                )
                records = score_responses(
                    examples_by_level[level],
                    responses,
                    answer_min=args.answer_min,
                    answer_max=args.answer_max,
                )
                for record in records:
                    predicted = record.get("predicted_answer")
                    truth = record["true_answer"]
                    record["signed_error"] = (
                        int(predicted) - int(truth) if predicted is not None else None
                    )
                    error = record.get("abs_error")
                    record["off_by_one"] = int(error == 1) if error is not None else 0
                metrics = summarize_records(records)
                decorated = [
                    {
                        "model_id": args.model_id,
                        "model_tag": model_tag,
                        "variant": variant,
                        "disabled_family": disabled_family or "none",
                        "train_distractor_groups": source_domain,
                        "test_distractor_groups": level,
                        "dataset": data_dir.name,
                        "method": variant,
                        **record,
                    }
                    for record in records
                ]
                all_rows.extend(decorated)
                signed = [
                    row["signed_error"]
                    for row in decorated
                    if row["signed_error"] is not None
                ]
                summary_rows.append(
                    {
                        "model_id": args.model_id,
                        "model_tag": model_tag,
                        "variant": variant,
                        "disabled_family": disabled_family or "none",
                        "train_distractor_groups": source_domain,
                        "test_distractor_groups": level,
                        "dataset": data_dir.name,
                        "method": variant,
                        "active_lora_module_count": active_modules,
                        **metrics,
                        "mean_signed_error": (
                            float(np.mean(signed)) if signed else None
                        ),
                        "off_by_one_fraction": float(
                            np.mean([row["off_by_one"] for row in decorated])
                        ),
                    }
                )
                print(
                    f"{model_tag}: {variant}, d={level}, "
                    f"accuracy={metrics['accuracy']:.4f}, mae={metrics['mae']}",
                    flush=True,
                )

    set_disabled_family(modules, original_scalings, None)
    if len(all_rows) != len(VARIANTS) * 3 * len(test_ids):
        raise RuntimeError(
            f"Expected {len(VARIANTS) * 3 * len(test_ids)} rows, "
            f"found {len(all_rows)}"
        )
    write_csv(output_dir / "predictions.csv", all_rows, PREDICTION_FIELDS)
    summary_fields = [
        "model_id",
        "model_tag",
        "variant",
        "disabled_family",
        "train_distractor_groups",
        "test_distractor_groups",
        "dataset",
        "method",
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
    write_csv(output_dir / "summary.csv", summary_rows, summary_fields)
    summary = {
        "schema_version": KNOCKOUT_SCHEMA_VERSION,
        "method_version": METHOD_VERSION,
        "model_id": args.model_id,
        "model_tag": model_tag,
        "requested_model_revision": args.model_revision,
        "resolved_model_revision": (
            getattr(model.config, "_commit_hash", None)
            or args.model_revision
            or "unresolved"
        ),
        "train_distractor_groups": source_domain,
        "prompt_name": args.prompt_name,
        "split": "test",
        "seed": args.seed,
        "n_test_per_condition": len(test_ids),
        "eval_batch_size": args.eval_batch_size,
        "max_new_tokens": args.max_new_tokens,
        "selected_epoch": adapter_payload.get("selected_epoch"),
        "lora_config": config.to_dict(),
        "injected_projection_count": len(injected),
        "scope_audit": scope_audit,
        "intervention": (
            "Set LoRALinear.scaling to zero for the disabled family and retain "
            "the checkpoint scaling for every other module."
        ),
        "dataset_fingerprint_ids": {
            str(level): fingerprint_id(fingerprints[level])
            for level, _ in conditions
        },
        "results": summary_rows,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    protocol_path = (
        Path(args.protocol_file).resolve()
        if args.protocol_file
        else REPO_ROOT
        / "docs/preregistration_amendments/"
        "2026-08-04_one_two_distractor_lora_component_localization.md"
    )
    write_manifest(
        output_dir / "run_manifest.json",
        args=args,
        repo_root=REPO_ROOT,
        inputs={
            "split_file": split_path,
            "zero_distractor_metadata": conditions[0][1] / "metadata.jsonl",
            "one_distractor_metadata": conditions[1][1] / "metadata.jsonl",
            "two_distractor_metadata": conditions[2][1] / "metadata.jsonl",
            "lora_adapter": adapter_path,
            "protocol": protocol_path,
            "evaluator": Path(__file__).resolve(),
        },
        outputs={
            "predictions": output_dir / "predictions.csv",
            "summary_csv": output_dir / "summary.csv",
            "summary_json": output_dir / "summary.json",
        },
        notes=(
            f"Family-level LoRA residual knockouts in the existing full "
            f"{source_domain}D adapter; no retraining or parameter mutation."
        ),
        extra={
            "schema_version": KNOCKOUT_SCHEMA_VERSION,
            "method_version": METHOD_VERSION,
            "scope_audit": scope_audit,
        },
    )
    print(f"Wrote full-LoRA intervention artifacts to {output_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", required=True)
    parser.add_argument("--model_revision")
    parser.add_argument("--lora_adapter", required=True)
    parser.add_argument(
        "--train_distractor_groups",
        type=int,
        choices=(0, 1, 2),
        default=0,
    )
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--zero_distractor_dir",
        default="data/color_count_0distractor_1800",
    )
    parser.add_argument(
        "--one_distractor_dir",
        default="data/color_count_1distractor_1800",
    )
    parser.add_argument(
        "--two_distractor_dir",
        default="data/three_color_reference_1800",
    )
    parser.add_argument(
        "--split_file",
        default="data/splits/matched_counting_seed42.json",
    )
    parser.add_argument("--protocol_file")
    parser.add_argument("--prompt_name", default="count_answer")
    parser.add_argument("--label_key", default="count")
    parser.add_argument("--answer_min", type=int, default=1)
    parser.add_argument("--answer_max", type=int, default=20)
    parser.add_argument("--max_new_tokens", type=int, default=24)
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
