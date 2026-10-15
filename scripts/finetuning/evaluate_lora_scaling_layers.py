#!/usr/bin/env python3
"""Evaluate graded family scaling and decoder-third interventions.

The evaluator is restricted to the existing canonical d2-trained Full-LoRA
checkpoint. It changes only LoRALinear.scaling at inference time: intermediate
family doses, one-third knockouts on an intact adapter, and one-third
restorations on an otherwise family-off adapter. No retraining occurs.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
GENERATION_DIR = SCRIPTS_DIR / "generate_response_and_activation"
for candidate in (str(REPO_ROOT), str(SRC_DIR), str(SCRIPTS_DIR), str(GENERATION_DIR)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from genloss.artifacts import dataset_fingerprint, fingerprint_id, prepare_output_dir, sha256_file
from genloss.finetuning import (
    greedy_responses,
    load_counting_examples,
    score_responses,
    split_examples,
    summarize_records,
)
from genloss.lora import (
    ATTENTION_TARGET_MODULES,
    MLP_TARGET_MODULES,
    LoRAConfig,
    LoRALinear,
    inject_lora,
    load_lora_state_dict,
)
from genloss.lora_extension import DOMAIN_ORDER, contiguous_layer_thirds
from genloss.manifest import write_manifest
from genloss.splits import load_split_file
from scripts.finetuning.evaluate_full_lora_family_interventions import (
    collect_lora_modules,
    language_model_root,
    projection_name,
    seed_everything,
    torch_load,
    validate_full_decoder_adapter,
)

SCHEMA_VERSION = "canonical-lora-graded-layer-interventions-v1"
LAYER_PATTERN = re.compile(r"(?:^|\.)layers\.(\d+)\.")
FAMILY_TARGETS = {
    "attention": frozenset(ATTENTION_TARGET_MODULES),
    "mlp": frozenset(MLP_TARGET_MODULES),
}


class Variant(NamedTuple):
    name: str
    kind: str
    family: str
    value: float | None
    block: str | None


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field) for field in fields} for row in rows)


def model_spec(protocol: dict[str, Any], model_id: str) -> dict[str, Any]:
    matches = [row for row in protocol["models"] if row["model_id"] == model_id]
    if len(matches) != 1:
        raise ValueError("Requested model is not uniquely registered")
    return matches[0]


def validate_protocol(protocol: dict[str, Any], path: Path) -> None:
    if protocol.get("schema_version") != "canonical-lora-counting-extension-v1":
        raise ValueError("Unexpected extension protocol schema")
    if protocol.get("status") != "locked_before_extension_execution":
        raise ValueError("Extension protocol is not locked")
    parent = REPO_ROOT / protocol["parent_protocol"]["path"]
    if sha256_file(parent) != protocol["parent_protocol"]["sha256"]:
        raise ValueError("Parent protocol hash mismatch")
    split = REPO_ROOT / protocol["split"]["path"]
    if sha256_file(split) != protocol["split"]["sha256"]:
        raise ValueError("Split hash mismatch")
    if not path.is_file():
        raise FileNotFoundError(path)


def variants_from_protocol(protocol: dict[str, Any]) -> tuple[Variant, ...]:
    values = protocol["interventions"]["new_scaling_values_to_evaluate"]
    expected = [0.25, 0.5, 0.75]
    if values != expected:
        raise ValueError(f"Unexpected locked scaling values: {values}")
    variants: list[Variant] = []
    for family in ("attention", "mlp"):
        for value in values:
            token = str(value).replace(".", "p")
            variants.append(Variant(f"{family}_scale_{token}", "scale", family, value, None))
        for block in ("early", "middle", "late"):
            variants.append(
                Variant(f"{family}_{block}_knockout", "block_knockout", family, None, block)
            )
        for block in ("early", "middle", "late"):
            variants.append(
                Variant(f"{family}_{block}_restore", "block_restore", family, None, block)
            )
    if len(variants) != 18 or len({row.name for row in variants}) != 18:
        raise RuntimeError("Intervention variant construction failed")
    return tuple(variants)


def module_layer(name: str) -> int:
    match = LAYER_PATTERN.search(name)
    if match is None:
        raise ValueError(f"Cannot parse decoder layer from {name}")
    return int(match.group(1))


def set_variant(
    modules: dict[str, LoRALinear],
    original_scalings: dict[str, float],
    variant: Variant,
    thirds: dict[str, tuple[int, ...]],
) -> None:
    family_targets = FAMILY_TARGETS[variant.family]
    block_layers = frozenset(thirds[variant.block]) if variant.block else frozenset()
    for name, module in modules.items():
        target = projection_name(name)
        in_family = target in family_targets
        layer = module_layer(name)
        multiplier = 1.0
        if variant.kind == "scale" and in_family:
            multiplier = float(variant.value)
        elif variant.kind == "block_knockout" and in_family and layer in block_layers:
            multiplier = 0.0
        elif variant.kind == "block_restore" and in_family:
            multiplier = 1.0 if layer in block_layers else 0.0
        module.scaling = original_scalings[name] * multiplier


def validate_variant_scalings(
    modules: dict[str, LoRALinear],
    original_scalings: dict[str, float],
    variant: Variant,
    thirds: dict[str, tuple[int, ...]],
) -> dict[str, Any]:
    ratios = {}
    for name, module in modules.items():
        original = original_scalings[name]
        if original == 0:
            raise RuntimeError("Canonical adapter has zero original scaling")
        ratios[name] = float(module.scaling) / original
    target_names = [
        name for name in modules if projection_name(name) in FAMILY_TARGETS[variant.family]
    ]
    other_names = [name for name in modules if name not in target_names]
    if any(ratios[name] != 1.0 for name in other_names):
        raise RuntimeError("Intervention modified the non-target family")
    if variant.kind == "scale":
        expected = {float(variant.value)}
    elif variant.kind == "block_knockout":
        expected = {0.0, 1.0}
    else:
        expected = {0.0, 1.0}
    if set(ratios[name] for name in target_names) != expected:
        raise RuntimeError(f"Unexpected target-family ratios for {variant.name}")
    active = sum(value != 0.0 for value in ratios.values())
    return {
        "active_lora_module_count": active,
        "target_family_module_count": len(target_names),
        "target_family_active_module_count": sum(ratios[name] != 0.0 for name in target_names),
        "mean_target_family_multiplier": float(np.mean([ratios[name] for name in target_names])),
        "block_layers": list(thirds[variant.block]) if variant.block else [],
    }


def evaluate(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    protocol_path = Path(args.protocol_file).resolve()
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    validate_protocol(protocol, protocol_path)
    spec = model_spec(protocol, args.model_id)
    contract = protocol["response_contract"]
    if args.model_revision != spec["revision"]:
        raise ValueError("Model revision differs from locked protocol")
    if args.seed != protocol["training_seed"]:
        raise ValueError("Seed differs from locked protocol")
    for argument, key in (
        ("prompt_name", "prompt_name"),
        ("answer_min", "answer_min"),
        ("answer_max", "answer_max"),
        ("max_new_tokens", "max_new_tokens"),
    ):
        if getattr(args, argument) != contract[key]:
            raise ValueError(f"--{argument} differs from locked response contract")

    expected_adapter = (
        REPO_ROOT
        / "results/canonical_lora_v1"
        / spec["model_tag"]
        / "d2/full_r16/seed_42/selected_checkpoint/lora_adapter.pt"
    ).resolve()
    adapter_path = Path(args.lora_adapter).resolve()
    if adapter_path != expected_adapter:
        raise ValueError(f"Evaluator is restricted to {expected_adapter}")
    output_dir = prepare_output_dir(Path(args.output_dir).resolve(), overwrite=args.overwrite)

    split_path = REPO_ROOT / protocol["split"]["path"]
    split = load_split_file(split_path)
    test_ids = [str(value) for value in split["test"]]
    conditions = []
    examples_by_domain = {}
    fingerprints = {}
    for row in protocol["domains"]:
        domain = row["name"]
        data_dir = REPO_ROOT / row["data_dir"]
        metadata = data_dir / "metadata.jsonl"
        if sha256_file(metadata) != row["metadata_sha256"]:
            raise ValueError(f"Metadata hash mismatch for {domain}")
        examples = split_examples(
            load_counting_examples(
                data_dir,
                prompt_name=contract["prompt_name"],
                label_key=contract["label_key"],
            ),
            test_ids,
        )
        if [example.sample_id for example in examples] != test_ids:
            raise ValueError(f"Test order mismatch for {domain}")
        conditions.append((domain, data_dir))
        examples_by_domain[domain] = examples
        fingerprints[domain] = dataset_fingerprint(data_dir)

    import get_activation_counting as gac
    from counting_vlm_backend import normalize_model_tag

    model, processor = gac.load_qwen_model_and_processor(
        args.model_id, revision=args.model_revision
    )
    device = gac.get_model_device(model)
    model.config.use_cache = True
    adapter = torch_load(adapter_path)
    if adapter.get("model_id") != args.model_id:
        raise ValueError("Adapter model ID mismatch")
    if adapter.get("model_revision") != args.model_revision:
        raise ValueError("Adapter model revision mismatch")
    if adapter.get("source_domain") != "d2":
        raise ValueError("Only a d2-trained adapter is allowed")
    payload = adapter["lora_config"]
    config = LoRAConfig(
        rank=int(payload["rank"]),
        alpha=float(payload["alpha"]),
        dropout=float(payload["dropout"]),
        target_modules=tuple(payload["target_modules"]),
    )
    recipe = protocol["schedule_training"]["lora_recipe"]
    if (
        config.rank != recipe["rank"]
        or config.alpha != recipe["alpha"]
        or config.dropout != recipe["dropout"]
        or set(config.target_modules) != set(ATTENTION_TARGET_MODULES + MLP_TARGET_MODULES)
    ):
        raise ValueError("Adapter configuration differs from locked Full-r16 recipe")

    injected = inject_lora(language_model_root(model), config)
    load_lora_state_dict(model, adapter["state_dict"])
    model.to(device)
    model.eval()
    modules = collect_lora_modules(model)
    scope_audit = validate_full_decoder_adapter(modules, set(config.target_modules))
    if len(injected) != len(modules):
        raise RuntimeError("Injected and collected LoRA module counts differ")
    original_scalings = {name: float(module.scaling) for name, module in modules.items()}
    layers = sorted({module_layer(name) for name in modules})
    if len(layers) != spec["expected_decoder_layers"]:
        raise ValueError("Decoder layer count differs from locked model specification")
    thirds = contiguous_layer_thirds(layers)
    variants = variants_from_protocol(protocol)

    prediction_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for index, variant in enumerate(variants, start=1):
            set_variant(modules, original_scalings, variant, thirds)
            audit = validate_variant_scalings(modules, original_scalings, variant, thirds)
            for domain, data_dir in conditions:
                print(
                    f"{spec['model_tag']} {index}/{len(variants)} "
                    f"{variant.name} on {domain}",
                    flush=True,
                )
                responses = greedy_responses(
                    model,
                    processor,
                    examples_by_domain[domain],
                    build_messages=gac.build_qwen_messages,
                    device=device,
                    batch_size=args.eval_batch_size,
                    max_new_tokens=args.max_new_tokens,
                    prompt_name=args.prompt_name,
                )
                records = score_responses(
                    examples_by_domain[domain],
                    responses,
                    answer_min=args.answer_min,
                    answer_max=args.answer_max,
                )
                metrics = summarize_records(records)
                signed = []
                for record in records:
                    predicted = record.get("predicted_answer")
                    value = (
                        int(predicted) - int(record["true_answer"])
                        if predicted is not None
                        else None
                    )
                    signed.append(value)
                    prediction_rows.append(
                        {
                            "model_id": args.model_id,
                            "model_tag": spec["model_tag"],
                            "source_domain": "d2",
                            "target_domain": domain,
                            "variant": variant.name,
                            "kind": variant.kind,
                            "family": variant.family,
                            "value": variant.value,
                            "block": variant.block,
                            "id": record["id"],
                            "true_answer": record["true_answer"],
                            "predicted_answer": predicted,
                            "correct": record["correct"],
                            "abs_error": record["abs_error"],
                            "signed_error": value,
                            "model_response": record["model_response"],
                            "parse_status": record["parse_status"],
                            "parse_rule": record["parse_rule"],
                            "parser_version": record["parser_version"],
                        }
                    )
                parsed_signed = [value for value in signed if value is not None]
                summary_rows.append(
                    {
                        "model_id": args.model_id,
                        "model_tag": spec["model_tag"],
                        "source_domain": "d2",
                        "target_domain": domain,
                        "variant": variant.name,
                        "kind": variant.kind,
                        "family": variant.family,
                        "value": variant.value,
                        "block": variant.block,
                        **audit,
                        **metrics,
                        "mean_signed_error": (
                            float(np.mean(parsed_signed)) if parsed_signed else None
                        ),
                    }
                )
                print(
                    f"  accuracy={metrics['accuracy']:.4f}, mae={metrics['mae']}",
                    flush=True,
                )

    for name, module in modules.items():
        module.scaling = original_scalings[name]
    expected_rows = len(variants) * len(DOMAIN_ORDER) * len(test_ids)
    if len(prediction_rows) != expected_rows:
        raise RuntimeError(f"Prediction rows {len(prediction_rows)} != {expected_rows}")

    prediction_fields = [
        "model_id",
        "model_tag",
        "source_domain",
        "target_domain",
        "variant",
        "kind",
        "family",
        "value",
        "block",
        "id",
        "true_answer",
        "predicted_answer",
        "correct",
        "abs_error",
        "signed_error",
        "model_response",
        "parse_status",
        "parse_rule",
        "parser_version",
    ]
    summary_fields = [
        "model_id",
        "model_tag",
        "source_domain",
        "target_domain",
        "variant",
        "kind",
        "family",
        "value",
        "block",
        "active_lora_module_count",
        "target_family_module_count",
        "target_family_active_module_count",
        "mean_target_family_multiplier",
        "block_layers",
        "n",
        "n_correct",
        "accuracy",
        "n_parsed",
        "n_unparsed",
        "mae",
        "mean_signed_error",
    ]
    write_csv(output_dir / "predictions.csv", prediction_rows, prediction_fields)
    write_csv(output_dir / "summary.csv", summary_rows, summary_fields)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "model_id": args.model_id,
        "model_tag": normalize_model_tag(args.model_id),
        "requested_model_revision": args.model_revision,
        "resolved_model_revision": getattr(model.config, "_commit_hash", None),
        "source_domain": "d2",
        "seed": args.seed,
        "single_selected_checkpoint": True,
        "retraining": False,
        "lora_config": config.to_dict(),
        "scope_audit": scope_audit,
        "layer_thirds": {key: list(value) for key, value in thirds.items()},
        "variants": [row._asdict() for row in variants],
        "dataset_fingerprint_ids": {
            domain: fingerprint_id(fingerprints[domain]) for domain in DOMAIN_ORDER
        },
        "results": summary_rows,
        "interpretation_limit": protocol["interventions"]["interpretation"],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    write_manifest(
        output_dir / "manifest.json",
        args=args,
        repo_root=REPO_ROOT,
        inputs={
            "protocol": protocol_path,
            "split": split_path,
            "adapter": adapter_path,
            "evaluator": Path(__file__).resolve(),
            **{
                f"{domain}_metadata": data_dir / "metadata.jsonl"
                for domain, data_dir in conditions
            },
        },
        outputs={
            "predictions": output_dir / "predictions.csv",
            "summary_csv": output_dir / "summary.csv",
            "summary_json": output_dir / "summary.json",
        },
        notes=(
            "Post-hoc within-checkpoint graded and decoder-third interventions "
            "on the existing canonical d2-trained Full-LoRA adapter; no retraining."
        ),
        extra={
            "schema_version": SCHEMA_VERSION,
            "single_training_seed": True,
            "scope_audit": scope_audit,
            "layer_thirds": {key: list(value) for key, value in thirds.items()},
        },
    )
    print(f"Wrote validated intervention artifacts to {output_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol_file", required=True)
    parser.add_argument("--model_id", required=True)
    parser.add_argument("--model_revision", required=True)
    parser.add_argument("--lora_adapter", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--prompt_name", default="count_answer")
    parser.add_argument("--answer_min", type=int, default=1)
    parser.add_argument("--answer_max", type=int, default=20)
    parser.add_argument("--max_new_tokens", type=int, default=24)
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
