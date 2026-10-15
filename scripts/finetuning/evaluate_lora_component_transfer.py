#!/usr/bin/env python3
"""Evaluate one source-trained component LoRA on matched 0D/1D/2D tests."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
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
    LoRAConfig,
    LoRALinear,
    inject_lora,
    load_lora_state_dict,
)
from genloss.manifest import write_manifest

METHOD_VERSION = "source-domain-component-lora-frozen-transfer-v2"
FAMILY_TARGETS = {
    "attention": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "mlp": ("gate_proj", "up_proj", "down_proj"),
}
PREDICTION_FIELDS = [
    "model_id",
    "model_tag",
    "component_family",
    "rank",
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


def validate_component_injection(
    model: torch.nn.Module,
    *,
    family: str,
    config: LoRAConfig,
    injected: list[str],
) -> None:
    expected = set(FAMILY_TARGETS[family])
    observed = {name.rsplit(".", 1)[-1] for name in injected}
    if observed != expected:
        raise ValueError(f"{family}: injected targets {observed}, expected {expected}")
    if set(config.target_modules) != expected:
        raise ValueError(
            f"{family}: adapter target configuration {config.target_modules} "
            f"does not equal {sorted(expected)}"
        )
    forbidden = [
        name
        for name, module in model.named_modules()
        if isinstance(module, LoRALinear)
        and ("visual" in name.lower() or "vision" in name.lower())
    ]
    if forbidden:
        raise ValueError(f"Vision LoRA modules are forbidden: {forbidden[:4]}")
    adapter_names = [
        name for name, module in model.named_modules() if isinstance(module, LoRALinear)
    ]
    if len(adapter_names) != len(injected):
        raise ValueError(
            f"Adapter count mismatch: modules={len(adapter_names)} injected={len(injected)}"
        )


def evaluate(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    source_domain = int(args.train_distractor_groups)
    output_dir = prepare_output_dir(
        Path(args.output_dir).resolve(),
        overwrite=args.overwrite,
    )
    split_path = Path(args.split_file).resolve()
    split = json.loads(split_path.read_text(encoding="utf-8"))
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
        all_examples = load_counting_examples(
            data_dir,
            prompt_name=args.prompt_name,
            label_key=args.label_key,
        )
        examples = split_examples(all_examples, test_ids)
        if [example.sample_id for example in examples] != test_ids:
            raise ValueError(f"Test order mismatch for {data_dir}")
        examples_by_level[level] = examples
        fingerprints[level] = dataset_fingerprint(data_dir)

    import get_activation_counting as gac
    from counting_vlm_backend import normalize_model_tag

    model, processor = gac.load_qwen_model_and_processor(args.model_id)
    device = gac.get_model_device(model)
    model.config.use_cache = True
    model_tag = normalize_model_tag(args.model_id)

    adapter_path = Path(args.lora_adapter).resolve()
    adapter_payload = torch_load(adapter_path)
    config_payload = adapter_payload.get("lora_config", {})
    config = LoRAConfig(
        rank=int(config_payload["rank"]),
        alpha=float(config_payload["alpha"]),
        dropout=float(config_payload["dropout"]),
        target_modules=tuple(config_payload["target_modules"]),
    )
    expected_targets = FAMILY_TARGETS[args.component_family]
    if tuple(config.target_modules) != expected_targets:
        raise ValueError(
            f"{adapter_path}: expected targets {expected_targets}, "
            f"found {config.target_modules}"
        )
    injected = inject_lora(language_model_root(model), config)
    validate_component_injection(
        model,
        family=args.component_family,
        config=config,
        injected=injected,
    )
    load_lora_state_dict(model, adapter_payload["state_dict"])
    model.to(device)
    model.eval()

    method = f"lora_d{source_domain}_{args.component_family}_r{config.rank}"
    all_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for level, data_dir in conditions:
            print(
                f"{model_tag}: evaluating {method} on d={level}",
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
                    "component_family": args.component_family,
                    "rank": config.rank,
                    "train_distractor_groups": source_domain,
                    "test_distractor_groups": level,
                    "dataset": data_dir.name,
                    "method": method,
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
                    "component_family": args.component_family,
                    "rank": config.rank,
                    "train_distractor_groups": source_domain,
                    "test_distractor_groups": level,
                    "dataset": data_dir.name,
                    "method": method,
                    **metrics,
                    "mean_signed_error": (
                        float(np.mean(signed)) if signed else None
                    ),
                    "off_by_one_fraction": float(
                        np.mean([row["off_by_one"] for row in decorated])
                    ),
                }
            )
            write_csv(
                output_dir / f"predictions__test_d{level}.csv",
                decorated,
                PREDICTION_FIELDS,
            )
            print(
                f"{model_tag}: d={level}, accuracy={metrics['accuracy']:.4f}, "
                f"mae={metrics['mae']}, unparsed={metrics['n_unparsed']}",
                flush=True,
            )

    if len(all_rows) != 3 * len(test_ids):
        raise RuntimeError(f"Expected {3 * len(test_ids)} rows, found {len(all_rows)}")
    write_csv(output_dir / "predictions.csv", all_rows, PREDICTION_FIELDS)
    summary_fields = [
        "model_id",
        "model_tag",
        "component_family",
        "rank",
        "train_distractor_groups",
        "test_distractor_groups",
        "dataset",
        "method",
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
        "method_version": METHOD_VERSION,
        "model_id": args.model_id,
        "model_tag": model_tag,
        "component_family": args.component_family,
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
    outputs = {
        "predictions": output_dir / "predictions.csv",
        "summary_csv": output_dir / "summary.csv",
        "summary_json": output_dir / "summary.json",
    }
    for level, _ in conditions:
        outputs[f"predictions_test_d{level}"] = (
            output_dir / f"predictions__test_d{level}.csv"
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
            "protocol": (
                REPO_ROOT
                / "docs/preregistration_amendments/"
                "2026-08-04_one_two_distractor_lora_component_localization.md"
            ),
            "evaluator": Path(__file__).resolve(),
        },
        outputs=outputs,
        notes=(
            f"Component-restricted {source_domain}D-trained LoRA evaluated "
            "unchanged on matched 0D, 1D, and 2D test IDs."
        ),
        extra={"method_version": METHOD_VERSION},
    )
    print(f"Wrote component LoRA transfer artifacts to {output_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", required=True)
    parser.add_argument("--lora_adapter", required=True)
    parser.add_argument("--component_family", choices=sorted(FAMILY_TARGETS), required=True)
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
