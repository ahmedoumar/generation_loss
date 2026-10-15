#!/usr/bin/env python3
"""Train fixed-budget multi-domain Full-LoRA schedules.

This is an isolated post-hoc extension of the immutable canonical-v1 matrix.
The three arms consume the exact same selected-example multiset and optimizer
budget; only presentation order differs. Checkpoint selection uses d2
validation generation accuracy only, and all target tests are decoded once
after selection.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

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
    SUPERVISION_VERSION,
    build_supervised_batch,
    load_counting_examples,
    move_to_device,
    split_examples,
)
from genloss.lora import (
    LoRAConfig,
    audit_injected_scope,
    audit_trainable_parameters,
    count_trainable_parameters,
    freeze_base_model,
    inject_lora,
    load_lora_state_dict,
    lora_parameters,
    lora_state_dict,
    target_modules_for_scope,
)
from genloss.lora_extension import (
    DOMAIN_ORDER,
    SCHEDULE_NAMES,
    build_presentation_schedule,
    schedule_sha256,
    select_count_balanced_examples,
    selection_sha256,
)
from genloss.manifest import write_manifest
from genloss.run_artifacts import write_json_atomic, write_jsonl_atomic
from genloss.splits import load_split_file
from scripts.finetuning import train_lora_counting as canonical

SCHEMA_VERSION = "canonical-lora-schedule-extension-v1"


def load_protocol(path: Path) -> dict[str, Any]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("schema_version") != "canonical-lora-counting-extension-v1":
        raise ValueError("Unexpected extension protocol schema")
    if protocol.get("status") != "locked_before_extension_execution":
        raise ValueError("Extension protocol is not locked")
    return protocol


def validate_protocol_files(protocol: dict[str, Any], protocol_path: Path) -> None:
    parent = REPO_ROOT / protocol["parent_protocol"]["path"]
    if sha256_file(parent) != protocol["parent_protocol"]["sha256"]:
        raise ValueError("Parent protocol hash mismatch")
    split = REPO_ROOT / protocol["split"]["path"]
    if sha256_file(split) != protocol["split"]["sha256"]:
        raise ValueError("Split hash mismatch")
    for domain in protocol["domains"]:
        metadata = REPO_ROOT / domain["data_dir"] / "metadata.jsonl"
        if sha256_file(metadata) != domain["metadata_sha256"]:
            raise ValueError(f"Metadata hash mismatch for {domain['name']}")
    if not protocol_path.is_file():
        raise FileNotFoundError(protocol_path)


def model_spec(protocol: dict[str, Any], model_id: str) -> dict[str, Any]:
    matches = [model for model in protocol["models"] if model["model_id"] == model_id]
    if len(matches) != 1:
        raise ValueError(f"Model {model_id!r} is not uniquely registered")
    return matches[0]


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in fieldnames} for row in rows)


def validate_completed_output(output_dir: Path, *, schedule_name: str) -> dict[str, int]:
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    if summary.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Schedule summary schema mismatch")
    if summary.get("schedule_name") != schedule_name:
        raise ValueError("Schedule name mismatch")
    checkpoint = output_dir / "selected_checkpoint" / "lora_adapter.pt"
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise ValueError("Selected checkpoint is missing")
    with (output_dir / "predictions.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    expected = {
        ("d2", "val"): 360,
        ("d0", "test"): 360,
        ("d1", "test"): 360,
        ("d2", "test"): 360,
    }
    observed = Counter((row["domain"], row["split"]) for row in rows)
    if observed != expected:
        raise ValueError(f"Prediction cells differ: {observed} != {expected}")
    keys = [(row["domain"], row["split"], row["id"]) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Prediction keys are not unique")
    return {"n_predictions": len(rows), "n_cells": len(observed)}


def train(args: argparse.Namespace) -> None:
    canonical.seed_everything(args.seed)
    protocol_path = Path(args.protocol_file).resolve()
    protocol = load_protocol(protocol_path)
    validate_protocol_files(protocol, protocol_path)
    spec = model_spec(protocol, args.model_id)
    if args.model_revision != spec["revision"]:
        raise ValueError("Requested revision differs from locked protocol")
    if args.seed != protocol["training_seed"]:
        raise ValueError("Requested seed differs from locked protocol")
    schedule_spec = protocol["schedule_training"]
    if args.schedule_name not in schedule_spec["new_arms"]:
        raise ValueError("Schedule is not registered in the extension protocol")
    recipe = schedule_spec["lora_recipe"]
    locked_args = {
        "batch_size": "batch_size",
        "grad_accum_steps": "gradient_accumulation_steps",
        "learning_rate": "learning_rate",
        "weight_decay": "weight_decay",
        "max_grad_norm": "maximum_gradient_norm",
        "lora_rank": "rank",
        "lora_alpha": "alpha",
        "lora_dropout": "dropout",
    }
    for argument, protocol_key in locked_args.items():
        if getattr(args, argument) != recipe[protocol_key]:
            raise ValueError(
                f"--{argument}={getattr(args, argument)!r} differs from locked "
                f"value {recipe[protocol_key]!r}"
            )
    if args.presentations_per_checkpoint != schedule_spec["presentations"][
        "presentations_per_macro_checkpoint"
    ]:
        raise ValueError("Checkpoint interval differs from locked protocol")
    response_contract = protocol["response_contract"]
    for argument, protocol_key in (
        ("prompt_name", "prompt_name"),
        ("answer_min", "answer_min"),
        ("answer_max", "answer_max"),
        ("max_new_tokens", "max_new_tokens"),
    ):
        if getattr(args, argument) != response_contract[protocol_key]:
            raise ValueError(f"--{argument} differs from locked response contract")

    output_dir = prepare_output_dir(Path(args.output_dir).resolve(), overwrite=args.overwrite)
    split_path = REPO_ROOT / protocol["split"]["path"]
    split = load_split_file(split_path)
    domains = {
        domain["name"]: REPO_ROOT / domain["data_dir"]
        for domain in protocol["domains"]
    }
    examples_by_domain = {
        domain: load_counting_examples(
            data_dir,
            prompt_name=protocol["response_contract"]["prompt_name"],
            label_key=protocol["response_contract"]["label_key"],
        )
        for domain, data_dir in domains.items()
    }
    selection = select_count_balanced_examples(
        examples_by_domain,
        split["train"],
        per_count=schedule_spec["selection"]["examples_per_count_per_domain"],
        seed=args.seed,
    )
    observed_selection_sha = selection_sha256(selection)
    expected_selection_sha = schedule_spec["selection"]["selected_ids_sha256"]
    if observed_selection_sha != expected_selection_sha:
        raise ValueError("Selected-example hash mismatch")
    schedule = build_presentation_schedule(
        selection,
        schedule_name=args.schedule_name,
        repeats=schedule_spec["presentations"]["repeats_per_selected_example"],
        seed=args.seed,
    )
    observed_schedule_sha = schedule_sha256(schedule)
    expected_schedule_sha = schedule_spec["presentations"]["schedule_sha256"][args.schedule_name]
    if observed_schedule_sha != expected_schedule_sha:
        raise ValueError("Presentation-schedule hash mismatch")
    if len(schedule) != schedule_spec["presentations"]["total"]:
        raise ValueError("Presentation count mismatch")

    schedule_rows = [
        {
            "presentation_index": index,
            "macro_checkpoint": index // args.presentations_per_checkpoint + 1,
            "domain": tagged.domain,
            "id": tagged.example.sample_id,
            "target_count": tagged.example.target_count,
            "repeat": tagged.repeat,
        }
        for index, tagged in enumerate(schedule)
    ]
    write_csv(
        output_dir / "training_schedule.csv",
        schedule_rows,
        ["presentation_index", "macro_checkpoint", "domain", "id", "target_count", "repeat"],
    )

    val_d2 = split_examples(examples_by_domain["d2"], split["val"])
    tests = {
        domain: split_examples(examples_by_domain[domain], split["test"])
        for domain in DOMAIN_ORDER
    }

    import get_activation_counting as gac
    from counting_vlm_backend import normalize_model_tag

    model, processor = gac.load_qwen_model_and_processor(
        args.model_id,
        revision=args.model_revision,
    )
    device = gac.get_model_device(model)
    model.config.use_cache = False
    targets = target_modules_for_scope("full")
    lora_config = LoRAConfig(
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
        target_modules=targets,
    )
    injected = inject_lora(canonical.language_model_root(model), lora_config)
    scope_audit = audit_injected_scope(injected, targets)
    freeze_base_model(model)
    trainable_audit = audit_trainable_parameters(model)
    model.to(device)
    trainable = count_trainable_parameters(model)
    if trainable != spec["expected_full_r16_parameters"]:
        raise ValueError(
            f"Trainable parameters {trainable} != {spec['expected_full_r16_parameters']}"
        )
    if trainable != trainable_audit["trainable_parameter_count"]:
        raise RuntimeError("Trainable-parameter audits disagree")
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"{spec['model_tag']} {args.schedule_name}: injected={len(injected)}, "
        f"trainable={trainable:,}, presentations={len(schedule)}",
        flush=True,
    )

    parameters = lora_parameters(model)
    optimizer = torch.optim.AdamW(
        parameters,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999),
    )
    expected_steps = recipe["optimizer_steps"]
    computed_steps = (
        len(schedule) + args.batch_size * args.grad_accum_steps - 1
    ) // (args.batch_size * args.grad_accum_steps)
    if computed_steps != expected_steps:
        raise ValueError(f"Optimizer steps {computed_steps} != {expected_steps}")
    warmup_steps = schedule_spec["lora_recipe"]["warmup_steps"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (
            (step + 1) / warmup_steps
            if step < warmup_steps
            else 0.5
            * (
                1.0
                + float(
                    np.cos(
                        np.pi
                        * (step - warmup_steps)
                        / max(1, expected_steps - warmup_steps)
                    )
                )
            )
        ),
    )

    _, baseline_summary = canonical.evaluate_split(
        model,
        processor,
        val_d2,
        build_messages=gac.build_qwen_messages,
        device=device,
        args=args,
    )
    print(
        f"checkpoint 0 (identity): d2_val_accuracy={baseline_summary['accuracy']:.4f}",
        flush=True,
    )
    best_accuracy = baseline_summary["accuracy"]
    best_checkpoint = 0
    best_state = lora_state_dict(model)
    metric_events: list[dict[str, Any]] = [
        {
            "event": "run",
            "status": "started",
            "seed": args.seed,
            "schedule_name": args.schedule_name,
            "selection_sha256": observed_selection_sha,
            "schedule_sha256": observed_schedule_sha,
        },
        {
            "event": "validation",
            "macro_checkpoint": 0,
            "step": 0,
            "domain": "d2",
            **baseline_summary,
            "became_best": True,
        },
    ]
    checkpoint_rows: list[dict[str, Any]] = [
        {
            "macro_checkpoint": 0,
            "train_loss": "",
            "d2_val_accuracy": baseline_summary["accuracy"],
            "d2_val_mae": baseline_summary["mae"],
            "d2_val_n_unparsed": baseline_summary["n_unparsed"],
            "learning_rate": args.learning_rate,
            "seconds": 0.0,
        }
    ]

    optimizer.zero_grad(set_to_none=True)
    optimizer_step = 0
    examples_seen = 0
    tokens_seen = 0
    micro_index = 0
    accumulated_tokens = 0
    accumulated_loss = 0.0
    accumulated_examples = 0
    accumulated_domains: Counter[str] = Counter()
    checkpoint_loss = 0.0
    checkpoint_tokens = 0
    checkpoint_started = time.time()
    n_checkpoints = len(schedule) // args.presentations_per_checkpoint
    if len(schedule) % args.presentations_per_checkpoint:
        raise ValueError("Schedule is not divisible by checkpoint interval")

    model.train()
    for start in range(0, len(schedule), args.batch_size):
        tagged_chunk = schedule[start : start + args.batch_size]
        chunk = [tagged.example for tagged in tagged_chunk]
        batch, _, _ = build_supervised_batch(
            processor,
            chunk,
            build_messages=gac.build_qwen_messages,
            prompt_name=args.prompt_name,
        )
        batch = move_to_device(batch, device)
        outputs = model(**batch)
        n_tokens = int((batch["labels"] != -100).sum())
        (outputs.loss * n_tokens).backward()
        loss_sum = float(outputs.loss.detach()) * n_tokens
        accumulated_loss += loss_sum
        accumulated_tokens += n_tokens
        accumulated_examples += len(chunk)
        accumulated_domains.update(tag.domain for tag in tagged_chunk)
        checkpoint_loss += loss_sum
        checkpoint_tokens += n_tokens
        micro_index += 1
        should_step = (
            micro_index % args.grad_accum_steps == 0
            or start + args.batch_size >= len(schedule)
        )
        if should_step:
            canonical.normalize_accumulated_gradients(parameters, accumulated_tokens)
            gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, args.max_grad_norm)
            learning_rate = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_step += 1
            examples_seen += accumulated_examples
            tokens_seen += accumulated_tokens
            metric_events.append(
                {
                    "event": "train_step",
                    "step": optimizer_step,
                    "examples_seen": examples_seen,
                    "supervised_tokens_seen": tokens_seen,
                    "examples_in_step": accumulated_examples,
                    "supervised_tokens_in_step": accumulated_tokens,
                    "domains_in_step": dict(accumulated_domains),
                    "loss": accumulated_loss / accumulated_tokens,
                    "learning_rate": learning_rate,
                    "gradient_norm_before_clipping": float(gradient_norm),
                }
            )
            accumulated_tokens = 0
            accumulated_loss = 0.0
            accumulated_examples = 0
            accumulated_domains.clear()

        completed = start + len(tagged_chunk)
        if completed % args.presentations_per_checkpoint == 0:
            macro = completed // args.presentations_per_checkpoint
            model.config.use_cache = True
            _, val_summary = canonical.evaluate_split(
                model,
                processor,
                val_d2,
                build_messages=gac.build_qwen_messages,
                device=device,
                args=args,
            )
            model.config.use_cache = False
            model.train()
            elapsed = time.time() - checkpoint_started
            train_loss = checkpoint_loss / checkpoint_tokens
            became_best = val_summary["accuracy"] > best_accuracy
            if became_best:
                best_accuracy = val_summary["accuracy"]
                best_checkpoint = macro
                best_state = lora_state_dict(model)
            print(
                f"checkpoint {macro}/{n_checkpoints}: loss={train_loss:.4f}, "
                f"d2_val_accuracy={val_summary['accuracy']:.4f}, "
                f"best={best_checkpoint} ({elapsed:.0f}s)",
                flush=True,
            )
            checkpoint_rows.append(
                {
                    "macro_checkpoint": macro,
                    "train_loss": train_loss,
                    "d2_val_accuracy": val_summary["accuracy"],
                    "d2_val_mae": val_summary["mae"],
                    "d2_val_n_unparsed": val_summary["n_unparsed"],
                    "learning_rate": scheduler.get_last_lr()[0],
                    "seconds": elapsed,
                }
            )
            metric_events.append(
                {
                    "event": "validation",
                    "macro_checkpoint": macro,
                    "step": optimizer_step,
                    "domain": "d2",
                    **val_summary,
                    "became_best": became_best,
                }
            )
            checkpoint_loss = 0.0
            checkpoint_tokens = 0
            checkpoint_started = time.time()

    if optimizer_step != expected_steps:
        raise RuntimeError(f"Finished with {optimizer_step} steps, expected {expected_steps}")
    print(
        f"Selected checkpoint {best_checkpoint} with d2 val accuracy {best_accuracy:.4f}",
        flush=True,
    )
    load_lora_state_dict(model, best_state)
    model.config.use_cache = True

    val_records, val_summary = canonical.evaluate_split(
        model,
        processor,
        val_d2,
        build_messages=gac.build_qwen_messages,
        device=device,
        args=args,
    )
    predictions = canonical.decorate_predictions(val_records, domain="d2", split="val")
    test_summaries: dict[str, dict[str, Any]] = {}
    fingerprints: dict[str, dict[str, Any]] = {}
    for domain in DOMAIN_ORDER:
        records, summary = canonical.evaluate_split(
            model,
            processor,
            tests[domain],
            build_messages=gac.build_qwen_messages,
            device=device,
            args=args,
        )
        predictions.extend(canonical.decorate_predictions(records, domain=domain, split="test"))
        test_summaries[domain] = summary
        fingerprints[domain] = dataset_fingerprint(domains[domain])
        print(
            f"TEST {domain}: accuracy={summary['accuracy']:.4f}, "
            f"mae={summary['mae']}, unparsed={summary['n_unparsed']}",
            flush=True,
        )

    model_tag = normalize_model_tag(args.model_id)
    resolved_revision = getattr(model.config, "_commit_hash", None) or args.model_revision
    summary = {
        "schema_version": SCHEMA_VERSION,
        "extension_protocol": str(protocol_path),
        "model_id": args.model_id,
        "model_tag": model_tag,
        "requested_model_revision": args.model_revision,
        "resolved_model_revision": resolved_revision,
        "schedule_name": args.schedule_name,
        "seed": args.seed,
        "single_training_seed": True,
        "prompt_name": args.prompt_name,
        "supervision_version": SUPERVISION_VERSION,
        "lora": lora_config.to_dict(),
        "scope_audit": scope_audit,
        "trainable_parameters": trainable,
        "total_parameters": total_parameters,
        "selection_sha256": observed_selection_sha,
        "schedule_sha256": observed_schedule_sha,
        "selected_unique_examples_per_domain": {
            domain: len(selection[domain]) for domain in DOMAIN_ORDER
        },
        "presentations_per_domain": {
            domain: sum(tag.domain == domain for tag in schedule)
            for domain in DOMAIN_ORDER
        },
        "total_presentations": len(schedule),
        "optimizer_steps": optimizer_step,
        "selected_macro_checkpoint": best_checkpoint,
        "selected_d2_val_accuracy": best_accuracy,
        "checkpoint_selection": schedule_spec["checkpoint_selection"],
        "val_d2": val_summary,
        "test_domains": test_summaries,
        "dataset_fingerprint_ids": {
            domain: fingerprint_id(fingerprints[domain]) for domain in DOMAIN_ORDER
        },
        "inference_limits": protocol["inference_limits"],
    }
    write_json_atomic(output_dir / "summary.json", summary)
    metric_events.append(
        {
            "event": "run",
            "status": "completed",
            "optimizer_steps": optimizer_step,
            "examples_seen": examples_seen,
            "supervised_tokens_seen": tokens_seen,
            "selected_macro_checkpoint": best_checkpoint,
            "selected_d2_val_accuracy": best_accuracy,
        }
    )
    write_jsonl_atomic(output_dir / "metrics.jsonl", metric_events)
    write_csv(
        output_dir / "checkpoint_log.csv",
        checkpoint_rows,
        [
            "macro_checkpoint",
            "train_loss",
            "d2_val_accuracy",
            "d2_val_mae",
            "d2_val_n_unparsed",
            "learning_rate",
            "seconds",
        ],
    )
    prediction_fields = [
        "domain",
        "split",
        "id",
        "true_answer",
        "predicted_answer",
        "correct",
        "abs_error",
        "model_response",
        "parse_status",
        "parse_rule",
        "parser_version",
    ]
    write_csv(output_dir / "predictions.csv", predictions, prediction_fields)
    checkpoint_dir = output_dir / "selected_checkpoint"
    checkpoint_dir.mkdir()
    checkpoint_path = checkpoint_dir / "lora_adapter.pt"
    torch.save(
        {
            "lora_config": lora_config.to_dict(),
            "state_dict": best_state,
            "selected_macro_checkpoint": best_checkpoint,
            "model_id": args.model_id,
            "model_revision": resolved_revision,
            "source_domain": args.schedule_name,
            "selection_sha256": observed_selection_sha,
            "schedule_sha256": observed_schedule_sha,
        },
        checkpoint_path,
    )
    (output_dir / "lora_adapter.pt").symlink_to(
        Path("selected_checkpoint") / "lora_adapter.pt"
    )
    inputs = {
        "protocol": protocol_path,
        "parent_protocol": REPO_ROOT / protocol["parent_protocol"]["path"],
        "split": split_path,
        "trainer": Path(__file__).resolve(),
        "extension_module": SRC_DIR / "genloss" / "lora_extension.py",
        "lora_module": SRC_DIR / "genloss" / "lora.py",
    }
    for domain in protocol["domains"]:
        inputs[f"{domain['name']}_metadata"] = REPO_ROOT / domain["data_dir"] / "metadata.jsonl"
    write_manifest(
        output_dir / "manifest.json",
        args=args,
        repo_root=REPO_ROOT,
        inputs=inputs,
        outputs={
            "summary": output_dir / "summary.json",
            "metrics": output_dir / "metrics.jsonl",
            "predictions": output_dir / "predictions.csv",
            "checkpoint_log": output_dir / "checkpoint_log.csv",
            "training_schedule": output_dir / "training_schedule.csv",
            "selected_checkpoint": checkpoint_dir,
        },
        notes=(
            "Post-hoc fixed-budget Full-LoRA schedule extension. The selected-example "
            "multiset and optimizer budget are identical across new arms; d2 validation "
            "alone selects the checkpoint."
        ),
        extra={
            "schema_version": SCHEMA_VERSION,
            "selection_sha256": observed_selection_sha,
            "schedule_sha256": observed_schedule_sha,
            "single_training_seed": True,
        },
    )
    validation = validate_completed_output(output_dir, schedule_name=args.schedule_name)
    print(f"Wrote validated schedule run to {output_dir}: {validation}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol_file", required=True)
    parser.add_argument("--model_id", required=True)
    parser.add_argument("--model_revision", required=True)
    parser.add_argument("--schedule_name", choices=SCHEDULE_NAMES, required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt_name", default="count_answer")
    parser.add_argument("--answer_min", type=int, default=1)
    parser.add_argument("--answer_max", type=int, default=20)
    parser.add_argument("--max_new_tokens", type=int, default=24)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum_steps", type=int, default=2)
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--presentations_per_checkpoint", type=int, default=1080)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=float, default=32.0)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())

