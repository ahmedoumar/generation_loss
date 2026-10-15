#!/usr/bin/env python3
"""Fine-tune a counting VLM with LoRA adapters on the frozen decoder.

Low-rank adapters are injected into the language-model projections; the vision
tower, the embeddings, and the output layer stay frozen. Supervision is the
teacher-forced bare-integer answer plus one end-of-turn token, matching the
canonical response contract, so the fine-tuned model is scored on exactly the
estimand that raw generated accuracy reports.

Epoch selection uses greedy validation accuracy only; the held-out test split is
decoded once, with the selected adapter.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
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

from genloss.artifacts import (
    dataset_fingerprint,
    fingerprint_id,
    prepare_output_dir,
    sha256_file,
)
from genloss.finetuning import (
    SUPERVISION_VERSION,
    build_supervised_batch,
    greedy_responses,
    load_counting_examples,
    move_to_device,
    score_responses,
    split_examples,
    summarize_records,
)
from genloss.lora import (
    DEFAULT_TARGET_MODULES,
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
from genloss.manifest import write_manifest
from genloss.run_artifacts import (
    RUN_SCHEMA_VERSION,
    validate_canonical_run,
    write_json_atomic,
    write_jsonl_atomic,
)
from genloss.splits import load_split_file


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def language_model_root(model: torch.nn.Module) -> torch.nn.Module:
    """Return the decoder stack that adapters are injected into."""

    inner = getattr(model, "model", None)
    language_model = getattr(inner, "language_model", None)
    if language_model is None:
        raise ValueError(
            "Expected a Qwen3-VL-style model exposing model.model.language_model."
        )
    return language_model


def resolve_lora_targets(args: argparse.Namespace) -> tuple[str, ...]:
    """Resolve a named canonical scope while retaining the legacy explicit-list API."""

    explicit = tuple(args.lora_target_modules or ())
    if args.lora_scope is None:
        return explicit or DEFAULT_TARGET_MODULES
    expected = target_modules_for_scope(args.lora_scope)
    if explicit and explicit != expected:
        raise ValueError(
            f"Explicit targets {explicit} conflict with scope {args.lora_scope!r}: {expected}"
        )
    return expected


def parse_eval_domains(values: list[str]) -> dict[str, Path]:
    """Parse repeatable NAME=DATA_DIR test-domain specifications."""

    domains: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected --eval_domain NAME=DATA_DIR, got {value!r}")
        name, raw_path = value.split("=", 1)
        if not name or name in domains:
            raise ValueError(f"Duplicate or empty evaluation domain: {name!r}")
        domains[name] = Path(raw_path).resolve()
    return domains


def decorate_predictions(
    rows: list[dict[str, Any]],
    *,
    domain: str,
    split: str,
) -> list[dict[str, Any]]:
    return [{"domain": domain, "split": split, **row} for row in rows]


def normalize_accumulated_gradients(
    parameters: list[torch.nn.Parameter], supervised_tokens: int
) -> None:
    """Convert summed token losses into one exact token-mean gradient."""

    if supervised_tokens <= 0:
        raise ValueError("An optimizer step must contain supervised tokens")
    for parameter in parameters:
        if parameter.grad is not None:
            parameter.grad.div_(supervised_tokens)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def evaluate_split(model, processor, examples, *, build_messages, device, args) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    responses = greedy_responses(
        model,
        processor,
        examples,
        build_messages=build_messages,
        device=device,
        batch_size=args.eval_batch_size,
        max_new_tokens=args.max_new_tokens,
        prompt_name=args.prompt_name,
    )
    records = score_responses(
        examples,
        responses,
        answer_min=args.answer_min,
        answer_max=args.answer_max,
    )
    return records, summarize_records(records)


def train(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    data_dir = Path(args.data_dir).resolve()
    output_dir = prepare_output_dir(Path(args.output_dir).resolve(), overwrite=args.overwrite)

    import get_activation_counting as gac
    from counting_vlm_backend import normalize_model_tag

    split_path = Path(args.split_file).resolve()
    split = load_split_file(split_path)
    examples = load_counting_examples(
        data_dir,
        prompt_name=args.prompt_name,
        label_key=args.label_key,
    )
    train_examples = split_examples(examples, split["train"])
    val_examples = split_examples(examples, split["val"])
    test_examples = split_examples(examples, split["test"])
    source_domain = args.source_domain or data_dir.name
    evaluation_domains = parse_eval_domains(args.eval_domain)
    if evaluation_domains:
        if source_domain not in evaluation_domains:
            raise ValueError(f"Evaluation domains do not include source {source_domain!r}")
        if evaluation_domains[source_domain] != data_dir:
            raise ValueError(
                f"Source-domain path mismatch: {evaluation_domains[source_domain]} != {data_dir}"
            )
    else:
        evaluation_domains = {source_domain: data_dir}
    print(
        f"Loaded {len(train_examples)} train / {len(val_examples)} val / "
        f"{len(test_examples)} test examples from {data_dir}"
    )

    if args.model_revision is None:
        model, processor = gac.load_qwen_model_and_processor(args.model_id)
    else:
        model, processor = gac.load_qwen_model_and_processor(
            args.model_id,
            revision=args.model_revision,
        )
    device = gac.get_model_device(model)
    model.config.use_cache = False

    target_modules = resolve_lora_targets(args)
    lora_config = LoRAConfig(
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
        target_modules=target_modules,
    )
    injected = inject_lora(language_model_root(model), lora_config)
    scope_audit = audit_injected_scope(injected, target_modules)
    freeze_base_model(model)
    trainable_audit = audit_trainable_parameters(model)
    model.to(device)
    trainable = count_trainable_parameters(model)
    if trainable != trainable_audit["trainable_parameter_count"]:
        raise RuntimeError("Trainable-parameter audit disagrees with direct count")
    if (
        args.expected_trainable_parameters is not None
        and trainable != args.expected_trainable_parameters
    ):
        raise RuntimeError(
            f"Trainable parameter mismatch: {trainable} != "
            f"{args.expected_trainable_parameters}"
        )
    total = sum(param.numel() for param in model.parameters())
    print(
        f"Injected {len(injected)} LoRA adapters; trainable={trainable:,} "
        f"({100.0 * trainable / total:.4f}% of {total:,})"
    )

    parameters = lora_parameters(model)
    optimizer = torch.optim.AdamW(
        parameters,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999),
    )
    steps_per_epoch = max(
        1,
        (len(train_examples) + args.batch_size * args.grad_accum_steps - 1)
        // (args.batch_size * args.grad_accum_steps),
    )
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(round(args.warmup_frac * total_steps)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (
            (step + 1) / warmup_steps
            if step < warmup_steps
            else 0.5
            * (
                1.0
                + float(np.cos(np.pi * (step - warmup_steps) / max(1, total_steps - warmup_steps)))
            )
        ),
    )

    baseline_records, baseline_summary = evaluate_split(
        model, processor, val_examples, build_messages=gac.build_qwen_messages, device=device, args=args
    )
    print(f"epoch 0 (adapters at identity): val_accuracy={baseline_summary['accuracy']:.4f}")

    epoch_rows: list[dict[str, Any]] = [
        {
            "epoch": 0,
            "train_loss": "",
            "val_accuracy": baseline_summary["accuracy"],
            "val_mae": baseline_summary["mae"],
            "val_n_unparsed": baseline_summary["n_unparsed"],
            "learning_rate": args.learning_rate,
            "seconds": 0.0,
        }
    ]
    metric_events: list[dict[str, Any]] = [
        {
            "event": "run",
            "status": "started",
            "seed": args.seed,
            "source_domain": source_domain,
        },
        {
            "event": "validation",
            "epoch": 0,
            "step": 0,
            "accuracy": baseline_summary["accuracy"],
            "mae": baseline_summary["mae"],
            "n_unparsed": baseline_summary["n_unparsed"],
            "became_best": True,
        },
    ]
    best_accuracy = baseline_summary["accuracy"]
    best_epoch = 0
    best_state = lora_state_dict(model)
    rng = random.Random(args.seed)
    order = list(range(len(train_examples)))
    optimizer_step = 0
    examples_seen = 0
    tokens_seen = 0

    for epoch in range(1, args.epochs + 1):
        started = time.time()
        model.train()
        rng.shuffle(order)
        running_loss = 0.0
        running_tokens = 0
        accumulated_loss = 0.0
        accumulated_tokens = 0
        accumulated_examples = 0
        optimizer.zero_grad(set_to_none=True)
        micro_index = 0
        for start in range(0, len(order), args.batch_size):
            chunk = [train_examples[index] for index in order[start : start + args.batch_size]]
            batch, _, _ = build_supervised_batch(
                processor,
                chunk,
                build_messages=gac.build_qwen_messages,
                prompt_name=args.prompt_name,
            )
            batch = move_to_device(batch, device)
            outputs = model(**batch)
            n_tokens = int((batch["labels"] != -100).sum())
            weighted_loss = outputs.loss * n_tokens
            weighted_loss.backward()
            loss_sum = float(outputs.loss.detach()) * n_tokens
            running_loss += loss_sum
            running_tokens += n_tokens
            accumulated_loss += loss_sum
            accumulated_tokens += n_tokens
            accumulated_examples += len(chunk)
            micro_index += 1
            should_step = (
                micro_index % args.grad_accum_steps == 0
                or start + args.batch_size >= len(order)
            )
            if should_step:
                normalize_accumulated_gradients(parameters, accumulated_tokens)
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    parameters,
                    args.max_grad_norm,
                )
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
                        "epoch": epoch,
                        "examples_seen": examples_seen,
                        "supervised_tokens_seen": tokens_seen,
                        "examples_in_step": accumulated_examples,
                        "supervised_tokens_in_step": accumulated_tokens,
                        "loss": accumulated_loss / accumulated_tokens,
                        "learning_rate": learning_rate,
                        "gradient_norm_before_clipping": float(gradient_norm),
                    }
                )
                accumulated_loss = 0.0
                accumulated_tokens = 0
                accumulated_examples = 0

        train_loss = running_loss / max(1, running_tokens)
        _, val_summary = evaluate_split(
            model,
            processor,
            val_examples,
            build_messages=gac.build_qwen_messages,
            device=device,
            args=args,
        )
        elapsed = time.time() - started
        print(
            f"epoch {epoch}: train_loss={train_loss:.4f} "
            f"val_accuracy={val_summary['accuracy']:.4f} "
            f"val_mae={val_summary['mae']} ({elapsed:.0f}s)"
        )
        epoch_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_accuracy": val_summary["accuracy"],
                "val_mae": val_summary["mae"],
                "val_n_unparsed": val_summary["n_unparsed"],
                "learning_rate": scheduler.get_last_lr()[0],
                "seconds": elapsed,
            }
        )
        became_best = val_summary["accuracy"] > best_accuracy
        metric_events.append(
            {
                "event": "validation",
                "epoch": epoch,
                "step": optimizer_step,
                "accuracy": val_summary["accuracy"],
                "mae": val_summary["mae"],
                "n_unparsed": val_summary["n_unparsed"],
                "became_best": became_best,
            }
        )
        if became_best:
            best_accuracy = val_summary["accuracy"]
            best_epoch = epoch
            best_state = lora_state_dict(model)
    print(f"Selected epoch {best_epoch} with val_accuracy={best_accuracy:.4f}")
    load_lora_state_dict(model, best_state)
    model.config.use_cache = True

    val_records, val_summary = evaluate_split(
        model,
        processor,
        val_examples,
        build_messages=gac.build_qwen_messages,
        device=device,
        args=args,
    )
    canonical_predictions = decorate_predictions(
        val_records,
        domain=source_domain,
        split="val",
    )
    test_summaries: dict[str, dict[str, Any]] = {}
    test_records: list[dict[str, Any]] | None = None
    test_summary: dict[str, Any] | None = None
    evaluation_fingerprints: dict[str, dict[str, Any]] = {}
    for domain_name, domain_data_dir in evaluation_domains.items():
        if domain_name == source_domain:
            domain_examples = test_examples
        else:
            all_domain_examples = load_counting_examples(
                domain_data_dir,
                prompt_name=args.prompt_name,
                label_key=args.label_key,
            )
            domain_examples = split_examples(all_domain_examples, split["test"])
        domain_records, domain_summary = evaluate_split(
            model,
            processor,
            domain_examples,
            build_messages=gac.build_qwen_messages,
            device=device,
            args=args,
        )
        canonical_predictions.extend(
            decorate_predictions(
                domain_records,
                domain=domain_name,
                split="test",
            )
        )
        test_summaries[domain_name] = domain_summary
        evaluation_fingerprints[domain_name] = dataset_fingerprint(domain_data_dir)
        if domain_name == source_domain:
            test_records = domain_records
            test_summary = domain_summary
        print(
            f"TEST {domain_name}: accuracy={domain_summary['accuracy']:.4f} "
            f"mae={domain_summary['mae']} unparsed={domain_summary['n_unparsed']}"
        )
    if test_records is None or test_summary is None:
        raise RuntimeError("Source-domain test evaluation was not produced")

    model_tag = normalize_model_tag(args.model_id)
    resolved_revision = (
        getattr(model.config, "_commit_hash", None)
        or args.model_revision
        or "unresolved"
    )
    summary = {
        "schema_version": RUN_SCHEMA_VERSION,
        "method": "lora",
        "canonical_method": args.canonical_method,
        "model_id": args.model_id,
        "model_tag": model_tag,
        "requested_model_revision": args.model_revision,
        "resolved_model_revision": resolved_revision,
        "task": data_dir.name,
        "source_domain": source_domain,
        "prompt_name": args.prompt_name,
        "seed": args.seed,
        "single_training_seed": True,
        "supervision_version": SUPERVISION_VERSION,
        "gradient_accumulation": "exact_supervised_token_mean",
        "lora_scope": args.lora_scope,
        "lora": lora_config.to_dict(),
        "scope_audit": scope_audit,
        "n_adapted_modules": len(injected),
        "adapted_modules": injected,
        "trainable_parameters": trainable,
        "expected_trainable_parameters": args.expected_trainable_parameters,
        "total_parameters": total,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_frac": args.warmup_frac,
        "max_grad_norm": args.max_grad_norm,
        "selected_epoch": best_epoch,
        "selected_val_accuracy": best_accuracy,
        "checkpoint_selection": "source validation generated accuracy; earliest epoch on ties",
        "n_train": len(train_examples),
        "split_sha256": sha256_file(split_path),
        "dataset_fingerprint_id": fingerprint_id(evaluation_fingerprints[source_domain]),
        "evaluation_dataset_fingerprints": evaluation_fingerprints,
        "val": val_summary,
        "test": test_summary,
        "test_domains": test_summaries,
        "inference_limit": (
            "One optimization seed; example-level uncertainty does not estimate "
            "training-run variance."
        ),
    }
    write_json_atomic(output_dir / "summary.json", summary)
    metric_events.append(
        {
            "event": "run",
            "status": "completed",
            "selected_epoch": best_epoch,
            "selected_val_accuracy": best_accuracy,
            "optimizer_steps": optimizer_step,
            "examples_seen": examples_seen,
            "supervised_tokens_seen": tokens_seen,
        }
    )
    write_jsonl_atomic(output_dir / "metrics.jsonl", metric_events)
    write_csv(
        output_dir / "training_log.csv",
        epoch_rows,
        [
            "epoch",
            "train_loss",
            "val_accuracy",
            "val_mae",
            "val_n_unparsed",
            "learning_rate",
            "seconds",
        ],
    )
    prediction_fields = [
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
    canonical_prediction_fields = ["domain", "split", *prediction_fields]
    write_csv(output_dir / "predictions.csv", canonical_predictions, canonical_prediction_fields)
    write_csv(output_dir / "test_predictions.csv", test_records, prediction_fields)
    write_csv(output_dir / "val_predictions.csv", val_records, prediction_fields)

    checkpoint_dir = output_dir / "selected_checkpoint"
    checkpoint_dir.mkdir()
    checkpoint_path = checkpoint_dir / "lora_adapter.pt"
    torch.save(
        {
            "lora_config": lora_config.to_dict(),
            "state_dict": best_state,
            "selected_epoch": best_epoch,
            "model_id": args.model_id,
            "model_revision": resolved_revision,
            "source_domain": source_domain,
        },
        checkpoint_path,
    )
    legacy_checkpoint = output_dir / "lora_adapter.pt"
    legacy_checkpoint.symlink_to(Path("selected_checkpoint") / "lora_adapter.pt")

    manifest_inputs = {
        "metadata": data_dir / "metadata.jsonl",
        "split_file": split_path,
        "lora_module": SRC_DIR / "genloss" / "lora.py",
        "finetuning_module": SRC_DIR / "genloss" / "finetuning.py",
    }
    if args.protocol_file is not None:
        manifest_inputs["protocol_file"] = Path(args.protocol_file).resolve()
    manifest_outputs = {
        "summary": output_dir / "summary.json",
        "metrics": output_dir / "metrics.jsonl",
        "predictions": output_dir / "predictions.csv",
        "training_log_legacy": output_dir / "training_log.csv",
        "test_predictions_legacy": output_dir / "test_predictions.csv",
        "val_predictions_legacy": output_dir / "val_predictions.csv",
        "selected_checkpoint": checkpoint_dir,
    }
    write_manifest(
        output_dir / "manifest.json",
        args=args,
        repo_root=REPO_ROOT,
        inputs=manifest_inputs,
        outputs=manifest_outputs,
        notes=(
            "LoRA fine-tuning with source-validation-only checkpoint selection "
            "and frozen cross-domain test evaluation."
        ),
        extra={
            "schema_version": RUN_SCHEMA_VERSION,
            "supervision_version": SUPERVISION_VERSION,
            "lora_config": lora_config.to_dict(),
            "scope_audit": scope_audit,
            "source_selection_only": True,
        },
    )
    manifest_payload = json.loads(
        (output_dir / "manifest.json").read_text(encoding="utf-8")
    )
    write_json_atomic(output_dir / "run_manifest.json", manifest_payload)
    validation = validate_canonical_run(output_dir)
    print(
        f"Wrote validated LoRA artifacts to {output_dir} "
        f"({validation['n_predictions']} predictions)"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", required=True)
    parser.add_argument("--model_revision")
    parser.add_argument("--data_dir", default="data/color_count_0distractor_1800")
    parser.add_argument("--split_file", default="data/splits/matched_counting_seed42.json")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--source_domain")
    parser.add_argument(
        "--eval_domain",
        action="append",
        default=[],
        metavar="NAME=DATA_DIR",
        help="Repeat for frozen test evaluation on matched domains.",
    )
    parser.add_argument("--protocol_file")
    parser.add_argument("--canonical_method")
    parser.add_argument("--prompt_name", default="count_answer")
    parser.add_argument("--label_key", default="count")
    parser.add_argument("--answer_min", type=int, default=1)
    parser.add_argument("--answer_max", type=int, default=20)
    parser.add_argument("--max_new_tokens", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum_steps", type=int, default=2)
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--warmup_frac", type=float, default=0.03)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=float, default=32.0)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lora_scope", choices=["attention", "mlp", "full"])
    parser.add_argument(
        "--lora_target_modules",
        nargs="+",
        default=None,
        help="Legacy explicit target list; canonical runs use --lora_scope.",
    )
    parser.add_argument("--expected_trainable_parameters", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
