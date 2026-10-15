#!/usr/bin/env python3
"""Targeted output-layer fine-tuning, following Alghisi et al. (arXiv:2510.19555).

That work attributes counting failures to an incorrect mapping of the last-layer
representation into the output space, and fine-tunes only the output layer:

  * every other parameter is frozen,
  * the output layer is detached from the (tied) embedding layer,
  * final-layer hidden representations are precomputed, since the rest of the
    network is fixed,
  * AdamW, 50 epochs, batch size 32. Canonical runs use one predeclared learning
    rate; the historical validation-search grid remains available only through
    an explicit legacy option.

Counts here run to 20 and the Qwen tokenizer emits one token per digit, so the
supervised readout positions are the prompt-final token plus each non-final
answer token, teacher forced. The selected head is then scored by ordinary
greedy decoding, so its accuracy is comparable to raw generated accuracy.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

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
    CountingExample,
    answer_readout_positions,
    build_supervised_batch,
    greedy_responses,
    load_counting_examples,
    move_to_device,
    score_responses,
    split_examples,
    summarize_records,
)
from genloss.manifest import write_manifest
from genloss.run_artifacts import (
    RUN_SCHEMA_VERSION,
    validate_canonical_run,
    write_json_atomic,
    write_jsonl_atomic,
)
from genloss.splits import load_split_file

METHOD_VERSION = "output-layer-finetune-v1"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_eval_domains(values: list[str]) -> dict[str, Path]:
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


def resolve_learning_rates(args: argparse.Namespace) -> tuple[list[float], str]:
    """Keep the historical grid available but require one rate for canonical runs."""

    if args.fixed_learning_rate is not None:
        if args.learning_rates is not None:
            raise ValueError("Use either --fixed_learning_rate or --learning_rates, not both")
        if args.fixed_learning_rate <= 0:
            raise ValueError("fixed_learning_rate must be positive")
        return [float(args.fixed_learning_rate)], "fixed_predeclared"
    rates = list(args.learning_rates or (1e-3, 1e-2))
    if not rates or any(rate <= 0 for rate in rates):
        raise ValueError("learning rates must be positive")
    return rates, "legacy_validation_search"


class DetachedOutputHead(torch.nn.Module):
    """A float32 output layer that no longer shares storage with the embeddings.

    Kept in float32 because that is the precision the head is optimized in; the
    bfloat16 hidden state is upcast on entry so evaluation reproduces training
    numerics exactly.
    """

    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(weight.detach().to(torch.float32).clone())
        self.bias = None
        self.in_features = int(weight.shape[1])
        self.out_features = int(weight.shape[0])

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(hidden.to(self.weight.dtype), self.weight)


def install_output_head(model: torch.nn.Module, head: torch.nn.Module) -> None:
    """Replace the tied output layer, and record the untying in the config."""

    model.lm_head = head
    model.config.tie_word_embeddings = False
    text_config = model.config.get_text_config()
    if text_config is not model.config:
        text_config.tie_word_embeddings = False


@torch.no_grad()
def precompute_readout_states(
    model,
    processor,
    examples: Sequence[CountingExample],
    *,
    build_messages,
    device,
    batch_size: int,
    prompt_name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return final-layer hidden states and their next-token targets.

    Position ``prompt_len - 1`` predicts the first answer token and each answer
    token predicts its successor, so one example contributes ``len(answer)``
    supervised pairs.
    """

    model.eval()
    features: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    for start in range(0, len(examples), batch_size):
        chunk = list(examples[start : start + batch_size])
        batch, answers, prompt_len = build_supervised_batch(
            processor,
            chunk,
            build_messages=build_messages,
            prompt_name=prompt_name,
        )
        outputs = model(**move_to_device(batch, device), output_hidden_states=True)
        final_hidden = outputs.hidden_states[-1]
        for index, (answer, positions) in enumerate(
            zip(answers, answer_readout_positions(prompt_len, answers))
        ):
            features.append(final_hidden[index, positions].to(dtype=torch.float32, device="cpu"))
            targets.append(torch.tensor(answer, dtype=torch.long))
        del outputs
    return torch.cat(features, dim=0), torch.cat(targets, dim=0)


def train_head(
    initial_weight: torch.Tensor,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    *,
    learning_rate: float,
    epochs: int,
    batch_size: int,
    weight_decay: float,
    device,
    seed: int,
) -> tuple[DetachedOutputHead, list[dict[str, Any]], list[dict[str, Any]]]:
    """Fine-tune one detached output layer on precomputed representations."""

    generator = torch.Generator().manual_seed(seed)
    head = DetachedOutputHead(initial_weight).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    criterion = torch.nn.CrossEntropyLoss()
    x_train_dev, y_train_dev = x_train.to(device), y_train.to(device)
    x_val_dev, y_val_dev = x_val.to(device), y_val.to(device)

    history: list[dict[str, Any]] = []
    step_history: list[dict[str, Any]] = []
    optimizer_step = 0
    positions_seen = 0
    for epoch in range(1, epochs + 1):
        head.train()
        order = torch.randperm(x_train_dev.shape[0], generator=generator).to(device)
        total_loss = 0.0
        for start in range(0, order.numel(), batch_size):
            index = order[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(head(x_train_dev[index]), y_train_dev[index])
            loss.backward()
            optimizer.step()
            optimizer_step += 1
            positions_seen += int(index.numel())
            batch_loss = float(loss.detach())
            total_loss += batch_loss * index.numel()
            step_history.append(
                {
                    "event": "train_step",
                    "step": optimizer_step,
                    "epoch": epoch,
                    "readout_positions_seen": positions_seen,
                    "readout_positions_in_step": int(index.numel()),
                    "loss": batch_loss,
                    "learning_rate": learning_rate,
                }
            )
        head.eval()
        with torch.no_grad():
            val_logits = head(x_val_dev)
            val_loss = float(criterion(val_logits, y_val_dev))
            val_token_acc = float(
                (val_logits.argmax(dim=-1) == y_val_dev).float().mean()
            )
        history.append(
            {
                "learning_rate": learning_rate,
                "epoch": epoch,
                "train_loss": total_loss / x_train_dev.shape[0],
                "val_loss": val_loss,
                "val_token_accuracy": val_token_acc,
            }
        )
        step_history.append(
            {
                "event": "validation",
                "step": optimizer_step,
                "epoch": epoch,
                "loss": val_loss,
                "token_accuracy": val_token_acc,
            }
        )
    return head, history, step_history


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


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
    learning_rates, learning_rate_mode = resolve_learning_rates(args)

    if args.model_revision is None:
        model, processor = gac.load_qwen_model_and_processor(args.model_id)
    else:
        model, processor = gac.load_qwen_model_and_processor(
            args.model_id,
            revision=args.model_revision,
        )
    device = gac.get_model_device(model)
    model.config.use_cache = False
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("Base model was not fully frozen before output-head training")

    pretrained_head = model.get_output_embeddings()
    input_embeddings = model.get_input_embeddings()
    tied = pretrained_head.weight.data_ptr() == input_embeddings.weight.data_ptr()
    print(f"Output layer tied to embeddings before detaching: {tied}")
    initial_weight = pretrained_head.weight.detach().to(torch.float32).clone()

    started = time.time()
    x_train, y_train = precompute_readout_states(
        model, processor, train_examples,
        build_messages=gac.build_qwen_messages, device=device,
        batch_size=args.precompute_batch_size, prompt_name=args.prompt_name,
    )
    x_val, y_val = precompute_readout_states(
        model, processor, val_examples,
        build_messages=gac.build_qwen_messages, device=device,
        batch_size=args.precompute_batch_size, prompt_name=args.prompt_name,
    )
    print(
        f"Precomputed {x_train.shape[0]} train and {x_val.shape[0]} val readout states "
        f"of dim {x_train.shape[1]} in {time.time() - started:.0f}s"
    )

    raw_val_records, raw_val_summary = evaluate(
        model, processor, val_examples, gac.build_qwen_messages, device, args
    )
    print(f"Pretrained head: val_accuracy={raw_val_summary['accuracy']:.4f}")

    history: list[dict[str, Any]] = []
    metric_events: list[dict[str, Any]] = [
        {
            "event": "run",
            "status": "started",
            "seed": args.seed,
            "source_domain": source_domain,
        },
        {
            "event": "validation",
            "stage": "pretrained_head_generation",
            "accuracy": raw_val_summary["accuracy"],
            "mae": raw_val_summary["mae"],
            "n_unparsed": raw_val_summary["n_unparsed"],
        },
    ]
    search_rows: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    for learning_rate in learning_rates:
        head, curve, step_curve = train_head(
            initial_weight,
            x_train,
            y_train,
            x_val,
            y_val,
            learning_rate=learning_rate,
            epochs=args.epochs,
            batch_size=args.batch_size,
            weight_decay=args.weight_decay,
            device=device,
            seed=args.seed,
        )
        history.extend(curve)
        metric_events.extend(step_curve)
        install_output_head(model, head)
        _, val_summary = evaluate(
            model,
            processor,
            val_examples,
            gac.build_qwen_messages,
            device,
            args,
        )
        metric_events.append(
            {
                "event": "validation",
                "stage": "candidate_final_generation",
                "learning_rate": learning_rate,
                **val_summary,
            }
        )
        print(
            f"lr={learning_rate:g}: val_accuracy={val_summary['accuracy']:.4f} "
            f"val_mae={val_summary['mae']} val_token_accuracy={curve[-1]['val_token_accuracy']:.4f}"
        )
        search_rows.append(
            {
                "learning_rate": learning_rate,
                "val_accuracy": val_summary["accuracy"],
                "val_mae": val_summary["mae"],
                "val_n_unparsed": val_summary["n_unparsed"],
                "final_val_token_accuracy": curve[-1]["val_token_accuracy"],
                "final_val_loss": curve[-1]["val_loss"],
            }
        )
        if best is None or val_summary["accuracy"] > best["val_summary"]["accuracy"]:
            best = {
                "learning_rate": learning_rate,
                "weight": head.weight.detach().to("cpu", torch.float32).clone(),
                "val_summary": val_summary,
            }
        del head
        torch.cuda.empty_cache()

    assert best is not None
    print(
        f"Selected learning rate {best['learning_rate']:g} "
        f"(val_accuracy={best['val_summary']['accuracy']:.4f})"
    )
    install_output_head(model, DetachedOutputHead(best["weight"]).to(device))
    trainable_parameters = [
        (name, int(parameter.numel()))
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    if trainable_parameters != [("lm_head.weight", int(initial_weight.numel()))]:
        raise RuntimeError(
            f"Output-head scope audit failed: {trainable_parameters[:8]}"
        )
    model.config.use_cache = True

    val_records, val_summary = evaluate(
        model,
        processor,
        val_examples,
        gac.build_qwen_messages,
        device,
        args,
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
        domain_records, domain_summary = evaluate(
            model,
            processor,
            domain_examples,
            gac.build_qwen_messages,
            device,
            args,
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
        "method": "output_layer_finetune",
        "canonical_method": args.canonical_method,
        "method_version": METHOD_VERSION,
        "estimand": "readout-only generation comparator",
        "parameter_or_compute_matched_to_lora": False,
        "reference": (
            "Alghisi et al., [De|Re]constructing VLMs' Reasoning in Counting "
            "(arXiv:2510.19555)"
        ),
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
        "output_layer_tied_before_detaching": bool(tied),
        "head_shape": list(initial_weight.shape),
        "head_parameters": int(initial_weight.numel()),
        "trained_precision": "float32",
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "optimizer": "AdamW",
        "weight_decay": args.weight_decay,
        "learning_rate_mode": learning_rate_mode,
        "learning_rate_candidates": learning_rates,
        "selected_learning_rate": best["learning_rate"],
        "checkpoint_selection": (
            "fixed final epoch and predeclared learning rate"
            if learning_rate_mode == "fixed_predeclared"
            else "legacy source-validation learning-rate selection at final epoch"
        ),
        "n_train_examples": len(train_examples),
        "n_train_readout_positions": int(x_train.shape[0]),
        "n_val_readout_positions": int(x_val.shape[0]),
        "split_sha256": sha256_file(split_path),
        "dataset_fingerprint_id": fingerprint_id(evaluation_fingerprints[source_domain]),
        "evaluation_dataset_fingerprints": evaluation_fingerprints,
        "pretrained_head_val": raw_val_summary,
        "val": val_summary,
        "test": test_summary,
        "test_domains": test_summaries,
        "inference_limit": (
            "Output-head parameter and compute efficiency are not directly "
            "comparable to LoRA."
        ),
    }
    write_json_atomic(output_dir / "summary.json", summary)
    metric_events.append(
        {
            "event": "run",
            "status": "completed",
            "selected_learning_rate": best["learning_rate"],
            "epochs": args.epochs,
        }
    )
    write_jsonl_atomic(output_dir / "metrics.jsonl", metric_events)
    write_csv(
        output_dir / "training_log.csv",
        history,
        ["learning_rate", "epoch", "train_loss", "val_loss", "val_token_accuracy"],
    )
    write_csv(
        output_dir / "learning_rate_search.csv",
        search_rows,
        [
            "learning_rate",
            "val_accuracy",
            "val_mae",
            "val_n_unparsed",
            "final_val_token_accuracy",
            "final_val_loss",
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
    write_csv(
        output_dir / "pretrained_head_val_predictions.csv",
        raw_val_records,
        prediction_fields,
    )

    checkpoint_dir = output_dir / "selected_checkpoint"
    if args.save_head:
        checkpoint_dir.mkdir()
        checkpoint_path = checkpoint_dir / "output_head.pt"
        torch.save(
            {
                "learning_rate": best["learning_rate"],
                "weight": best["weight"],
                "dtype": "float32",
                "model_id": args.model_id,
                "model_revision": resolved_revision,
                "source_domain": source_domain,
            },
            checkpoint_path,
        )
        legacy_checkpoint = output_dir / "output_head.pt"
        legacy_checkpoint.symlink_to(Path("selected_checkpoint") / "output_head.pt")

    manifest_inputs = {
        "metadata": data_dir / "metadata.jsonl",
        "split_file": split_path,
        "finetuning_module": SRC_DIR / "genloss" / "finetuning.py",
    }
    if args.protocol_file is not None:
        manifest_inputs["protocol_file"] = Path(args.protocol_file).resolve()
    manifest_outputs = {
        "summary": output_dir / "summary.json",
        "metrics": output_dir / "metrics.jsonl",
        "predictions": output_dir / "predictions.csv",
        "training_log_legacy": output_dir / "training_log.csv",
        "learning_rate_search_legacy": output_dir / "learning_rate_search.csv",
        "test_predictions_legacy": output_dir / "test_predictions.csv",
        "val_predictions_legacy": output_dir / "val_predictions.csv",
        "pretrained_head_val_predictions": (
            output_dir / "pretrained_head_val_predictions.csv"
        ),
    }
    if args.save_head:
        manifest_outputs["selected_checkpoint"] = checkpoint_dir
    write_manifest(
        output_dir / "manifest.json",
        args=args,
        repo_root=REPO_ROOT,
        inputs=manifest_inputs,
        outputs=manifest_outputs,
        notes=(
            "Output-layer-only fine-tuning with source-only fitting and frozen "
            "cross-domain test evaluation."
        ),
        extra={
            "schema_version": RUN_SCHEMA_VERSION,
            "method_version": METHOD_VERSION,
            "supervision_version": SUPERVISION_VERSION,
            "source_selection_only": True,
            "learning_rate_mode": learning_rate_mode,
        },
    )
    manifest_payload = json.loads(
        (output_dir / "manifest.json").read_text(encoding="utf-8")
    )
    write_json_atomic(output_dir / "run_manifest.json", manifest_payload)
    validation = validate_canonical_run(
        output_dir,
        require_checkpoint=args.save_head,
    )
    print(
        f"Wrote validated output-head artifacts to {output_dir} "
        f"({validation['n_predictions']} predictions)"
    )


def evaluate(model, processor, examples, build_messages, device, args):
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
        examples, responses, answer_min=args.answer_min, answer_max=args.answer_max
    )
    return records, summarize_records(records)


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
    parser.add_argument("--epochs", type=int, default=50, help="Paper setting: 50 epochs.")
    parser.add_argument("--batch_size", type=int, default=32, help="Paper setting: batch size 32.")
    parser.add_argument(
        "--fixed_learning_rate",
        type=float,
        help="Predeclared rate for canonical runs; disables rate search.",
    )
    parser.add_argument(
        "--learning_rates",
        nargs="+",
        type=float,
        default=None,
        help="Explicit legacy validation-search grid (default: 1e-3 1e-2).",
    )
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--precompute_batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--save_head", action="store_true", default=True)
    parser.add_argument("--no_save_head", dest="save_head", action="store_false")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
