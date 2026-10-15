#!/usr/bin/env python3
"""Evaluate frozen raw, output-head, and LoRA models under visual distractors.

All learned artifacts must come from the zero-distractor experiment. This
script performs inference only on the registered test IDs from the one- and
two-distractor datasets and never reads their train or validation examples.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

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
from genloss.lora import LoRAConfig, inject_lora, load_lora_state_dict
from genloss.manifest import write_manifest

METHOD_VERSION = "zero-distractor-frozen-generative-transfer-v1"
METHODS = ("raw", "output_layer", "lora")
PREDICTION_FIELDS = [
    "model_id",
    "model_tag",
    "distractor_groups",
    "dataset",
    "method",
    "id",
    "true_answer",
    "predicted_answer",
    "correct",
    "abs_error",
    "off_by_one",
    "model_response",
    "parse_status",
    "parse_rule",
    "parser_version",
]


def torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


class DetachedOutputHead(torch.nn.Module):
    """Float32 full-vocabulary head matching the training-time implementation."""

    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(weight.detach().to(torch.float32).clone())
        self.bias = None
        self.in_features = int(weight.shape[1])
        self.out_features = int(weight.shape[0])

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(hidden.to(self.weight.dtype), self.weight)


def install_output_head(model: torch.nn.Module, head: torch.nn.Module) -> None:
    model.lm_head = head
    model.config.tie_word_embeddings = False
    text_config = model.config.get_text_config()
    if text_config is not model.config:
        text_config.tie_word_embeddings = False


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


def evaluate_condition(
    model,
    processor,
    examples,
    *,
    build_messages,
    device,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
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
    for record in records:
        error = record.get("abs_error")
        record["off_by_one"] = int(error == 1) if error is not None else 0
    return records, summarize_records(records)


def evaluate(args: argparse.Namespace) -> None:
    output_dir = prepare_output_dir(Path(args.output_dir).resolve(), overwrite=args.overwrite)
    split_path = Path(args.split_file).resolve()
    split = json.loads(split_path.read_text(encoding="utf-8"))
    test_ids = [str(value) for value in split["test"]]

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

    original_head = model.get_output_embeddings()
    original_model_tie = bool(getattr(model.config, "tie_word_embeddings", False))
    text_config = model.config.get_text_config()
    original_text_tie = bool(getattr(text_config, "tie_word_embeddings", False))

    all_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    def run_method(method: str) -> None:
        for level, data_dir in conditions:
            print(f"{model_tag}: evaluating {method} on {level} distractor group(s)", flush=True)
            records, metrics = evaluate_condition(
                model,
                processor,
                examples_by_level[level],
                build_messages=gac.build_qwen_messages,
                device=device,
                args=args,
            )
            decorated = []
            for record in records:
                decorated.append(
                    {
                        "model_id": args.model_id,
                        "model_tag": model_tag,
                        "distractor_groups": level,
                        "dataset": data_dir.name,
                        "method": method,
                        **record,
                    }
                )
            all_rows.extend(decorated)
            summary_rows.append(
                {
                    "model_id": args.model_id,
                    "model_tag": model_tag,
                    "distractor_groups": level,
                    "dataset": data_dir.name,
                    "method": method,
                    **metrics,
                }
            )
            write_csv(
                output_dir / f"predictions__d{level}__{method}.csv",
                decorated,
                PREDICTION_FIELDS,
            )
            print(
                f"{model_tag}: {method}, d={level}, accuracy={metrics['accuracy']:.4f}, "
                f"mae={metrics['mae']}, unparsed={metrics['n_unparsed']}",
                flush=True,
            )

    with torch.no_grad():
        run_method("raw")

        head_payload = torch_load(Path(args.output_head).resolve())
        if "weight" not in head_payload:
            raise KeyError("Output-head checkpoint is missing 'weight'.")
        output_head_learning_rate = head_payload.get("learning_rate")
        install_output_head(model, DetachedOutputHead(head_payload["weight"]).to(device))
        run_method("output_layer")

        model.lm_head = original_head
        model.config.tie_word_embeddings = original_model_tie
        if text_config is not model.config:
            text_config.tie_word_embeddings = original_text_tie
        del head_payload
        torch.cuda.empty_cache()

        adapter_payload = torch_load(Path(args.lora_adapter).resolve())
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
        run_method("lora")

    if len(all_rows) != len(METHODS) * len(conditions) * len(test_ids):
        raise RuntimeError("Incomplete generative transfer prediction grid.")
    write_csv(output_dir / "predictions.csv", all_rows, PREDICTION_FIELDS)
    summary_fields = [
        "model_id",
        "model_tag",
        "distractor_groups",
        "dataset",
        "method",
        "n",
        "n_correct",
        "accuracy",
        "n_parsed",
        "n_unparsed",
        "mae",
    ]
    write_csv(output_dir / "summary.csv", summary_rows, summary_fields)
    (output_dir / "summary.json").write_text(
        json.dumps(
            {
                "method_version": METHOD_VERSION,
                "model_id": args.model_id,
                "model_tag": model_tag,
                "prompt_name": args.prompt_name,
                "split": "test",
                "n_test": len(test_ids),
                "eval_batch_size": args.eval_batch_size,
                "max_new_tokens": args.max_new_tokens,
                "output_head_learning_rate": output_head_learning_rate,
                "lora_selected_epoch": adapter_payload.get("selected_epoch"),
                "lora_config": config.to_dict(),
                "injected_projection_count": len(injected),
                "dataset_fingerprint_ids": {
                    str(level): fingerprint_id(fingerprints[level]) for level, _ in conditions
                },
                "results": summary_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    outputs = {
        "predictions": output_dir / "predictions.csv",
        "summary_csv": output_dir / "summary.csv",
        "summary_json": output_dir / "summary.json",
    }
    for method in METHODS:
        for level, _ in conditions:
            outputs[f"predictions_d{level}_{method}"] = (
                output_dir / f"predictions__d{level}__{method}.csv"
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
            "output_head": Path(args.output_head).resolve(),
            "lora_adapter": Path(args.lora_adapter).resolve(),
            "evaluator": Path(__file__).resolve(),
        },
        outputs=outputs,
        notes=(
            "Frozen zero-distractor artifacts evaluated on the registered one- and "
            "two-distractor test IDs; no target-domain training or selection."
        ),
        extra={"method_version": METHOD_VERSION},
    )
    print(f"Wrote frozen generative transfer artifacts to {output_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", required=True)
    parser.add_argument("--output_head", required=True)
    parser.add_argument("--lora_adapter", required=True)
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
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    evaluate(parse_args())


if __name__ == "__main__":
    main()
