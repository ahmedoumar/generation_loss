#!/usr/bin/env python3
"""Decode the unmodified model on the held-out split under the fine-tuning settings.

The canonical raw-model numbers already exist in the probe prediction tables, but
they were collected at a different decoding batch size. Because bfloat16 kernels
are batch-shape sensitive, a handful of borderline greedy decisions can flip. This
script re-decodes the pretrained model with exactly the evaluation settings the
fine-tuning arms use, so every arm in the comparison shares one decoding
configuration, and it reports the agreement with the canonical responses.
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

from genloss.artifacts import (
    dataset_fingerprint,
    fingerprint_id,
    prepare_output_dir,
    sha256_file,
)
from genloss.finetuning import (
    greedy_responses,
    load_counting_examples,
    score_responses,
    split_examples,
    summarize_records,
)
from genloss.manifest import write_manifest
from genloss.parsing import parse_count_result
from genloss.run_artifacts import (
    RUN_SCHEMA_VERSION,
    validate_canonical_run,
    write_json_atomic,
    write_jsonl_atomic,
)
from genloss.splits import load_split_file

PREDICTION_FIELDS = [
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


def seed_everything(seed: int) -> None:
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


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def canonical_agreement(
    trace_file: Path | None,
    records: list[dict[str, Any]],
    *,
    answer_min: int,
    answer_max: int,
) -> dict[str, Any] | None:
    """Compare re-decoded responses with the canonical trace for the same ids."""

    if trace_file is None or not Path(trace_file).is_file():
        return None
    canonical = {
        str(row["id"]): row for row in json.loads(Path(trace_file).read_text(encoding="utf-8"))
    }
    identical = 0
    canonical_correct = 0
    for record in records:
        row = canonical.get(record["id"])
        if row is None:
            return None
        if row.get("model_response") == record["model_response"]:
            identical += 1
        parsed = parse_count_result(row.get("model_response"), low=answer_min, high=answer_max)
        canonical_correct += int(parsed.value == record["true_answer"])
    total = len(records)
    return {
        "trace_file": str(trace_file),
        "n": total,
        "identical_responses": identical,
        "identical_fraction": identical / total,
        "canonical_accuracy": canonical_correct / total,
    }


def evaluate(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    data_dir = Path(args.data_dir).resolve()
    output_dir = prepare_output_dir(
        Path(args.output_dir).resolve(),
        overwrite=args.overwrite,
    )

    import get_activation_counting as gac
    from counting_vlm_backend import normalize_model_tag

    split_path = Path(args.split_file).resolve()
    split = load_split_file(split_path)
    evaluation_domains = parse_eval_domains(args.eval_domain)
    primary_domain = args.domain or data_dir.name
    if evaluation_domains:
        if primary_domain not in evaluation_domains:
            raise ValueError(f"Evaluation domains do not include primary {primary_domain!r}")
        if evaluation_domains[primary_domain] != data_dir:
            raise ValueError(
                f"Primary-domain path mismatch: {evaluation_domains[primary_domain]} != {data_dir}"
            )
    else:
        evaluation_domains = {primary_domain: data_dir}

    if args.model_revision is None:
        model, processor = gac.load_qwen_model_and_processor(args.model_id)
    else:
        model, processor = gac.load_qwen_model_and_processor(
            args.model_id,
            revision=args.model_revision,
        )
    device = gac.get_model_device(model)

    all_predictions: list[dict[str, Any]] = []
    summaries: dict[str, dict[str, Any]] = {}
    fingerprints: dict[str, dict[str, Any]] = {}
    primary_records: list[dict[str, Any]] | None = None
    for domain_name, domain_data_dir in evaluation_domains.items():
        examples = load_counting_examples(
            domain_data_dir,
            prompt_name=args.prompt_name,
            label_key=args.label_key,
        )
        split_examples_for_domain = split_examples(examples, split[args.split])
        responses = greedy_responses(
            model,
            processor,
            split_examples_for_domain,
            build_messages=gac.build_qwen_messages,
            device=device,
            batch_size=args.eval_batch_size,
            max_new_tokens=args.max_new_tokens,
            prompt_name=args.prompt_name,
        )
        records = score_responses(
            split_examples_for_domain,
            responses,
            answer_min=args.answer_min,
            answer_max=args.answer_max,
        )
        metrics = summarize_records(records)
        summaries[domain_name] = metrics
        fingerprints[domain_name] = dataset_fingerprint(domain_data_dir)
        all_predictions.extend(
            decorate_predictions(
                records,
                domain=domain_name,
                split=args.split,
            )
        )
        if domain_name == primary_domain:
            primary_records = records
        print(
            f"{domain_name} {args.split}: accuracy={metrics['accuracy']:.4f} "
            f"mae={metrics['mae']} unparsed={metrics['n_unparsed']}"
        )
    if primary_records is None:
        raise RuntimeError("Primary-domain raw evaluation was not produced")

    agreement = canonical_agreement(
        Path(args.canonical_trace) if args.canonical_trace else None,
        primary_records,
        answer_min=args.answer_min,
        answer_max=args.answer_max,
    )
    resolved_revision = (
        getattr(model.config, "_commit_hash", None)
        or args.model_revision
        or "unresolved"
    )
    summary = {
        "schema_version": RUN_SCHEMA_VERSION,
        "method": "raw",
        "model_id": args.model_id,
        "model_tag": normalize_model_tag(args.model_id),
        "requested_model_revision": args.model_revision,
        "resolved_model_revision": resolved_revision,
        "task": data_dir.name,
        "primary_domain": primary_domain,
        "prompt_name": args.prompt_name,
        "split": args.split,
        "seed": args.seed,
        "eval_batch_size": args.eval_batch_size,
        "max_new_tokens": args.max_new_tokens,
        "dtype": str(next(model.parameters()).dtype),
        "split_sha256": sha256_file(split_path),
        "dataset_fingerprint_id": fingerprint_id(fingerprints[primary_domain]),
        "evaluation_dataset_fingerprints": fingerprints,
        "canonical_agreement": agreement,
        args.split: summaries[primary_domain],
        "test_domains": summaries if args.split == "test" else {},
    }
    write_json_atomic(output_dir / "summary.json", summary)
    write_jsonl_atomic(
        output_dir / "metrics.jsonl",
        [
            {
                "event": "run",
                "status": "completed",
                "seed": args.seed,
                "test_domains": summaries,
            }
        ],
    )
    write_csv(
        output_dir / "predictions.csv",
        all_predictions,
        ["domain", "split", *PREDICTION_FIELDS],
    )
    write_csv(
        output_dir / f"{args.split}_predictions.csv",
        primary_records,
        PREDICTION_FIELDS,
    )

    manifest_inputs = {
        "split_file": split_path,
        **{
            f"metadata_{name}": path / "metadata.jsonl"
            for name, path in evaluation_domains.items()
        },
    }
    if args.protocol_file is not None:
        manifest_inputs["protocol_file"] = Path(args.protocol_file).resolve()
    write_manifest(
        output_dir / "manifest.json",
        args=args,
        repo_root=REPO_ROOT,
        inputs=manifest_inputs,
        outputs={
            "summary": output_dir / "summary.json",
            "metrics": output_dir / "metrics.jsonl",
            "predictions": output_dir / "predictions.csv",
            "primary_predictions_legacy": (
                output_dir / f"{args.split}_predictions.csv"
            ),
        },
        notes=(
            "Pretrained-model greedy decoding with the same pinned revision, "
            "split, prompts, domain order, and evaluation batch size as adaptations."
        ),
        extra={
            "schema_version": RUN_SCHEMA_VERSION,
            "source_selection_only": True,
        },
    )
    manifest_payload = json.loads(
        (output_dir / "manifest.json").read_text(encoding="utf-8")
    )
    write_json_atomic(output_dir / "run_manifest.json", manifest_payload)
    validation = validate_canonical_run(output_dir, require_checkpoint=False)
    print(
        f"Wrote validated raw artifacts to {output_dir} "
        f"({validation['n_predictions']} predictions)"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", required=True)
    parser.add_argument("--model_revision")
    parser.add_argument("--data_dir", default="data/color_count_0distractor_1800")
    parser.add_argument("--domain")
    parser.add_argument(
        "--eval_domain",
        action="append",
        default=[],
        metavar="NAME=DATA_DIR",
    )
    parser.add_argument("--split_file", default="data/splits/matched_counting_seed42.json")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--protocol_file")
    parser.add_argument("--canonical_trace", default=None)
    parser.add_argument("--prompt_name", default="count_answer")
    parser.add_argument("--label_key", default="count")
    parser.add_argument("--answer_min", type=int, default=1)
    parser.add_argument("--answer_max", type=int, default=20)
    parser.add_argument("--max_new_tokens", type=int, default=24)
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    with torch.no_grad():
        evaluate(parse_args())


if __name__ == "__main__":
    main()
