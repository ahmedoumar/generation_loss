#!/usr/bin/env python3
"""Validate, list, or execute the locked canonical LoRA counting matrix.

The default is a non-mutating preflight. Pass --execute to launch selected
jobs sequentially. Probe code is deliberately outside this matrix.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from genloss.experiment_contract import (
    CanonicalRun,
    expand_runs,
    load_protocol,
    validate_protocol,
)
from genloss.run_artifacts import (
    RUN_SCHEMA_VERSION,
    validate_canonical_run,
    write_json_atomic,
)

DEFAULT_PROTOCOL = REPO_ROOT / "configs/finetuning/canonical_lora_counting_v1.json"
KNOCKOUT_SCHEMA_VERSION = "counting-lora-knockout-v1"


def validate_model_cache(
    protocol: dict[str, Any],
    hf_home: Path,
) -> dict[str, Any]:
    """Require complete exact local snapshots before canonical execution."""

    hub = hf_home / "hub"
    report: dict[str, Any] = {}
    for model in protocol["models"]:
        snapshot = (
            hub
            / f"models--{model['model_id'].replace('/', '--')}"
            / "snapshots"
            / model["revision"]
        )
        required = (
            snapshot / "config.json",
            snapshot / "tokenizer_config.json",
            snapshot / "preprocessor_config.json",
        )
        missing = [path.name for path in required if not path.is_file()]
        if missing:
            raise ValueError(
                f"Pinned snapshot {snapshot} is incomplete; missing {missing}"
            )
        single_weights = snapshot / "model.safetensors"
        index_path = snapshot / "model.safetensors.index.json"
        if single_weights.is_file():
            weight_files = [single_weights]
        elif index_path.is_file():
            index = json.loads(index_path.read_text(encoding="utf-8"))
            weight_files = [
                snapshot / name
                for name in sorted(set(index.get("weight_map", {}).values()))
            ]
            missing_weights = [
                path.name for path in weight_files if not path.is_file()
            ]
            if not weight_files or missing_weights:
                raise ValueError(
                    f"Pinned snapshot {snapshot} has missing weight shards: "
                    f"{missing_weights}"
                )
        else:
            raise ValueError(f"Pinned snapshot {snapshot} has no safetensor weights")
        report[model["model_tag"]] = {
            "snapshot": str(snapshot),
            "revision": model["revision"],
            "weight_files": [path.name for path in weight_files],
        }
    return report



def build_command(
    run: CanonicalRun,
    protocol: dict[str, Any],
    *,
    python: str,
    protocol_path: Path,
    overwrite: bool,
) -> list[str]:
    response = protocol["response_contract"]
    domains = protocol["domains"]
    common = [
        python,
        str(REPO_ROOT / "scripts/finetuning"),
    ]
    if run.method == "output_head":
        common[1] = str(
            REPO_ROOT / "scripts/finetuning/train_output_layer_counting.py"
        )
    else:
        common[1] = str(REPO_ROOT / "scripts/finetuning/train_lora_counting.py")
    common.extend(
        [
            "--model_id",
            run.model_id,
            "--model_revision",
            run.model_revision,
            "--data_dir",
            str(REPO_ROOT / run.source_data_dir),
            "--split_file",
            str(REPO_ROOT / protocol["split"]["path"]),
            "--output_dir",
            str(REPO_ROOT / run.output_dir),
            "--source_domain",
            run.source_domain,
            "--protocol_file",
            str(protocol_path),
            "--canonical_method",
            run.method,
            "--prompt_name",
            response["prompt_name"],
            "--label_key",
            response["label_key"],
            "--answer_min",
            str(response["answer_min"]),
            "--answer_max",
            str(response["answer_max"]),
            "--max_new_tokens",
            str(response["max_new_tokens"]),
            "--seed",
            str(run.seed),
        ]
    )
    for domain in domains:
        common.extend(
            [
                "--eval_domain",
                f"{domain['name']}={REPO_ROOT / domain['data_dir']}",
            ]
        )

    if run.method == "output_head":
        recipe = protocol["output_head_recipe"]
        common.extend(
            [
                "--epochs",
                str(recipe["epochs"]),
                "--batch_size",
                str(recipe["batch_size"]),
                "--precompute_batch_size",
                str(recipe["precompute_batch_size"]),
                "--eval_batch_size",
                str(recipe["evaluation_batch_size"]),
                "--fixed_learning_rate",
                str(recipe["learning_rate"]),
                "--weight_decay",
                str(recipe["weight_decay"]),
            ]
        )
    else:
        if (
            run.lora_scope is None
            or run.lora_rank is None
            or run.lora_alpha is None
            or run.expected_trainable_parameters is None
        ):
            raise ValueError(f"Incomplete LoRA run specification: {run}")
        recipe = protocol["lora_recipe"]
        common.extend(
            [
                "--epochs",
                str(recipe["epochs"]),
                "--batch_size",
                str(recipe["batch_size"]),
                "--grad_accum_steps",
                str(recipe["gradient_accumulation_steps"]),
                "--eval_batch_size",
                str(recipe["evaluation_batch_size"]),
                "--learning_rate",
                str(recipe["learning_rate"]),
                "--weight_decay",
                str(recipe["weight_decay"]),
                "--warmup_frac",
                str(recipe["warmup_fraction"]),
                "--max_grad_norm",
                str(recipe["maximum_gradient_norm"]),
                "--lora_scope",
                run.lora_scope,
                "--lora_rank",
                str(run.lora_rank),
                "--lora_alpha",
                str(run.lora_alpha),
                "--lora_dropout",
                str(recipe["dropout"]),
                "--expected_trainable_parameters",
                str(run.expected_trainable_parameters),
            ]
        )
    if overwrite:
        common.append("--overwrite")
    return common


def build_raw_command(
    model: dict[str, Any],
    protocol: dict[str, Any],
    *,
    python: str,
    protocol_path: Path,
    overwrite: bool,
) -> list[str]:
    response = protocol["response_contract"]
    primary = protocol["domains"][0]
    command = [
        python,
        str(REPO_ROOT / "scripts/finetuning/evaluate_raw_baseline.py"),
        "--model_id",
        model["model_id"],
        "--model_revision",
        model["revision"],
        "--data_dir",
        str(REPO_ROOT / primary["data_dir"]),
        "--domain",
        primary["name"],
        "--split_file",
        str(REPO_ROOT / protocol["split"]["path"]),
        "--split",
        "test",
        "--output_dir",
        str(
            REPO_ROOT
            / "results/canonical_lora_v1"
            / model["model_tag"]
            / "raw"
            / f"seed_{protocol['training_seed']}"
        ),
        "--protocol_file",
        str(protocol_path),
        "--prompt_name",
        response["prompt_name"],
        "--label_key",
        response["label_key"],
        "--answer_min",
        str(response["answer_min"]),
        "--answer_max",
        str(response["answer_max"]),
        "--max_new_tokens",
        str(response["max_new_tokens"]),
        "--eval_batch_size",
        str(protocol["lora_recipe"]["evaluation_batch_size"]),
        "--seed",
        str(protocol["training_seed"]),
    ]
    for domain in protocol["domains"]:
        command.extend(
            [
                "--eval_domain",
                f"{domain['name']}={REPO_ROOT / domain['data_dir']}",
            ]
        )
    if overwrite:
        command.append("--overwrite")
    return command


def build_knockout_command(
    run: CanonicalRun,
    protocol: dict[str, Any],
    *,
    python: str,
    protocol_path: Path,
    overwrite: bool,
) -> list[str]:
    if run.method != "full_r16":
        raise ValueError("Knockouts require a selected Full-LoRA checkpoint")
    domain_number = int(run.source_domain.removeprefix("d"))
    run_root = REPO_ROOT / run.output_dir
    command = [
        python,
        str(
            REPO_ROOT
            / "scripts/finetuning/evaluate_full_lora_family_interventions.py"
        ),
        "--model_id",
        run.model_id,
        "--model_revision",
        run.model_revision,
        "--lora_adapter",
        str(run_root / "selected_checkpoint/lora_adapter.pt"),
        "--train_distractor_groups",
        str(domain_number),
        "--output_dir",
        str(
            REPO_ROOT
            / "results/canonical_lora_v1"
            / run.model_tag
            / run.source_domain
            / "full_r16_knockouts"
            / f"seed_{run.seed}"
        ),
        "--zero_distractor_dir",
        str(REPO_ROOT / protocol["domains"][0]["data_dir"]),
        "--one_distractor_dir",
        str(REPO_ROOT / protocol["domains"][1]["data_dir"]),
        "--two_distractor_dir",
        str(REPO_ROOT / protocol["domains"][2]["data_dir"]),
        "--split_file",
        str(REPO_ROOT / protocol["split"]["path"]),
        "--protocol_file",
        str(protocol_path),
        "--prompt_name",
        protocol["response_contract"]["prompt_name"],
        "--label_key",
        protocol["response_contract"]["label_key"],
        "--answer_min",
        str(protocol["response_contract"]["answer_min"]),
        "--answer_max",
        str(protocol["response_contract"]["answer_max"]),
        "--max_new_tokens",
        str(protocol["response_contract"]["max_new_tokens"]),
        "--eval_batch_size",
        str(protocol["lora_recipe"]["evaluation_batch_size"]),
        "--seed",
        str(run.seed),
    ]
    if overwrite:
        command.append("--overwrite")
    return command


def validate_knockout_run(
    output_dir: Path,
    *,
    expected_test_per_domain: int,
) -> dict[str, Any]:
    summary_path = output_dir / "summary.json"
    predictions_path = output_dir / "predictions.csv"
    manifest_path = output_dir / "run_manifest.json"
    missing = [
        path.name
        for path in (summary_path, predictions_path, manifest_path)
        if not path.is_file()
    ]
    if missing:
        raise ValueError(f"Knockout run {output_dir} is missing {missing}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("schema_version") != KNOCKOUT_SCHEMA_VERSION:
        raise ValueError("Knockout summary schema mismatch")
    with predictions_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    variants = {
        "full_lora_reproduced",
        "full_lora_no_attention",
        "full_lora_no_mlp",
    }
    domains = {"0", "1", "2"}
    expected_cells = {
        (variant, domain) for variant in variants for domain in domains
    }
    observed_cells = {
        (row["variant"], row["test_distractor_groups"]) for row in rows
    }
    if observed_cells != expected_cells:
        raise ValueError(
            f"Knockout prediction cells differ: {sorted(observed_cells)}"
        )
    for cell in expected_cells:
        count = sum(
            (row["variant"], row["test_distractor_groups"]) == cell
            for row in rows
        )
        if count != expected_test_per_domain:
            raise ValueError(
                f"Knockout cell {cell} has {count} predictions; "
                f"expected {expected_test_per_domain}"
            )
    expected_rows = 3 * 3 * expected_test_per_domain
    if len(rows) != expected_rows:
        raise ValueError(
            f"Knockout run has {len(rows)} rows; expected {expected_rows}"
        )
    keys = [
        (row["variant"], row["test_distractor_groups"], row["id"])
        for row in rows
    ]
    if len(keys) != len(set(keys)):
        raise ValueError("Knockout predictions contain duplicate variant/domain/id rows")
    if len(summary.get("results", [])) != 9:
        raise ValueError("Knockout summary must contain 3 variants x 3 domains")
    summary_cells = {
        (row["variant"], str(row["test_distractor_groups"]))
        for row in summary["results"]
    }
    if summary_cells != expected_cells:
        raise ValueError("Knockout summary cells differ from the locked matrix")
    return {
        "n_predictions": len(rows),
        "n_summary_cells": len(summary["results"]),
    }


def select_runs(runs: list[CanonicalRun], args: argparse.Namespace) -> list[CanonicalRun]:
    selected = runs
    if args.model:
        selected = [
            run
            for run in selected
            if run.model_tag in args.model or run.model_id in args.model
        ]
    if args.source_domain:
        selected = [run for run in selected if run.source_domain in args.source_domain]
    if args.method:
        selected = [run for run in selected if run.method in args.method]
    if args.max_runs is not None:
        selected = selected[: args.max_runs]
    if not selected:
        raise ValueError("Run filters selected no canonical cells")
    return selected


def execute(args: argparse.Namespace) -> None:
    if args.resume and args.overwrite:
        raise ValueError("--resume and --overwrite are mutually exclusive")

    protocol_path = Path(args.protocol).resolve()
    protocol = load_protocol(protocol_path)
    report = validate_protocol(protocol, REPO_ROOT)
    all_runs = expand_runs(protocol)
    runs = select_runs(all_runs, args)
    print(json.dumps(report, indent=2))
    print(f"Selected {len(runs)} of {len(all_runs)} canonical training runs.")

    commands = [
        build_command(
            run,
            protocol,
            python=args.python,
            protocol_path=protocol_path,
            overwrite=args.overwrite,
        )
        for run in runs
    ]
    selected_model_tags = {run.model_tag for run in runs}
    selected_models = [
        model
        for model in protocol["models"]
        if model["model_tag"] in selected_model_tags
    ]
    raw_commands = (
        []
        if args.skip_raw
        else [
            build_raw_command(
                model,
                protocol,
                python=args.python,
                protocol_path=protocol_path,
                overwrite=args.overwrite,
            )
            for model in selected_models
        ]
    )
    knockout_runs = (
        []
        if args.skip_knockouts
        else [run for run in runs if run.method == "full_r16"]
    )
    knockout_commands = [
        build_knockout_command(
            run,
            protocol,
            python=args.python,
            protocol_path=protocol_path,
            overwrite=args.overwrite,
        )
        for run in knockout_runs
    ]
    if args.list or not args.execute:
        for model, command in zip(selected_models, raw_commands):
            print(
                json.dumps(
                    {
                        "kind": "raw",
                        "model_id": model["model_id"],
                        "model_tag": model["model_tag"],
                    },
                    sort_keys=True,
                )
            )
            if args.show_commands:
                print(shlex.join(command))
        for run, command in zip(runs, commands):
            print(json.dumps(run.to_dict(), sort_keys=True))
            if args.show_commands:
                print(shlex.join(command))
        for run, command in zip(knockout_runs, knockout_commands):
            print(
                json.dumps(
                    {"kind": "full_lora_knockouts", "run": run.to_dict()},
                    sort_keys=True,
                )
            )
            if args.show_commands:
                print(shlex.join(command))
    if not args.execute:
        return

    hf_home = Path(args.hf_home).resolve()
    model_cache_report = validate_model_cache(protocol, hf_home)
    print(json.dumps({"model_cache": model_cache_report}, indent=2))

    state_path = REPO_ROOT / "results/canonical_lora_v1/execution_state.json"
    state: dict[str, Any] = {
        "schema_version": RUN_SCHEMA_VERSION,
        "protocol": str(protocol_path),
        "protocol_validation": report,
        "model_cache_validation": model_cache_report,
        "selected_raw_models": selected_models if not args.skip_raw else [],
        "selected_runs": [run.to_dict() for run in runs],
        "selected_knockouts": [run.to_dict() for run in knockout_runs],
        "completed_raw": [],
        "completed": [],
        "completed_knockouts": [],
        "failed": [],
        "status": "running",
    }
    write_json_atomic(state_path, state)

    environment = dict(os.environ)
    environment["HF_HOME"] = str(hf_home)
    environment["HF_HUB_OFFLINE"] = "1"
    environment["TRANSFORMERS_OFFLINE"] = "1"
    existing_pythonpath = environment.get("PYTHONPATH")
    required_pythonpath = f"{REPO_ROOT / 'src'}:{REPO_ROOT}"
    environment["PYTHONPATH"] = (
        f"{required_pythonpath}:{existing_pythonpath}"
        if existing_pythonpath
        else required_pythonpath
    )

    for model, command in zip(selected_models, raw_commands):
        print(f"RAW {model['model_tag']}", flush=True)
        print(shlex.join(command), flush=True)
        raw_output = (
            REPO_ROOT
            / "results/canonical_lora_v1"
            / model["model_tag"]
            / "raw"
            / f"seed_{protocol['training_seed']}"
        )
        if args.resume and raw_output.exists():
            try:
                validation = validate_canonical_run(
                    raw_output,
                    require_checkpoint=False,
                    expected_test_domains=[
                        domain["name"] for domain in protocol["domains"]
                    ],
                    expected_test_per_domain=protocol["split"]["expected_sizes"][
                        "test"
                    ],
                )
            except Exception as error:
                state["failed"].append(
                    {
                        "raw_model": model,
                        "resume_validation_error": (
                            f"{type(error).__name__}: {error}"
                        ),
                    }
                )
                state["status"] = "failed"
                write_json_atomic(state_path, state)
                raise ValueError(
                    f"Cannot resume invalid existing raw run: {raw_output}"
                ) from error
            state["completed_raw"].append(
                {"model": model, "validation": validation, "resumed": True}
            )
            write_json_atomic(state_path, state)
            continue
        try:
            subprocess.run(
                command,
                cwd=REPO_ROOT,
                env=environment,
                check=True,
            )
            validation = validate_canonical_run(
                raw_output,
                require_checkpoint=False,
                expected_test_domains=[
                    domain["name"] for domain in protocol["domains"]
                ],
                expected_test_per_domain=protocol["split"]["expected_sizes"]["test"],
            )
        except Exception as error:
            state["failed"].append(
                {
                    "raw_model": model,
                    "error": f"{type(error).__name__}: {error}",
                }
            )
            state["status"] = "failed"
            write_json_atomic(state_path, state)
            raise
        state["completed_raw"].append(
            {
                "model": model,
                "validation": validation,
            }
        )
        write_json_atomic(state_path, state)

    for run, command in zip(runs, commands):
        print(f"RUN {run.model_tag} {run.source_domain} {run.method}", flush=True)
        print(shlex.join(command), flush=True)
        run_output = REPO_ROOT / run.output_dir
        if args.resume and run_output.exists():
            try:
                validation = validate_canonical_run(
                    run_output,
                    expected_test_domains=[
                        domain["name"] for domain in protocol["domains"]
                    ],
                    expected_test_per_domain=protocol["split"]["expected_sizes"][
                        "test"
                    ],
                    expected_validation=(
                        run.source_domain,
                        protocol["split"]["expected_sizes"]["val"],
                    ),
                )
            except Exception as error:
                state["failed"].append(
                    {
                        "run": run.to_dict(),
                        "resume_validation_error": (
                            f"{type(error).__name__}: {error}"
                        ),
                    }
                )
                state["status"] = "failed"
                write_json_atomic(state_path, state)
                raise ValueError(
                    f"Cannot resume invalid existing training run: {run_output}"
                ) from error
            state["completed"].append(
                {
                    "run": run.to_dict(),
                    "validation": validation,
                    "resumed": True,
                }
            )
            write_json_atomic(state_path, state)
            continue
        try:
            subprocess.run(
                command,
                cwd=REPO_ROOT,
                env=environment,
                check=True,
            )
            validation = validate_canonical_run(
                run_output,
                expected_test_domains=[
                    domain["name"] for domain in protocol["domains"]
                ],
                expected_test_per_domain=protocol["split"]["expected_sizes"]["test"],
                expected_validation=(
                    run.source_domain,
                    protocol["split"]["expected_sizes"]["val"],
                ),
            )
        except Exception as error:
            state["failed"].append(
                {
                    "run": run.to_dict(),
                    "error": f"{type(error).__name__}: {error}",
                }
            )
            state["status"] = "failed"
            write_json_atomic(state_path, state)
            raise
        state["completed"].append(
            {
                "run": run.to_dict(),
                "validation": validation,
            }
        )
        write_json_atomic(state_path, state)

    for run, command in zip(knockout_runs, knockout_commands):
        print(
            f"KNOCKOUT {run.model_tag} {run.source_domain} {run.method}",
            flush=True,
        )
        print(shlex.join(command), flush=True)
        knockout_output = (
            REPO_ROOT
            / "results/canonical_lora_v1"
            / run.model_tag
            / run.source_domain
            / "full_r16_knockouts"
            / f"seed_{run.seed}"
        )
        if args.resume and knockout_output.exists():
            try:
                validation = validate_knockout_run(
                    knockout_output,
                    expected_test_per_domain=protocol["split"]["expected_sizes"][
                        "test"
                    ],
                )
            except Exception as error:
                state["failed"].append(
                    {
                        "knockout_run": run.to_dict(),
                        "resume_validation_error": (
                            f"{type(error).__name__}: {error}"
                        ),
                    }
                )
                state["status"] = "failed"
                write_json_atomic(state_path, state)
                raise ValueError(
                    f"Cannot resume invalid knockout run: {knockout_output}"
                ) from error
            state["completed_knockouts"].append(
                {
                    "run": run.to_dict(),
                    "validation": validation,
                    "resumed": True,
                }
            )
            write_json_atomic(state_path, state)
            continue
        try:
            subprocess.run(
                command,
                cwd=REPO_ROOT,
                env=environment,
                check=True,
            )
            validation = validate_knockout_run(
                knockout_output,
                expected_test_per_domain=protocol["split"]["expected_sizes"][
                    "test"
                ],
            )
        except Exception as error:
            state["failed"].append(
                {
                    "knockout_run": run.to_dict(),
                    "error": f"{type(error).__name__}: {error}",
                }
            )
            state["status"] = "failed"
            write_json_atomic(state_path, state)
            raise
        state["completed_knockouts"].append(
            {
                "run": run.to_dict(),
                "validation": validation,
            }
        )
        write_json_atomic(state_path, state)

    state["status"] = "complete"
    write_json_atomic(state_path, state)
    print(
        f"Completed {len(raw_commands)} raw evaluations and "
        f"{len(runs)} canonical training runs and "
        f"{len(knockout_commands)} full-LoRA knockout evaluations."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", default=str(DEFAULT_PROTOCOL))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--hf_home",
        default=str(REPO_ROOT / ".hf_cache"),
    )
    parser.add_argument("--model", action="append")
    parser.add_argument("--source_domain", action="append", choices=["d0", "d1", "d2"])
    parser.add_argument(
        "--method",
        action="append",
        choices=[
            "output_head",
            "full_r16",
            "attention_r16",
            "mlp_r16",
            "attention_parameter_matched",
        ],
    )
    parser.add_argument("--max_runs", type=int)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--show_commands", action="store_true")
    parser.add_argument("--skip_raw", action="store_true")
    parser.add_argument("--skip_knockouts", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    execute(parse_args())


if __name__ == "__main__":
    main()
