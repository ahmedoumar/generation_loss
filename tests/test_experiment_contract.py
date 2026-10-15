from __future__ import annotations

import csv
import json
from copy import deepcopy
from pathlib import Path

import pytest

from genloss.experiment_contract import expand_runs, load_protocol, validate_protocol
from scripts.finetuning import run_canonical_lora_matrix as matrix_runner


REPO_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = REPO_ROOT / "configs/finetuning/canonical_lora_counting_v1.json"


def test_locked_protocol_validates_matched_population_and_matrix():
    protocol = load_protocol(PROTOCOL_PATH)
    report = validate_protocol(protocol, REPO_ROOT)
    assert report["split_sizes"] == {"train": 1080, "val": 360, "test": 360}
    assert report["n_training_runs"] == 30
    assert report["n_runs_by_method"] == {
        "attention_parameter_matched": 6,
        "attention_r16": 6,
        "full_r16": 6,
        "mlp_r16": 6,
        "output_head": 6,
    }

    runs = expand_runs(protocol)
    assert len({run.output_dir for run in runs}) == 30
    matched = {
        run.model_tag: (run.lora_rank, run.lora_alpha)
        for run in runs
        if run.source_domain == "d0"
        and run.method == "attention_parameter_matched"
    }
    assert matched == {
        "Qwen3-VL-2B-Instruct": (27, 54.0),
        "Qwen3-VL-8B-Instruct": (30, 60.0),
    }


def test_protocol_rejects_identity_and_scope_drift():
    protocol = load_protocol(PROTOCOL_PATH)

    bad_hash = deepcopy(protocol)
    bad_hash["split"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Split hash mismatch"):
        validate_protocol(bad_hash, REPO_ROOT)

    probes_enabled = deepcopy(protocol)
    probes_enabled["probes"]["included_in_canonical_rerun"] = True
    with pytest.raises(ValueError, match="Probes are deferred"):
        validate_protocol(probes_enabled, REPO_ROOT)

    extra_method = deepcopy(protocol)
    extra_method["methods"].append({"name": "probe"})
    with pytest.raises(ValueError, match="Canonical methods differ"):
        validate_protocol(extra_method, REPO_ROOT)



def test_matrix_commands_use_fixed_contracts_and_all_test_domains():
    protocol = load_protocol(PROTOCOL_PATH)
    runs = expand_runs(protocol)

    output_run = next(
        run
        for run in runs
        if run.model_tag == "Qwen3-VL-2B-Instruct"
        and run.source_domain == "d0"
        and run.method == "output_head"
    )
    output_command = matrix_runner.build_command(
        output_run,
        protocol,
        python="python",
        protocol_path=PROTOCOL_PATH,
        overwrite=False,
    )
    assert "--fixed_learning_rate" in output_command
    assert "--learning_rates" not in output_command
    assert output_command.count("--eval_domain") == 3
    assert output_run.model_revision in output_command

    matched_run = next(
        run
        for run in runs
        if run.model_tag == "Qwen3-VL-2B-Instruct"
        and run.source_domain == "d0"
        and run.method == "attention_parameter_matched"
    )
    matched_command = matrix_runner.build_command(
        matched_run,
        protocol,
        python="python",
        protocol_path=PROTOCOL_PATH,
        overwrite=False,
    )
    assert matched_command[matched_command.index("--lora_scope") + 1] == "attention"
    assert matched_command[matched_command.index("--lora_rank") + 1] == "27"
    assert matched_command[matched_command.index("--lora_alpha") + 1] == "54.0"
    assert (
        matched_command[matched_command.index("--expected_trainable_parameters") + 1]
        == "10838016"
    )
    assert all("probe" not in token.lower() for token in matched_command)



def test_raw_command_is_shared_per_model_and_uses_the_same_revision():
    protocol = load_protocol(PROTOCOL_PATH)
    model = protocol["models"][0]
    command = matrix_runner.build_raw_command(
        model,
        protocol,
        python="python",
        protocol_path=PROTOCOL_PATH,
        overwrite=False,
    )
    assert command.count("--eval_domain") == 3
    assert command[command.index("--model_revision") + 1] == model["revision"]
    assert command[command.index("--domain") + 1] == "d0"
    output = command[command.index("--output_dir") + 1]
    assert output.endswith("/Qwen3-VL-2B-Instruct/raw/seed_42")



def test_knockout_command_uses_selected_full_checkpoint_and_protocol():
    protocol = load_protocol(PROTOCOL_PATH)
    run = next(
        run
        for run in expand_runs(protocol)
        if run.model_tag == "Qwen3-VL-2B-Instruct"
        and run.source_domain == "d1"
        and run.method == "full_r16"
    )
    command = matrix_runner.build_knockout_command(
        run,
        protocol,
        python="python",
        protocol_path=PROTOCOL_PATH,
        overwrite=False,
    )
    assert command[command.index("--model_revision") + 1] == run.model_revision
    assert command[command.index("--train_distractor_groups") + 1] == "1"
    assert command[command.index("--protocol_file") + 1] == str(PROTOCOL_PATH)
    checkpoint = command[command.index("--lora_adapter") + 1]
    assert checkpoint.endswith(
        "/Qwen3-VL-2B-Instruct/d1/full_r16/seed_42/"
        "selected_checkpoint/lora_adapter.pt"
    )



def test_knockout_validator_requires_schema_and_cartesian_cells(tmp_path: Path):
    output = tmp_path / "knockout"
    output.mkdir()
    variants = [
        "full_lora_reproduced",
        "full_lora_no_attention",
        "full_lora_no_mlp",
    ]
    results = [
        {
            "variant": variant,
            "test_distractor_groups": domain,
        }
        for variant in variants
        for domain in range(3)
    ]
    summary = {
        "schema_version": matrix_runner.KNOCKOUT_SCHEMA_VERSION,
        "results": results,
    }
    (output / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (output / "run_manifest.json").write_text("{}", encoding="utf-8")
    rows = [
        {
            "variant": variant,
            "test_distractor_groups": str(domain),
            "id": f"{sample:06d}.png",
        }
        for variant in variants
        for domain in range(3)
        for sample in range(2)
    ]

    def write_predictions():
        with (output / "predictions.csv").open(
            "w",
            newline="",
            encoding="utf-8",
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["variant", "test_distractor_groups", "id"],
            )
            writer.writeheader()
            writer.writerows(rows)

    write_predictions()
    report = matrix_runner.validate_knockout_run(
        output,
        expected_test_per_domain=2,
    )
    assert report == {"n_predictions": 18, "n_summary_cells": 9}

    summary["schema_version"] = "wrong"
    (output / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        matrix_runner.validate_knockout_run(output, expected_test_per_domain=2)

    summary["schema_version"] = matrix_runner.KNOCKOUT_SCHEMA_VERSION
    (output / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    rows[0]["variant"] = "unexpected"
    write_predictions()
    with pytest.raises(ValueError, match="cells differ"):
        matrix_runner.validate_knockout_run(output, expected_test_per_domain=2)



def test_resume_and_overwrite_are_mutually_exclusive():
    args = type("Args", (), {"resume": True, "overwrite": True})()
    with pytest.raises(ValueError, match="mutually exclusive"):
        matrix_runner.execute(args)



def test_model_cache_validator_requires_exact_complete_snapshots(tmp_path: Path):
    protocol = load_protocol(PROTOCOL_PATH)
    hf_home = tmp_path / "hf"
    snapshots = []
    for model in protocol["models"]:
        snapshot = (
            hf_home
            / "hub"
            / f"models--{model['model_id'].replace('/', '--')}"
            / "snapshots"
            / model["revision"]
        )
        snapshot.mkdir(parents=True)
        for filename in (
            "config.json",
            "tokenizer_config.json",
            "preprocessor_config.json",
        ):
            (snapshot / filename).write_text("{}", encoding="utf-8")
        snapshots.append(snapshot)

    (snapshots[0] / "model.safetensors").write_bytes(b"weights")
    shards = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    (snapshots[1] / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "first": shards[0],
                    "second": shards[1],
                }
            }
        ),
        encoding="utf-8",
    )
    for shard in shards:
        (snapshots[1] / shard).write_bytes(b"weights")

    report = matrix_runner.validate_model_cache(protocol, hf_home)
    assert list(report) == [
        "Qwen3-VL-2B-Instruct",
        "Qwen3-VL-8B-Instruct",
    ]
    assert report["Qwen3-VL-8B-Instruct"]["weight_files"] == shards

    (snapshots[1] / shards[1]).unlink()
    with pytest.raises(ValueError, match="missing weight shards"):
        matrix_runner.validate_model_cache(protocol, hf_home)
