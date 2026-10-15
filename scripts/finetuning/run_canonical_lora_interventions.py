#!/usr/bin/env python3
"""Run or resume graded/layer interventions for both locked model checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
for candidate in (str(REPO_ROOT), str(SRC_DIR)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from genloss.artifacts import sha256_file
from genloss.run_artifacts import write_json_atomic

SCHEMA_VERSION = "canonical-lora-intervention-matrix-runner-v1"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_output(output_dir: Path) -> dict[str, int]:
    summary_path = output_dir / "summary.json"
    if not summary_path.is_file():
        raise ValueError("Intervention summary is missing")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("schema_version") != "canonical-lora-graded-layer-interventions-v1":
        raise ValueError("Intervention schema mismatch")
    with (output_dir / "predictions.csv").open(newline="", encoding="utf-8") as handle:
        predictions = list(csv.DictReader(handle))
    with (output_dir / "summary.csv").open(newline="", encoding="utf-8") as handle:
        cells = list(csv.DictReader(handle))
    if len(predictions) != 18 * 3 * 360:
        raise ValueError(f"Expected 19440 predictions, got {len(predictions)}")
    if len(cells) != 18 * 3:
        raise ValueError(f"Expected 54 summary cells, got {len(cells)}")
    keys = [
        (row["variant"], row["target_domain"], row["id"]) for row in predictions
    ]
    if len(keys) != len(set(keys)):
        raise ValueError("Intervention prediction keys are not unique")
    return {"n_predictions": len(predictions), "n_cells": len(cells)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol_file",
        default="configs/finetuning/canonical_lora_extension_v1.json",
    )
    parser.add_argument("--model_tag", action="append")
    parser.add_argument("--eval_batch_size", type=int, default=8)
    args = parser.parse_args()

    protocol_path = (REPO_ROOT / args.protocol_file).resolve()
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("schema_version") != "canonical-lora-counting-extension-v1":
        raise ValueError("Unexpected extension protocol")
    allowed = [row["model_tag"] for row in protocol["models"]]
    requested = args.model_tag or allowed
    unknown = sorted(set(requested) - set(allowed))
    if unknown:
        raise ValueError(f"Unknown model tags: {unknown}")
    models = [row for row in protocol["models"] if row["model_tag"] in requested]

    root = REPO_ROOT / protocol["output_root"] / "interventions"
    root.mkdir(parents=True, exist_ok=True)
    state_path = root / "execution_state.json"
    state: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "protocol": str(protocol_path.relative_to(REPO_ROOT)),
        "protocol_sha256": sha256_file(protocol_path),
        "started_utc": utc_now(),
        "updated_utc": utc_now(),
        "single_training_seed": True,
        "runs": [],
    }
    environment = os.environ.copy()
    environment.update(
        {
            "HF_HOME": str(REPO_ROOT / ".hf_cache"),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "CUDA_VISIBLE_DEVICES": environment.get("CUDA_VISIBLE_DEVICES", "0"),
        }
    )
    evaluator = REPO_ROOT / "scripts/finetuning/evaluate_lora_scaling_layers.py"
    for spec in models:
        model_tag = spec["model_tag"]
        output_dir = root / model_tag / "d2_full_r16" / "seed_42"
        adapter = (
            REPO_ROOT
            / "results/canonical_lora_v1"
            / model_tag
            / "d2/full_r16/seed_42/selected_checkpoint/lora_adapter.pt"
        )
        record: dict[str, Any] = {
            "model_tag": model_tag,
            "output_dir": str(output_dir.relative_to(REPO_ROOT)),
            "adapter": str(adapter.relative_to(REPO_ROOT)),
            "started_utc": utc_now(),
        }
        state["runs"].append(record)
        if (output_dir / "summary.json").is_file():
            record.update(
                {
                    "status": "skipped_validated_complete",
                    "validation": validate_output(output_dir),
                    "completed_utc": utc_now(),
                }
            )
            state["updated_utc"] = utc_now()
            write_json_atomic(state_path, state)
            print(f"SKIP validated {model_tag}", flush=True)
            continue
        if output_dir.exists():
            record.update(
                {"status": "blocked_incomplete_output", "completed_utc": utc_now()}
            )
            state["updated_utc"] = utc_now()
            write_json_atomic(state_path, state)
            raise RuntimeError(f"Incomplete output exists at {output_dir}")

        command = [
            sys.executable,
            str(evaluator),
            "--protocol_file",
            str(protocol_path),
            "--model_id",
            spec["model_id"],
            "--model_revision",
            spec["revision"],
            "--lora_adapter",
            str(adapter),
            "--output_dir",
            str(output_dir),
            "--eval_batch_size",
            str(args.eval_batch_size),
        ]
        record.update({"command": command, "status": "running"})
        state["updated_utc"] = utc_now()
        write_json_atomic(state_path, state)
        print(f"RUN {model_tag}", flush=True)
        result = subprocess.run(command, cwd=REPO_ROOT, env=environment, check=False)
        record["return_code"] = result.returncode
        if result.returncode != 0:
            record.update({"status": "failed", "completed_utc": utc_now()})
            state["updated_utc"] = utc_now()
            write_json_atomic(state_path, state)
            raise RuntimeError(f"Intervention evaluator failed for {model_tag}")
        record.update(
            {
                "status": "completed",
                "validation": validate_output(output_dir),
                "summary_sha256": sha256_file(output_dir / "summary.json"),
                "predictions_sha256": sha256_file(output_dir / "predictions.csv"),
                "completed_utc": utc_now(),
            }
        )
        state["updated_utc"] = utc_now()
        write_json_atomic(state_path, state)

    state.update({"status": "completed", "completed_utc": utc_now(), "updated_utc": utc_now()})
    write_json_atomic(state_path, state)
    print(f"Wrote completed intervention state to {state_path}", flush=True)


if __name__ == "__main__":
    main()
