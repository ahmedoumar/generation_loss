#!/usr/bin/env python3
"""Run or resume the locked fixed-budget schedule matrix sequentially.

Completed, validated cells are skipped. Any incomplete output directory causes
a fail-closed stop; it is never overwritten implicitly.
"""

from __future__ import annotations

import argparse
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
from scripts.finetuning.train_lora_schedule import validate_completed_output

SCHEMA_VERSION = "canonical-lora-schedule-matrix-runner-v1"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_protocol(path: Path) -> dict[str, Any]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("schema_version") != "canonical-lora-counting-extension-v1":
        raise ValueError("Unexpected extension protocol schema")
    if protocol.get("status") != "locked_before_extension_execution":
        raise ValueError("Extension protocol is not locked")
    return protocol


def selected(values: list[str] | None, allowed: list[str], label: str) -> list[str]:
    if not values:
        return allowed
    unknown = sorted(set(values) - set(allowed))
    if unknown:
        raise ValueError(f"Unknown {label}: {unknown}")
    return [value for value in allowed if value in values]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol_file",
        default="configs/finetuning/canonical_lora_extension_v1.json",
    )
    parser.add_argument("--model_tag", action="append")
    parser.add_argument("--schedule_name", action="append")
    parser.add_argument("--eval_batch_size", type=int, default=8)
    args = parser.parse_args()

    protocol_path = (REPO_ROOT / args.protocol_file).resolve()
    protocol = load_protocol(protocol_path)
    models = protocol["models"]
    allowed_models = [row["model_tag"] for row in models]
    allowed_schedules = list(protocol["schedule_training"]["new_arms"])
    model_tags = selected(args.model_tag, allowed_models, "model tags")
    schedule_names = selected(args.schedule_name, allowed_schedules, "schedules")
    result_root = REPO_ROOT / protocol["output_root"] / "training"
    result_root.mkdir(parents=True, exist_ok=True)
    state_path = result_root / "execution_state.json"
    state = {
        "schema_version": SCHEMA_VERSION,
        "protocol": str(protocol_path.relative_to(REPO_ROOT)),
        "protocol_sha256": sha256_file(protocol_path),
        "started_utc": utc_now(),
        "updated_utc": utc_now(),
        "single_training_seed": True,
        "runs": [],
    }

    by_tag = {row["model_tag"]: row for row in models}
    environment = os.environ.copy()
    environment.update(
        {
            "HF_HOME": str(REPO_ROOT / ".hf_cache"),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "CUDA_VISIBLE_DEVICES": environment.get("CUDA_VISIBLE_DEVICES", "0"),
        }
    )
    trainer = REPO_ROOT / "scripts/finetuning/train_lora_schedule.py"
    for model_tag in model_tags:
        spec = by_tag[model_tag]
        for schedule_name in schedule_names:
            output_dir = result_root / model_tag / schedule_name / "seed_42"
            record = {
                "model_tag": model_tag,
                "model_id": spec["model_id"],
                "schedule_name": schedule_name,
                "output_dir": str(output_dir.relative_to(REPO_ROOT)),
                "started_utc": utc_now(),
            }
            state["runs"].append(record)
            if (output_dir / "summary.json").is_file():
                validation = validate_completed_output(
                    output_dir, schedule_name=schedule_name
                )
                record.update(
                    {
                        "status": "skipped_validated_complete",
                        "validation": validation,
                        "completed_utc": utc_now(),
                    }
                )
                print(f"SKIP validated {model_tag} {schedule_name}", flush=True)
                state["updated_utc"] = utc_now()
                write_json_atomic(state_path, state)
                continue
            if output_dir.exists():
                record.update(
                    {
                        "status": "blocked_incomplete_output",
                        "completed_utc": utc_now(),
                    }
                )
                state["updated_utc"] = utc_now()
                write_json_atomic(state_path, state)
                raise RuntimeError(
                    f"Incomplete output exists at {output_dir}; inspect it explicitly"
                )

            command = [
                sys.executable,
                str(trainer),
                "--protocol_file",
                str(protocol_path),
                "--model_id",
                spec["model_id"],
                "--model_revision",
                spec["revision"],
                "--schedule_name",
                schedule_name,
                "--output_dir",
                str(output_dir),
                "--eval_batch_size",
                str(args.eval_batch_size),
            ]
            record["command"] = command
            record["status"] = "running"
            state["updated_utc"] = utc_now()
            write_json_atomic(state_path, state)
            print(f"RUN {model_tag} {schedule_name}", flush=True)
            result = subprocess.run(
                command,
                cwd=REPO_ROOT,
                env=environment,
                check=False,
            )
            record["return_code"] = result.returncode
            if result.returncode != 0:
                record.update({"status": "failed", "completed_utc": utc_now()})
                state["updated_utc"] = utc_now()
                write_json_atomic(state_path, state)
                raise RuntimeError(
                    f"Trainer failed for {model_tag} {schedule_name} "
                    f"with code {result.returncode}"
                )
            validation = validate_completed_output(
                output_dir, schedule_name=schedule_name
            )
            record.update(
                {
                    "status": "completed",
                    "validation": validation,
                    "summary_sha256": sha256_file(output_dir / "summary.json"),
                    "predictions_sha256": sha256_file(output_dir / "predictions.csv"),
                    "completed_utc": utc_now(),
                }
            )
            state["updated_utc"] = utc_now()
            write_json_atomic(state_path, state)

    state["status"] = "completed"
    state["completed_utc"] = utc_now()
    state["updated_utc"] = utc_now()
    write_json_atomic(state_path, state)
    print(f"Wrote completed execution state to {state_path}", flush=True)


if __name__ == "__main__":
    main()
