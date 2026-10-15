from __future__ import annotations

import csv
from pathlib import Path

import pytest

from genloss.run_artifacts import (
    RUN_SCHEMA_VERSION,
    validate_canonical_run,
    write_json_atomic,
    write_jsonl_atomic,
)


PREDICTION_FIELDS = [
    "id",
    "domain",
    "split",
    "true_answer",
    "predicted_answer",
    "correct",
    "model_response",
]


def build_run(root: Path) -> None:
    root.mkdir()
    write_json_atomic(root / "manifest.json", {"schema_version": RUN_SCHEMA_VERSION})
    write_json_atomic(root / "summary.json", {"schema_version": RUN_SCHEMA_VERSION})
    write_jsonl_atomic(
        root / "metrics.jsonl",
        [
            {"event": "run", "status": "started"},
            {"event": "train_step", "step": 1, "loss": 1.5},
            {"event": "validation", "epoch": 1, "accuracy": 0.5},
        ],
    )
    with (root / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        writer.writerow(
            {
                "id": "000001.png",
                "domain": "d0",
                "split": "test",
                "true_answer": 2,
                "predicted_answer": 2,
                "correct": 1,
                "model_response": "2",
            }
        )
    checkpoint = root / "selected_checkpoint"
    checkpoint.mkdir()
    (checkpoint / "adapter.pt").write_bytes(b"checkpoint")


def test_canonical_run_validation_and_atomic_writers(tmp_path: Path):
    run = tmp_path / "run"
    build_run(run)
    inventory = validate_canonical_run(run)
    assert inventory["n_metric_events"] == 3
    assert inventory["n_predictions"] == 1
    assert set(inventory["artifacts"]) == {
        "manifest",
        "metrics",
        "predictions",
        "summary",
        "selected_checkpoint",
    }
    assert not list(run.glob(".*.tmp"))


def test_canonical_run_rejects_missing_checkpoint(tmp_path: Path):
    run = tmp_path / "run"
    build_run(run)
    (run / "selected_checkpoint" / "adapter.pt").unlink()
    with pytest.raises(ValueError, match="selected checkpoint"):
        validate_canonical_run(run)


def test_canonical_run_rejects_duplicate_prediction_keys(tmp_path: Path):
    run = tmp_path / "run"
    build_run(run)
    with (run / "predictions.csv").open("a", encoding="utf-8") as handle:
        handle.write("000001.png,d0,test,2,2,1,2\n")
    with pytest.raises(ValueError, match="duplicate"):
        validate_canonical_run(run)



def test_canonical_run_requires_every_declared_domain_cell(tmp_path: Path):
    run = tmp_path / "run"
    build_run(run)
    validate_canonical_run(
        run,
        expected_test_domains=["d0"],
        expected_test_per_domain=1,
    )
    with pytest.raises(ValueError, match="Test prediction domains differ"):
        validate_canonical_run(
            run,
            expected_test_domains=["d0", "d1"],
            expected_test_per_domain=1,
        )


def test_canonical_run_requires_exact_source_validation_cell(tmp_path: Path):
    run = tmp_path / "run"
    build_run(run)
    with (run / "predictions.csv").open("a", encoding="utf-8") as handle:
        handle.write("000002.png,d0,val,3,3,1,3\n")
    validate_canonical_run(
        run,
        expected_test_domains=["d0"],
        expected_test_per_domain=1,
        expected_validation=("d0", 1),
    )
    with pytest.raises(ValueError, match="Validation predictions"):
        validate_canonical_run(
            run,
            expected_test_domains=["d0"],
            expected_test_per_domain=1,
            expected_validation=("d1", 1),
        )
