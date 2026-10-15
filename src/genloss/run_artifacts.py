"""Canonical artifact schema for robust counting adaptation runs.

The legacy files remain supported for historical analyses. New canonical runs
also emit this compact, method-independent evidence surface so training curves,
predictions, summaries, and selected checkpoints can be validated uniformly.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from genloss.artifacts import sha256_file, sha256_tree

RUN_SCHEMA_VERSION = "counting-adaptation-run-v1"
REQUIRED_PREDICTION_FIELDS = frozenset(
    {
        "id",
        "domain",
        "split",
        "true_answer",
        "predicted_answer",
        "correct",
        "model_response",
    }
)


def write_json_atomic(path: str | Path, payload: Mapping[str, Any]) -> None:
    """Write JSON through a sibling temporary file and atomically replace it."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(dict(payload), handle, indent=2)
        handle.write("\n")
    temporary.replace(destination)


def write_jsonl_atomic(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """Write newline-delimited metrics atomically."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), sort_keys=True))
            handle.write("\n")
    temporary.replace(destination)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            rows.append(payload)
    return rows


def validate_canonical_run(
    run_dir: str | Path,
    *,
    require_checkpoint: bool = True,
    expected_test_domains: Iterable[str] | None = None,
    expected_test_per_domain: int | None = None,
    expected_validation: tuple[str, int] | None = None,
) -> dict[str, Any]:
    """Fail closed on an incomplete or internally inconsistent canonical run."""

    root = Path(run_dir)
    required = {
        "manifest": root / "manifest.json",
        "metrics": root / "metrics.jsonl",
        "predictions": root / "predictions.csv",
        "summary": root / "summary.json",
    }
    missing = [name for name, path in required.items() if not path.is_file()]
    if missing:
        raise ValueError(f"Canonical run {root} is missing artifacts: {missing}")

    manifest = json.loads(required["manifest"].read_text(encoding="utf-8"))
    summary = json.loads(required["summary"].read_text(encoding="utf-8"))
    for name, payload in (("manifest", manifest), ("summary", summary)):
        if payload.get("schema_version") != RUN_SCHEMA_VERSION:
            raise ValueError(
                f"{name} schema mismatch: {payload.get('schema_version')!r}; "
                f"expected {RUN_SCHEMA_VERSION!r}"
            )

    metrics = read_jsonl(required["metrics"])
    if not metrics:
        raise ValueError(f"Canonical run {root} has no metric events")
    for index, row in enumerate(metrics):
        if row.get("event") not in {"train_step", "validation", "run"}:
            raise ValueError(f"metrics row {index} has an unknown event: {row.get('event')!r}")

    with required["predictions"].open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        missing_fields = sorted(REQUIRED_PREDICTION_FIELDS - fields)
        if missing_fields:
            raise ValueError(f"predictions.csv is missing fields: {missing_fields}")
        predictions = list(reader)
    if not predictions:
        raise ValueError(f"Canonical run {root} has no predictions")
    keys = [(row["domain"], row["split"], row["id"]) for row in predictions]
    if len(keys) != len(set(keys)):
        raise ValueError("predictions.csv contains duplicate domain/split/id rows")

    if (expected_test_domains is None) != (expected_test_per_domain is None):
        raise ValueError(
            "expected_test_domains and expected_test_per_domain must be set together"
        )
    if expected_test_domains is not None:
        expected_domains = tuple(expected_test_domains)
        if not expected_domains or len(set(expected_domains)) != len(expected_domains):
            raise ValueError("Expected test domains must be nonempty and unique")
        if expected_test_per_domain is None or expected_test_per_domain <= 0:
            raise ValueError("Expected test size must be positive")
        test_rows = [row for row in predictions if row["split"] == "test"]
        observed_domains = {row["domain"] for row in test_rows}
        if observed_domains != set(expected_domains):
            raise ValueError(
                "Test prediction domains differ: "
                f"{sorted(observed_domains)} != {sorted(expected_domains)}"
            )
        for domain in expected_domains:
            count = sum(row["domain"] == domain for row in test_rows)
            if count != expected_test_per_domain:
                raise ValueError(
                    f"Test domain {domain} has {count} predictions; "
                    f"expected {expected_test_per_domain}"
                )
        non_test_rows = [row for row in predictions if row["split"] != "test"]
        if expected_validation is None:
            if non_test_rows:
                raise ValueError("Unexpected non-test predictions in evaluation-only run")
        else:
            validation_domain, validation_size = expected_validation
            invalid = [
                row
                for row in non_test_rows
                if row["split"] != "val" or row["domain"] != validation_domain
            ]
            if invalid or len(non_test_rows) != validation_size:
                raise ValueError(
                    "Validation predictions must contain exactly "
                    f"{validation_size} rows for {validation_domain}"
                )

    checkpoint_dir = root / "selected_checkpoint"
    if require_checkpoint and (
        not checkpoint_dir.is_dir()
        or not any(path.is_file() for path in checkpoint_dir.rglob("*"))
    ):
        raise ValueError(f"Canonical run {root} has no selected checkpoint")

    inventory = {
        name: {"path": str(path), "sha256": sha256_file(path)}
        for name, path in required.items()
    }
    if checkpoint_dir.is_dir():
        inventory["selected_checkpoint"] = {
            "path": str(checkpoint_dir),
            "sha256": sha256_tree(checkpoint_dir),
        }
    return {
        "schema_version": RUN_SCHEMA_VERSION,
        "n_metric_events": len(metrics),
        "n_predictions": len(predictions),
        "artifacts": inventory,
    }
