"""Authenticated batch-context plans for strict bare-integer counting traces.

Qwen3-VL uses left padding and its finite-answer scores are measurably sensitive
to batch composition. The primary readout protocol therefore reconstructs the
exact contiguous batches used by trace collection. This module contains no
model code; it validates and hashes the immutable row/batch plan shared by the
legal, native-lens, and tuned-lens scorers.

The ``COUNTING_*`` API is the sole active protocol. Every validator fails
closed against the registered canonical trace, split, source, and runtime
identity.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from genloss.artifacts import sha256_file
from genloss.source_provenance import (
    AuthenticatedSource,
    PINNED_SNAPSHOT_MANIFEST_PATH,
    PINNED_SNAPSHOT_MANIFEST_SHA256,
    SourceProvenanceError,
    resolve_pinned_source,
)


COUNTING_BATCH_PROTOCOL = "counting_bias_original_trace_batch"
COUNTING_BATCH_ONE_PROTOCOL = "counting_bias_batch_one_sensitivity"
COUNTING_REQUIRED_BATCH_SIZE = 4
COUNTING_REQUIRED_RESPONSE_COUNT = 1800
COUNTING_REQUIRED_TEST_COUNT = 360
COUNTING_BATCH_PLAN_SCHEMA = "counting-bias-batch-plan-v1"
COUNTING_REPRODUCTION_GATE_SCHEMA = "counting-bias-batch-reproduction-v1"
COUNTING_PRIMARY_BATCH_MODE = "original_trace_batches"
COUNTING_BATCH_ONE_MODE = "batch_one_sensitivity"
COUNTING_BATCH_MODES = (
    COUNTING_PRIMARY_BATCH_MODE,
    COUNTING_BATCH_ONE_MODE,
)


def canonical_json_sha256(value: Any) -> str:
    """Hash a JSON value with a stable, whitespace-independent encoding."""

    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_hashed_path_entry(
    entry: Any,
    expected_path: Path,
    *,
    context: str,
    path_base: Path | None = None,
) -> Path:
    """Require a manifest-style ``{path, sha256}`` entry to match a live file."""

    expected = expected_path.resolve()
    if not expected.is_file():
        raise FileNotFoundError(expected)
    if not isinstance(entry, dict):
        raise ValueError(f"Missing hashed path entry for {context}")
    raw_path = entry.get("path")
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError(f"Malformed path for {context}: {raw_path!r}")
    recorded = Path(raw_path)
    if not recorded.is_absolute() and path_base is not None:
        recorded = path_base / recorded
    recorded = recorded.resolve()
    recorded_resolved = entry.get("resolved_path")
    if recorded_resolved is not None and (
        not isinstance(recorded_resolved, str)
        or Path(recorded_resolved).resolve() != expected
    ):
        raise ValueError(
            f"Resolved-path mismatch for {context}: {recorded_resolved!r}"
        )
    observed_hash = sha256_file(expected)
    if recorded != expected or entry.get("sha256") != observed_hash:
        raise ValueError(
            f"Authenticated file mismatch for {context}: "
            f"expected_path={expected}, recorded_path={recorded}, "
            f"expected_sha256={observed_hash}, recorded_sha256={entry.get('sha256')!r}"
        )
    return expected


def _authenticate_current_live_source(
    entry: dict[str, Any],
    candidate: Path,
    *,
    repo_root: Path,
    logical_path: str,
    context: str,
) -> AuthenticatedSource:
    """Read one newly registered current source exactly once."""

    expected = candidate.resolve()
    if candidate != expected or not expected.is_file():
        raise ValueError(
            f"Current source path is missing, non-canonical, or symlinked for {context}: "
            f"{candidate}"
        )
    raw_path = entry.get("path")
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError(f"Malformed current source path for {context}: {raw_path!r}")
    recorded = Path(raw_path)
    if not recorded.is_absolute():
        recorded = repo_root / recorded
    if recorded.resolve() != expected:
        raise ValueError(
            f"Current source substitution for {context}: "
            f"expected={expected}, recorded={recorded}"
        )
    raw_resolved = entry.get("resolved_path")
    if (
        raw_resolved is not None
        and (
            not isinstance(raw_resolved, str)
            or Path(raw_resolved).resolve() != expected
        )
    ):
        raise ValueError(
            f"Current source resolved-path mismatch for {context}: {raw_resolved!r}"
        )
    try:
        content_bytes = expected.read_bytes()
    except OSError as exc:
        raise ValueError(
            f"Could not read current source bytes for {context}: {expected}"
        ) from exc
    digest = hashlib.sha256(content_bytes).hexdigest()
    if entry.get("sha256") != digest:
        raise ValueError(
            f"Current source hash mismatch for {context}: "
            f"expected={digest}, recorded={entry.get('sha256')!r}"
        )
    return AuthenticatedSource(
        route="live",
        logical_path=logical_path,
        authenticated_path=expected,
        content_bytes=content_bytes,
        sha256=digest,
        size_bytes=len(content_bytes),
        manifest_sha256=PINNED_SNAPSHOT_MANIFEST_SHA256,
    )


def authenticate_source_path_entry(
    entry: Any,
    expected_path: Path,
    *,
    repo_root: Path,
    context: str,
    allow_current_live: bool = False,
) -> AuthenticatedSource:
    """Authenticate a snapshot identity or an explicitly allowed current source.

    Current-live fallback is permitted only after the pinned snapshot manifest
    authenticates successfully and reports that the requested identity is new.
    """

    if not isinstance(entry, dict):
        raise ValueError(f"Missing hashed source entry for {context}")
    observed_fields = set(entry)
    allowed_fields = (
        {"path", "sha256"},
        {"path", "resolved_path", "sha256"},
    )
    if observed_fields not in allowed_fields:
        raise ValueError(
            f"Malformed hashed source entry for {context}: "
            f"observed_fields={sorted(str(field) for field in observed_fields)}"
        )

    root = repo_root.resolve()
    candidate = Path(expected_path)
    if not candidate.is_absolute():
        candidate = root / candidate
    try:
        logical_path = candidate.relative_to(root).as_posix()
    except ValueError as exc:
        raise ValueError(
            f"Historical source for {context} is outside repo_root: {candidate}"
        ) from exc

    source_record = {"path": entry.get("path")}
    if "resolved_path" in entry:
        source_record["resolved_path"] = entry["resolved_path"]
    try:
        source = resolve_pinned_source(
            repo_root=root,
            logical_path=logical_path,
            expected_sha256=entry.get("sha256"),
            source_record=source_record,
        )
    except SourceProvenanceError as exc:
        if not allow_current_live or not str(exc).startswith(
            "Unregistered logical-path/SHA-256 source identity:"
        ):
            raise ValueError(
                f"Historical source authentication failed for {context}: {exc}"
            ) from exc
        source = _authenticate_current_live_source(
            entry,
            candidate,
            repo_root=root,
            logical_path=logical_path,
            context=context,
        )

    content_sha256 = hashlib.sha256(source.content_bytes).hexdigest()
    if (
        content_sha256 != source.sha256
        or len(source.content_bytes) != source.size_bytes
    ):
        raise ValueError(f"Authenticated content bytes failed for {context}")
    return source


def validate_counting_reproduction_gate(
    gate_path: Path,
    *,
    repo_root: Path,
    scorer_source: Path,
    expected_results_root: Path | None = None,
) -> dict[str, Any]:
    """Validate the active collector-identical batch-reproduction gate.

    The trace location must live below the caller's canonical results root and
    use the frozen ``count_answer`` prompt. Data, tensors, and model configuration
    remain exact-live inputs; historical code and protocol records are resolved
    through the pinned immutable source snapshot.
    """

    repo_root = repo_root.resolve()
    gate_path = gate_path.resolve()
    if not gate_path.is_file():
        raise FileNotFoundError(gate_path)
    payload = json.loads(gate_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Reproduction gate root must be an object: {gate_path}")
    expected_ids = [f"{index:06d}.png" for index in range(COUNTING_REQUIRED_BATCH_SIZE)]
    if (
        payload.get("schema_version") != COUNTING_REPRODUCTION_GATE_SCHEMA
        or payload.get("status") != "passed"
        or payload.get("protocol_name") != COUNTING_BATCH_PROTOCOL
        or payload.get("prompt_protocol_name") != "counting_bias_bare_integer"
        or payload.get("prompt_name") != "count_answer"
        or payload.get("model_id") != "Qwen/Qwen3-VL-2B-Instruct"
        or payload.get("trace_batch_index") != 0
        or payload.get("trace_batch_ids") != expected_ids
        or payload.get("source_trace_batch_size") != COUNTING_REQUIRED_BATCH_SIZE
        or payload.get("source_trace_response_count") != COUNTING_REQUIRED_RESPONSE_COUNT
        or payload.get("loaded_dtype") != "bfloat16"
    ):
        raise ValueError(f"Invalid canonical collector-identical gate identity: {gate_path}")

    comparison = payload.get("comparison")
    if not isinstance(comparison, dict):
        raise ValueError(f"Canonical reproduction comparison is missing: {gate_path}")
    layer_count = comparison.get("n_hidden_layers_including_embedding")
    expected_comparisons = (
        COUNTING_REQUIRED_BATCH_SIZE * layer_count
        if isinstance(layer_count, int) and layer_count > 0
        else None
    )
    if (
        comparison.get("n_examples") != COUNTING_REQUIRED_BATCH_SIZE
        or comparison.get("n_prompt_final_tensor_comparisons") != expected_comparisons
        or comparison.get("exact_tensor_matches") != expected_comparisons
        or comparison.get("max_abs_diff") != 0.0
        or comparison.get("mean_abs_diff") != 0.0
        or comparison.get("mismatch_preview") != []
        or not isinstance(comparison.get("n_compared_scalar_elements"), int)
        or comparison["n_compared_scalar_elements"] <= 0
        or not isinstance(comparison.get("prompt_final_token_indices"), list)
        or len(comparison["prompt_final_token_indices"]) != COUNTING_REQUIRED_BATCH_SIZE
        or not all(
            isinstance(value, int) and value >= 0
            for value in comparison["prompt_final_token_indices"]
        )
    ):
        raise ValueError(f"Invalid canonical collector-identical comparison: {gate_path}")

    input_shapes = payload.get("input_shapes")
    required_shape_names = {
        "attention_mask",
        "image_grid_thw",
        "input_ids",
        "mm_token_type_ids",
        "pixel_values",
    }
    if not isinstance(input_shapes, dict) or set(input_shapes) != required_shape_names:
        raise ValueError(f"Canonical reproduction input-shape registry changed: {gate_path}")
    for name, shape in input_shapes.items():
        if (
            not isinstance(shape, list)
            or not shape
            or not all(isinstance(value, int) and value > 0 for value in shape)
        ):
            raise ValueError(f"Invalid input shape for {name}: {shape!r}")
    for name in ("attention_mask", "image_grid_thw", "input_ids", "mm_token_type_ids"):
        if input_shapes[name][0] != COUNTING_REQUIRED_BATCH_SIZE:
            raise ValueError(f"Input batch dimension changed for {name}: {input_shapes[name]!r}")

    raw_trace = payload.get("trace")
    if not isinstance(raw_trace, str) or not raw_trace:
        raise ValueError("Canonical reproduction gate trace path is missing")
    trace_path = Path(raw_trace)
    if not trace_path.is_absolute():
        trace_path = repo_root / trace_path
    trace_path = trace_path.resolve()
    if expected_results_root is not None:
        try:
            relative_trace = trace_path.relative_to(expected_results_root.resolve())
        except ValueError as exc:
            raise ValueError(
                f"Canonical reproduction trace escapes results root: {trace_path}"
            ) from exc
        if "traces" not in relative_trace.parts:
            raise ValueError(f"Canonical reproduction trace is not a trace leaf: {trace_path}")
    trace_parts = trace_path.parts
    if len(trace_parts) < 2 or trace_parts[-2:] != ("count_answer", "seed_42"):
        raise ValueError(f"Canonical reproduction trace identity changed: {trace_path}")

    snapshot = payload.get("model_snapshot_provenance")
    raw_snapshot = payload.get("model_snapshot")
    if not isinstance(snapshot, dict) or not isinstance(raw_snapshot, str):
        raise ValueError("Canonical gate model snapshot provenance is missing")
    snapshot_path = Path(raw_snapshot).resolve()
    if (
        not snapshot_path.is_dir()
        or snapshot.get("revision") != snapshot_path.name
        or Path(str(snapshot.get("path", ""))).resolve() != snapshot_path
    ):
        raise ValueError("Canonical gate model snapshot identity changed")
    inventory_entries = snapshot.get("inventory_entries")
    if (
        not isinstance(inventory_entries, list)
        or snapshot.get("inventory_sha256") != canonical_json_sha256(inventory_entries)
    ):
        raise ValueError("Canonical gate model snapshot inventory hash mismatch")
    snapshot_config = snapshot.get("config")
    if not isinstance(snapshot_config, dict):
        raise ValueError("Canonical gate model config record is missing")

    inputs = payload.get("inputs")
    required_names = {
        "trace_run_metadata",
        "trace_responses",
        "trace_hidden_states",
        "legal_scorer_source",
        "batch_context_source",
        "prompt_renderer",
        "canonical_protocol_amendment",
        "trace_collector_source",
        "model_config",
        "verifier_source",
    }
    allowed_input_names = (
        required_names,
        required_names | {"source_snapshot_manifest"},
    )
    if not isinstance(inputs, dict) or set(inputs) not in allowed_input_names:
        raise ValueError(f"Canonical reproduction gate input registry mismatch: {gate_path}")
    if payload.get("inputs_provenance_sha256") != canonical_json_sha256(inputs):
        raise ValueError("Canonical reproduction gate input provenance hash mismatch")
    expected_live_inputs = {
        "trace_run_metadata": trace_path / "run_metadata.json",
        "trace_responses": trace_path / "responses.json",
        "trace_hidden_states": trace_path / "hidden_states.pt",
        "model_config": snapshot_path / "config.json",
    }
    expected_source_inputs = {
        "legal_scorer_source": scorer_source,
        "batch_context_source": repo_root / "src/genloss/batch_context.py",
        "prompt_renderer": repo_root / "src/genloss/prompts.py",
        "canonical_protocol_amendment": (
            repo_root
            / "docs/preregistration_amendments/2026-07-27_canonical_protocol_consolidation.md"
        ),
        "trace_collector_source": repo_root / "scripts/probing/collect_traces.py",
        "verifier_source": repo_root / "scripts/probing/verify_counting_batch_reproduction.py",
    }
    allow_current_sources = "source_snapshot_manifest" in inputs
    for name, path in expected_source_inputs.items():
        authenticate_source_path_entry(
            inputs.get(name),
            path,
            repo_root=repo_root,
            context=f"canonical reproduction gate input {name}",
            allow_current_live=allow_current_sources,
        )
    for name, path in expected_live_inputs.items():
        validate_hashed_path_entry(
            inputs.get(name),
            path,
            context=f"canonical reproduction gate input {name}",
            path_base=repo_root,
        )
    if "source_snapshot_manifest" in inputs:
        snapshot_manifest_path = repo_root / PINNED_SNAPSHOT_MANIFEST_PATH
        validate_hashed_path_entry(
            inputs["source_snapshot_manifest"],
            snapshot_manifest_path,
            context="canonical source snapshot manifest",
            path_base=repo_root,
        )
        if (
            inputs["source_snapshot_manifest"].get("sha256")
            != PINNED_SNAPSHOT_MANIFEST_SHA256
        ):
            raise ValueError("Canonical source snapshot manifest pin changed")
    if inputs["model_config"] != snapshot_config:
        raise ValueError("Canonical model config input and snapshot records disagree")

    runtime = payload.get("runtime")
    if not isinstance(runtime, dict):
        raise ValueError("Canonical reproduction runtime provenance is missing")
    runtime_core = {key: value for key, value in runtime.items() if key != "sha256"}
    required_runtime = (
        "python_version",
        "torch_version",
        "transformers_version",
        "parameter_dtype",
        "parameter_device",
        "attention_implementation",
    )
    if (
        runtime.get("sha256") != canonical_json_sha256(runtime_core)
        or runtime.get("parameter_dtype") != "torch.bfloat16"
        or any(not isinstance(runtime.get(field), str) or not runtime[field] for field in required_runtime)
    ):
        raise ValueError("Canonical reproduction runtime provenance is invalid")
    verifier = payload.get("verifier")
    if not isinstance(verifier, dict) or verifier.get("source") != inputs["verifier_source"]:
        raise ValueError("Canonical reproduction verifier source record mismatch")
    normalized_cli = verifier.get("normalized_cli")
    if (
        not isinstance(normalized_cli, list)
        or not all(isinstance(value, str) for value in normalized_cli)
        or verifier.get("normalized_cli_sha256") != canonical_json_sha256(normalized_cli)
    ):
        raise ValueError("Canonical reproduction normalized CLI provenance is invalid")
    return payload

def trace_batch_plan_key(trace_dir: Path, trace_root: Path) -> str:
    """Return the stable trace-relative key used in every plan artifact."""

    parts = trace_dir.resolve().relative_to(trace_root.resolve()).parts
    if len(parts) != 4:
        raise ValueError(
            "Expected trace path <model>/<task>/<prompt>/seed_<n>, got "
            f"{trace_dir}"
        )
    return "/".join(parts)


def _required_int(value: Any, *, field: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be an integer, got {value!r}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be an integer, got {value!r}") from exc
    return parsed


def _validate_full_trace(
    metadata: dict[str, Any],
    ordered_rows: list[dict[str, Any]],
    *,
    protocol_name: str = COUNTING_BATCH_PROTOCOL,
    required_batch_size: int = COUNTING_REQUIRED_BATCH_SIZE,
    required_response_count: int = COUNTING_REQUIRED_RESPONSE_COUNT,
) -> list[str]:
    observed_batch_size = _required_int(
        metadata.get("batch_size"), field="run_metadata.batch_size"
    )
    if observed_batch_size != required_batch_size:
        raise ValueError(
            f"{protocol_name} requires run_metadata.batch_size="
            f"{required_batch_size}; observed={observed_batch_size}"
        )
    for field in ("n_requested", "n_hidden_states"):
        observed = _required_int(metadata.get(field), field=f"run_metadata.{field}")
        if observed != required_response_count:
            raise ValueError(
                f"{protocol_name} requires {field}="
                f"{required_response_count}; observed={observed}"
            )
    if len(ordered_rows) != required_response_count:
        raise ValueError(
            f"{protocol_name} requires exactly "
            f"{required_response_count} persisted response rows; "
            f"observed={len(ordered_rows)}"
        )
    response_ids = [str(row.get("id")) for row in ordered_rows]
    invalid = [
        index
        for index, sample_id in enumerate(response_ids)
        if not sample_id or sample_id == "None"
    ]
    if invalid:
        raise ValueError(
            f"{protocol_name} found empty response IDs at positions {invalid[:5]}"
        )
    duplicates = sorted(
        sample_id
        for sample_id, count in Counter(response_ids).items()
        if count > 1
    )
    if duplicates:
        raise ValueError(
            f"{protocol_name} requires unique response IDs; duplicates={duplicates[:5]}"
        )
    return response_ids

def _validate_canonical_ids(
    canonical_test_ids: list[str] | tuple[str, ...],
    response_ids: list[str],
    *,
    protocol_name: str = COUNTING_BATCH_PROTOCOL,
    required_test_count: int = COUNTING_REQUIRED_TEST_COUNT,
) -> list[str]:
    canonical_ids = [str(sample_id) for sample_id in canonical_test_ids]
    if (
        len(canonical_ids) != required_test_count
        or len(set(canonical_ids)) != required_test_count
    ):
        raise ValueError(
            f"{protocol_name} requires exactly {required_test_count} unique "
            f"canonical test IDs; observed={len(canonical_ids)}, "
            f"unique={len(set(canonical_ids))}"
        )
    missing = sorted(set(canonical_ids) - set(response_ids))
    if missing:
        raise ValueError(
            f"{protocol_name} canonical test IDs are absent from responses: {missing[:5]}"
        )
    return canonical_ids

def _annotated_batch(
    source_rows: list[dict[str, Any]],
    *,
    batch_index: int,
    emitted_ids: set[str],
    emission_field: str = "_emit_score",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    context_ids = [str(row["id"]) for row in source_rows]
    context_hash = canonical_json_sha256(context_ids)
    annotated: list[dict[str, Any]] = []
    selected_ids: list[str] = []
    selected_positions: list[int] = []
    for position, row in enumerate(source_rows):
        copied = dict(row)
        copied["trace_batch_index"] = batch_index
        copied["trace_batch_position"] = position
        copied["trace_batch_context_ids_sha256"] = context_hash
        copied[emission_field] = str(row["id"]) in emitted_ids
        annotated.append(copied)
        if copied[emission_field]:
            selected_ids.append(str(row["id"]))
            selected_positions.append(position)
    return annotated, {
        "batch_index": batch_index,
        "context_ids": context_ids,
        "context_ids_sha256": context_hash,
        "emitted_positions": selected_positions,
        "emitted_ids": selected_ids,
    }

def build_original_batch_plan(
    metadata: dict[str, Any],
    ordered_rows: list[dict[str, Any]],
    canonical_test_ids: list[str] | tuple[str, ...],
    *,
    trace_key: str,
    protocol_name: str = COUNTING_BATCH_PROTOCOL,
    batch_plan_schema: str = COUNTING_BATCH_PLAN_SCHEMA,
    required_batch_size: int = COUNTING_REQUIRED_BATCH_SIZE,
    required_response_count: int = COUNTING_REQUIRED_RESPONSE_COUNT,
    required_test_count: int = COUNTING_REQUIRED_TEST_COUNT,
    emission_field: str = "_emit_score",
) -> tuple[list[list[dict[str, Any]]], dict[str, Any]]:
    """Return all original trace batches plus their authenticated plan."""

    response_ids = _validate_full_trace(
        metadata,
        ordered_rows,
        protocol_name=protocol_name,
        required_batch_size=required_batch_size,
        required_response_count=required_response_count,
    )
    canonical_ids = _validate_canonical_ids(
        canonical_test_ids,
        response_ids,
        protocol_name=protocol_name,
        required_test_count=required_test_count,
    )
    if len(ordered_rows) % required_batch_size:
        raise AssertionError(
            f"Full response grid is not divisible by batch size {required_batch_size}"
        )
    canonical_set = set(canonical_ids)
    original_batches: list[list[dict[str, Any]]] = []
    batch_records: list[dict[str, Any]] = []
    for start in range(0, len(ordered_rows), required_batch_size):
        source_rows = ordered_rows[start : start + required_batch_size]
        annotated, record = _annotated_batch(
            source_rows,
            batch_index=start // required_batch_size,
            emitted_ids=canonical_set,
            emission_field=emission_field,
        )
        record["start"] = start
        record["stop"] = start + required_batch_size
        original_batches.append(annotated)
        batch_records.append(record)
    scored_records = [record for record in batch_records if record["emitted_ids"]]
    context_plan = [record["context_ids"] for record in batch_records]
    scoring_plan = [
        {
            "batch_index": record["batch_index"],
            "context_ids": record["context_ids"],
            "emitted_positions": record["emitted_positions"],
            "emitted_ids": record["emitted_ids"],
        }
        for record in scored_records
    ]
    plan = {
        "schema_version": batch_plan_schema,
        "protocol_name": protocol_name,
        "batch_context_mode": COUNTING_PRIMARY_BATCH_MODE,
        "evidence_status": "primary",
        "trace_key": trace_key,
        "required_batch_size": required_batch_size,
        "required_response_count": required_response_count,
        "required_test_count": required_test_count,
        "n_responses": len(response_ids),
        "n_original_batches": len(batch_records),
        "n_scored_batches": len(scored_records),
        "n_emitted_examples": sum(
            len(record["emitted_ids"]) for record in scored_records
        ),
        "response_order_sha256": canonical_json_sha256(response_ids),
        "canonical_test_ids_sha256": canonical_json_sha256(sorted(canonical_ids)),
        "canonical_test_order_sha256": canonical_json_sha256(canonical_ids),
        "full_context_batch_plan_sha256": canonical_json_sha256(context_plan),
        "scoring_batch_plan_sha256": canonical_json_sha256(scoring_plan),
        "batches": batch_records,
    }
    return original_batches, plan


def build_batch_one_sensitivity_plan(
    metadata: dict[str, Any],
    ordered_rows: list[dict[str, Any]],
    canonical_test_ids: list[str] | tuple[str, ...],
    *,
    trace_key: str,
    primary_protocol_name: str = COUNTING_BATCH_PROTOCOL,
    batch_one_protocol_name: str = COUNTING_BATCH_ONE_PROTOCOL,
    batch_plan_schema: str = COUNTING_BATCH_PLAN_SCHEMA,
    source_trace_batch_size: int = COUNTING_REQUIRED_BATCH_SIZE,
    required_response_count: int = COUNTING_REQUIRED_RESPONSE_COUNT,
    required_test_count: int = COUNTING_REQUIRED_TEST_COUNT,
    emission_field: str = "_emit_score",
) -> tuple[list[list[dict[str, Any]]], dict[str, Any]]:
    """Build an explicitly non-primary batch-size-one sensitivity plan."""

    response_ids = _validate_full_trace(
        metadata,
        ordered_rows,
        protocol_name=primary_protocol_name,
        required_batch_size=source_trace_batch_size,
        required_response_count=required_response_count,
    )
    canonical_ids = _validate_canonical_ids(
        canonical_test_ids,
        response_ids,
        protocol_name=primary_protocol_name,
        required_test_count=required_test_count,
    )
    by_id = {str(row["id"]): row for row in ordered_rows}
    batches: list[list[dict[str, Any]]] = []
    records: list[dict[str, Any]] = []
    for batch_index, sample_id in enumerate(canonical_ids):
        annotated, record = _annotated_batch(
            [by_id[sample_id]],
            batch_index=batch_index,
            emitted_ids={sample_id},
            emission_field=emission_field,
        )
        record["canonical_test_position"] = batch_index
        batches.append(annotated)
        records.append(record)
    context_plan = [record["context_ids"] for record in records]
    scoring_plan = [
        {
            "batch_index": record["batch_index"],
            "context_ids": record["context_ids"],
            "emitted_positions": record["emitted_positions"],
            "emitted_ids": record["emitted_ids"],
        }
        for record in records
    ]
    plan = {
        "schema_version": batch_plan_schema,
        "protocol_name": batch_one_protocol_name,
        "batch_context_mode": COUNTING_BATCH_ONE_MODE,
        "evidence_status": "sensitivity_not_primary",
        "trace_key": trace_key,
        "required_batch_size": 1,
        "source_trace_batch_size": source_trace_batch_size,
        "required_response_count": required_response_count,
        "required_test_count": required_test_count,
        "n_responses": len(response_ids),
        "n_original_batches": required_response_count // source_trace_batch_size,
        "n_scored_batches": len(records),
        "n_emitted_examples": len(records),
        "response_order_sha256": canonical_json_sha256(response_ids),
        "canonical_test_ids_sha256": canonical_json_sha256(sorted(canonical_ids)),
        "canonical_test_order_sha256": canonical_json_sha256(canonical_ids),
        "full_context_batch_plan_sha256": canonical_json_sha256(context_plan),
        "scoring_batch_plan_sha256": canonical_json_sha256(scoring_plan),
        "batches": records,
    }
    return batches, plan


def validate_matching_batch_plan(
    observed: dict[str, Any],
    expected: dict[str, Any],
    *,
    context: str,
    protocol_name: str = COUNTING_BATCH_PROTOCOL,
) -> None:
    """Require a downstream plan to match the authenticated legal-score plan."""

    fields = (
        "schema_version",
        "protocol_name",
        "batch_context_mode",
        "evidence_status",
        "trace_key",
        "required_batch_size",
        "required_response_count",
        "required_test_count",
        "n_responses",
        "n_original_batches",
        "n_scored_batches",
        "n_emitted_examples",
        "response_order_sha256",
        "canonical_test_ids_sha256",
        "canonical_test_order_sha256",
        "full_context_batch_plan_sha256",
        "scoring_batch_plan_sha256",
    )
    mismatches = {
        field: {"observed": observed.get(field), "expected": expected.get(field)}
        for field in fields
        if observed.get(field) != expected.get(field)
    }
    if mismatches:
        raise ValueError(f"{protocol_name} mismatch for {context}: {mismatches}")

