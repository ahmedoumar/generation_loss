"""Validation and expansion of the locked canonical LoRA experiment protocol."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from genloss.artifacts import sha256_file
from genloss.lora import target_modules_for_scope
from genloss.splits import load_split_file

PROTOCOL_SCHEMA_VERSION = "canonical-lora-counting-v1"
REQUIRED_METHODS = {
    "output_head",
    "full_r16",
    "attention_r16",
    "mlp_r16",
    "attention_parameter_matched",
}


@dataclass(frozen=True)
class CanonicalRun:
    """One source-trained cell in the canonical matrix."""

    model_id: str
    model_tag: str
    model_revision: str
    source_domain: str
    source_data_dir: str
    method: str
    seed: int
    output_dir: str
    lora_scope: str | None = None
    lora_rank: int | None = None
    lora_alpha: float | None = None
    expected_trainable_parameters: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_tag": self.model_tag,
            "model_revision": self.model_revision,
            "source_domain": self.source_domain,
            "source_data_dir": self.source_data_dir,
            "method": self.method,
            "seed": self.seed,
            "output_dir": self.output_dir,
            "lora_scope": self.lora_scope,
            "lora_rank": self.lora_rank,
            "lora_alpha": self.lora_alpha,
            "expected_trainable_parameters": self.expected_trainable_parameters,
        }


def load_protocol(path: str | Path) -> dict[str, Any]:
    protocol_path = Path(path)
    payload = json.loads(protocol_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Protocol {protocol_path} must contain a JSON object")
    return payload


def _load_metadata(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = str(row["id"])
            if sample_id in rows:
                raise ValueError(f"{path}:{line_number} duplicates id {sample_id}")
            rows[sample_id] = row
    return rows


def validate_protocol(protocol: dict[str, Any], repo_root: str | Path) -> dict[str, Any]:
    """Validate immutable identities and comparison rules before any model loads."""

    root = Path(repo_root).resolve()
    if protocol.get("schema_version") != PROTOCOL_SCHEMA_VERSION:
        raise ValueError(
            f"Protocol schema mismatch: {protocol.get('schema_version')!r}; "
            f"expected {PROTOCOL_SCHEMA_VERSION!r}"
        )
    if not isinstance(protocol.get("training_seed"), int):
        raise ValueError("training_seed must be one fixed integer")

    split_spec = protocol["split"]
    split_path = root / split_spec["path"]
    actual_split_hash = sha256_file(split_path)
    if actual_split_hash != split_spec["sha256"]:
        raise ValueError(
            f"Split hash mismatch for {split_path}: "
            f"{actual_split_hash} != {split_spec['sha256']}"
        )
    split = load_split_file(split_path)
    sizes = {name: len(ids) for name, ids in split.items()}
    if sizes != split_spec["expected_sizes"]:
        raise ValueError(f"Split sizes differ from the locked protocol: {sizes}")
    all_ids = {sample_id for ids in split.values() for sample_id in ids}

    domains = protocol.get("domains", [])
    if [domain.get("name") for domain in domains] != ["d0", "d1", "d2"]:
        raise ValueError("Canonical domains must be ordered exactly as d0, d1, d2")
    reference_identity: dict[str, tuple[int, str, str]] | None = None
    domain_report: dict[str, Any] = {}
    for domain in domains:
        data_dir = root / domain["data_dir"]
        metadata_path = data_dir / "metadata.jsonl"
        actual_hash = sha256_file(metadata_path)
        if actual_hash != domain["metadata_sha256"]:
            raise ValueError(
                f"Metadata hash mismatch for {domain['name']}: "
                f"{actual_hash} != {domain['metadata_sha256']}"
            )
        rows = _load_metadata(metadata_path)
        if set(rows) != all_ids:
            missing = sorted(all_ids - set(rows))[:5]
            extra = sorted(set(rows) - all_ids)[:5]
            raise ValueError(
                f"{domain['name']} does not match split population; "
                f"missing={missing}, extra={extra}"
            )
        identity = {
            sample_id: (
                int(row["count"]),
                str(row["target_color"]),
                str(row["question"]),
            )
            for sample_id, row in rows.items()
        }
        if reference_identity is None:
            reference_identity = identity
        elif identity != reference_identity:
            raise ValueError(f"Matched target identity differs in domain {domain['name']}")
        domain_report[domain["name"]] = {
            "metadata_sha256": actual_hash,
            "n_examples": len(rows),
            "distractor_groups": int(domain["distractor_groups"]),
        }

    models = protocol.get("models", [])
    model_ids = [model.get("model_id") for model in models]
    model_tags = [model.get("model_tag") for model in models]
    if len(models) != 2 or len(set(model_ids)) != 2 or len(set(model_tags)) != 2:
        raise ValueError("Canonical protocol requires two uniquely identified models")
    for model in models:
        revision = str(model.get("revision", ""))
        if re.fullmatch(r"[0-9a-f]{40}", revision) is None:
            raise ValueError(f"Model revision must be a full commit hash: {revision!r}")
        rank = model.get("parameter_matched_attention_rank")
        if not isinstance(rank, int) or rank <= 0:
            raise ValueError(f"Invalid parameter-matched rank for {model['model_tag']}: {rank}")
        match = model["parameter_match"]
        expected_delta = match["candidate_parameters"] - match["reference_parameters"]
        if expected_delta != match["signed_difference"]:
            raise ValueError(f"Parameter-match delta is inconsistent for {model['model_tag']}")
        expected_mismatch = abs(expected_delta) / match["reference_parameters"]
        if abs(expected_mismatch - match["relative_absolute_mismatch"]) > 1e-12:
            raise ValueError(f"Parameter-match mismatch is inconsistent for {model['model_tag']}")
        expected_counts = model.get("expected_lora_parameters", {})
        expected_keys = REQUIRED_METHODS - {"output_head"}
        if set(expected_counts) != expected_keys:
            raise ValueError(
                f"Expected LoRA parameter counts differ for {model['model_tag']}"
            )
        if any(not isinstance(value, int) or value <= 0 for value in expected_counts.values()):
            raise ValueError(f"Invalid LoRA parameter count for {model['model_tag']}")
        if (
            match["reference_parameters"] != expected_counts["mlp_r16"]
            or match["candidate_parameters"] != expected_counts["attention_parameter_matched"]
        ):
            raise ValueError(f"Parameter-match counts differ for {model['model_tag']}")

    method_names = {method.get("name") for method in protocol.get("methods", [])}
    if method_names != REQUIRED_METHODS:
        raise ValueError(f"Canonical methods differ: {sorted(method_names)}")
    if isinstance(protocol["output_head_recipe"].get("learning_rate"), list):
        raise ValueError("Canonical output-head recipe must use one fixed learning rate")
    if protocol.get("probes", {}).get("included_in_canonical_rerun") is not False:
        raise ValueError("Probes are deferred and must not enter the canonical rerun")

    runs = expand_runs(protocol)
    return {
        "schema_version": PROTOCOL_SCHEMA_VERSION,
        "split_sha256": actual_split_hash,
        "split_sizes": sizes,
        "domains": domain_report,
        "n_models": len(models),
        "n_training_runs": len(runs),
        "n_runs_by_method": {
            method: sum(run.method == method for run in runs)
            for method in sorted(REQUIRED_METHODS)
        },
    }


def expand_runs(protocol: dict[str, Any]) -> list[CanonicalRun]:
    """Expand the locked 2-model x 3-source-domain x 5-method matrix."""

    seed = int(protocol["training_seed"])
    alpha_ratio = float(protocol["lora_recipe"]["alpha_over_rank"])
    methods = {method["name"]: method for method in protocol["methods"]}
    runs: list[CanonicalRun] = []
    for model in protocol["models"]:
        for domain in protocol["domains"]:
            for method_name in (
                "output_head",
                "full_r16",
                "attention_r16",
                "mlp_r16",
                "attention_parameter_matched",
            ):
                method = methods[method_name]
                scope = method.get("scope")
                rank_value = method.get("rank")
                if rank_value == "models[].parameter_matched_attention_rank":
                    rank_value = model["parameter_matched_attention_rank"]
                rank = int(rank_value) if rank_value is not None else None
                if scope is not None:
                    target_modules_for_scope(str(scope))
                output_dir = (
                    f"results/canonical_lora_v1/{model['model_tag']}/"
                    f"{domain['name']}/{method_name}/seed_{seed}"
                )
                runs.append(
                    CanonicalRun(
                        model_id=model["model_id"],
                        model_tag=model["model_tag"],
                        model_revision=model["revision"],
                        source_domain=domain["name"],
                        source_data_dir=domain["data_dir"],
                        method=method_name,
                        seed=seed,
                        output_dir=output_dir,
                        lora_scope=str(scope) if scope is not None else None,
                        lora_rank=rank,
                        lora_alpha=alpha_ratio * rank if rank is not None else None,
                        expected_trainable_parameters=(
                            model["expected_lora_parameters"].get(method_name)
                        ),
                    )
                )
    return runs
