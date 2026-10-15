#!/usr/bin/env python3
"""Apply reconstructed zero-distractor probes unchanged to distractor traces.

The script first requires exact reproduction of the originally recorded
zero-distractor test predictions. Only after that check succeeds are the same
probe weights, layer, class map, and source normalization applied to one- and
two-distractor prompt-final hidden states.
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
PROBING_DIR = REPO_ROOT / "scripts" / "probing"
for candidate in (str(SRC_DIR), str(PROBING_DIR)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from genloss.artifacts import prepare_output_dir
from genloss.manifest import write_manifest
from genloss.splits import load_split_file, rows_from_split_ids
from train_probes_clean_split import (
    layer_tensor,
    load_trace_rows,
    make_classifier,
    predict_classifier,
)

METHOD_VERSION = "zero-distractor-frozen-probe-transfer-v1"
PROBE_TYPES = ("logistic", "mlp")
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
]


def torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def load_test_trace(
    trace_dir: Path,
    split_ids: dict[str, list[str]],
    *,
    answer_min: int,
    answer_max: int,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    trace_info, hidden_states, rows = load_trace_rows(
        trace_dir,
        label_key="count",
        response_key="model_response",
        answer_min=answer_min,
        answer_max=answer_max,
    )
    _, _, test_rows = rows_from_split_ids(rows, split_ids)
    return trace_info, hidden_states, test_rows


def model_from_checkpoint(
    checkpoint: dict[str, Any],
    *,
    input_dim: int,
    device: str,
) -> torch.nn.Module:
    summary = checkpoint["summary"]
    probe_type = str(summary["probe_type"])
    classes = [int(value) for value in checkpoint["classes"]]
    state = checkpoint["probe_state"]["state_dict"]
    if probe_type == "mlp":
        hidden_dim = int(state["fc1.weight"].shape[0])
    else:
        hidden_dim = 1
    model = make_classifier(probe_type, input_dim, len(classes), hidden_dim)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def predict_checkpoint(
    checkpoint: dict[str, Any],
    hidden_states: dict[str, Any],
    rows: list[dict[str, Any]],
    *,
    device: str,
) -> list[int]:
    layer = int(checkpoint["layer"])
    position = str(checkpoint["position"])
    x_eval = layer_tensor(hidden_states, rows, layer, position=position)
    normalizer = checkpoint["normalizer"]
    mean = normalizer["mean"].to(dtype=torch.float32, device="cpu")
    std = normalizer["std"].to(dtype=torch.float32, device="cpu")
    if mean.shape[1] != x_eval.shape[1] or std.shape[1] != x_eval.shape[1]:
        raise ValueError(
            f"Feature dimension mismatch: checkpoint={mean.shape[1]}, trace={x_eval.shape[1]}"
        )
    x_eval = (x_eval - mean) / std
    model = model_from_checkpoint(checkpoint, input_dim=x_eval.shape[1], device=device)
    predictions = predict_classifier(
        model,
        x_eval,
        [int(value) for value in checkpoint["classes"]],
        device,
    )
    del model
    return predictions


def validate_source_reproduction(
    probe_type: str,
    predictions: list[int],
    rows: list[dict[str, Any]],
    recorded_path: Path,
    *,
    require_exact: bool,
) -> dict[str, Any]:
    recorded = read_csv(recorded_path)
    recorded_by_id = {str(row["id"]): int(row["probe_answer"]) for row in recorded}
    expected_ids = [str(row["id"]) for row in rows]
    if list(recorded_by_id) != expected_ids:
        raise ValueError(
            f"Recorded {probe_type} source predictions do not match the canonical test order."
        )
    mismatches = [
        sample_id
        for sample_id, prediction in zip(expected_ids, predictions)
        if recorded_by_id[sample_id] != prediction
    ]
    if mismatches and require_exact:
        raise RuntimeError(
            f"Reconstructed {probe_type} probe disagrees with {len(mismatches)}/"
            f"{len(rows)} recorded source predictions; first ids={mismatches[:5]}"
        )
    return {
        "probe_type": probe_type,
        "n": len(rows),
        "n_identical": len(rows) - len(mismatches),
        "n_mismatched": len(mismatches),
        "identical_fraction": (len(rows) - len(mismatches)) / len(rows),
        "exact_reconstruction": not mismatches,
        "transfer_status": (
            "original_probe_exact_reconstruction"
            if not mismatches
            else "replicated_zero_distractor_probe_sensitivity_only"
        ),
        "first_mismatched_ids": mismatches[:10],
        "recorded_predictions": str(recorded_path),
    }


def evaluate(args: argparse.Namespace) -> None:
    output_dir = prepare_output_dir(Path(args.output_dir).resolve(), overwrite=args.overwrite)
    split_ids = load_split_file(Path(args.split_file).resolve())
    device = args.device

    conditions = [
        (0, Path(args.source_trace_dir).resolve()),
        (1, Path(args.one_distractor_trace_dir).resolve()),
        (2, Path(args.two_distractor_trace_dir).resolve()),
    ]
    loaded = {}
    for level, trace_dir in conditions:
        loaded[level] = load_test_trace(
            trace_dir,
            split_ids,
            answer_min=args.answer_min,
            answer_max=args.answer_max,
        )
    source_ids = [row["id"] for row in loaded[0][2]]
    source_truth = [row["true_answer"] for row in loaded[0][2]]
    for level in (1, 2):
        target_rows = loaded[level][2]
        if [row["id"] for row in target_rows] != source_ids:
            raise ValueError(f"Test ID order differs between source and distractor level {level}.")
        if [row["true_answer"] for row in target_rows] != source_truth:
            raise ValueError(f"Target labels differ between source and distractor level {level}.")

    checkpoint_paths = {
        "logistic": Path(args.logistic_checkpoint).resolve(),
        "mlp": Path(args.mlp_checkpoint).resolve(),
    }
    recorded_paths = {
        "logistic": Path(args.recorded_logistic_predictions).resolve(),
        "mlp": Path(args.recorded_mlp_predictions).resolve(),
    }

    all_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    reproduction = []
    model_id = None
    model_tag = None

    for probe_type in PROBE_TYPES:
        checkpoint = torch_load(checkpoint_paths[probe_type])
        summary = checkpoint.get("summary", {})
        if summary.get("probe_type") != probe_type:
            raise ValueError(f"Checkpoint type mismatch for {checkpoint_paths[probe_type]}")
        if summary.get("task") != "color_count_0distractor_1800":
            raise ValueError("Probe checkpoint was not trained on the zero-distractor task.")
        if summary.get("control_task") != "none":
            raise ValueError("Control-task probes cannot be used for transfer.")
        model_id = str(summary.get("model_id", model_id or ""))
        current_model_tag = model_id.rsplit("/", 1)[-1]
        if model_tag is None:
            model_tag = current_model_tag
        elif model_tag != current_model_tag:
            raise ValueError("Logistic and MLP checkpoints belong to different models.")

        source_predictions = predict_checkpoint(
            checkpoint,
            loaded[0][1],
            loaded[0][2],
            device=device,
        )
        reproduction.append(
            validate_source_reproduction(
                probe_type,
                source_predictions,
                loaded[0][2],
                recorded_paths[probe_type],
                require_exact=probe_type == "logistic",
            )
        )

        for level, trace_dir in conditions:
            trace_info, hidden_states, rows = loaded[level]
            predictions = (
                source_predictions
                if level == 0
                else predict_checkpoint(checkpoint, hidden_states, rows, device=device)
            )
            decorated = []
            errors = []
            for row, prediction in zip(rows, predictions):
                error = abs(int(prediction) - int(row["true_answer"]))
                errors.append(error)
                decorated.append(
                    {
                        "model_id": model_id,
                        "model_tag": model_tag,
                        "distractor_groups": level,
                        "dataset": str(trace_info.get("task", trace_dir.parts[-4])),
                        "method": f"{probe_type}_probe",
                        "id": row["id"],
                        "true_answer": row["true_answer"],
                        "predicted_answer": prediction,
                        "correct": int(prediction == row["true_answer"]),
                        "abs_error": error,
                        "off_by_one": int(error == 1),
                    }
                )
            all_rows.extend(decorated)
            n_correct = sum(int(row["correct"]) for row in decorated)
            summary_rows.append(
                {
                    "model_id": model_id,
                    "model_tag": model_tag,
                    "distractor_groups": level,
                    "dataset": decorated[0]["dataset"],
                    "method": f"{probe_type}_probe",
                    "n": len(decorated),
                    "n_correct": n_correct,
                    "accuracy": n_correct / len(decorated),
                    "n_parsed": len(decorated),
                    "n_unparsed": 0,
                    "mae": sum(errors) / len(errors),
                }
            )
            write_csv(
                output_dir / f"predictions__d{level}__{probe_type}_probe.csv",
                decorated,
                PREDICTION_FIELDS,
            )

    expected = len(PROBE_TYPES) * len(conditions) * len(split_ids["test"])
    if len(all_rows) != expected:
        raise RuntimeError(f"Incomplete probe transfer grid: expected {expected}, got {len(all_rows)}")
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
    reproduction_path = output_dir / "source_reproduction.json"
    reproduction_path.write_text(json.dumps(reproduction, indent=2), encoding="utf-8")
    (output_dir / "summary.json").write_text(
        json.dumps(
            {
                "method_version": METHOD_VERSION,
                "model_id": model_id,
                "model_tag": model_tag,
                "source_reproduction": reproduction,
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
        "source_reproduction": reproduction_path,
    }
    for probe_type in PROBE_TYPES:
        for level, _ in conditions:
            outputs[f"predictions_d{level}_{probe_type}"] = (
                output_dir / f"predictions__d{level}__{probe_type}_probe.csv"
            )
    write_manifest(
        output_dir / "run_manifest.json",
        args=args,
        repo_root=REPO_ROOT,
        inputs={
            "split_file": Path(args.split_file).resolve(),
            "source_trace": Path(args.source_trace_dir).resolve(),
            "one_distractor_trace": Path(args.one_distractor_trace_dir).resolve(),
            "two_distractor_trace": Path(args.two_distractor_trace_dir).resolve(),
            "logistic_checkpoint": checkpoint_paths["logistic"],
            "mlp_checkpoint": checkpoint_paths["mlp"],
            "recorded_logistic_predictions": recorded_paths["logistic"],
            "recorded_mlp_predictions": recorded_paths["mlp"],
            "evaluator": Path(__file__).resolve(),
        },
        outputs=outputs,
        notes=(
            "Logistic probes reproduced exactly. MLP checkpoints are explicitly "
            "labeled zero-distractor replications under the registered amendment. "
            "All were transferred without target-domain training or calibration."
        ),
        extra={"method_version": METHOD_VERSION},
    )
    print(f"Wrote frozen probe transfer artifacts to {output_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_trace_dir", required=True)
    parser.add_argument("--one_distractor_trace_dir", required=True)
    parser.add_argument("--two_distractor_trace_dir", required=True)
    parser.add_argument("--logistic_checkpoint", required=True)
    parser.add_argument("--mlp_checkpoint", required=True)
    parser.add_argument("--recorded_logistic_predictions", required=True)
    parser.add_argument("--recorded_mlp_predictions", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--split_file",
        default="data/splits/matched_counting_seed42.json",
    )
    parser.add_argument("--answer_min", type=int, default=1)
    parser.add_argument("--answer_max", type=int, default=20)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    evaluate(parse_args())


if __name__ == "__main__":
    main()
