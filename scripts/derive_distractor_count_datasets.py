#!/usr/bin/env python3
"""Derive matched 0- and 1-distractor datasets from the 2-distractor source.

The target objects, target raster pixels, example IDs, target labels, and split
strata are preserved exactly. The 0-distractor variant removes both non-target
colors. The 1-distractor variant retains the first color in the source's
balanced reference order and removes the other color.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, ImageColor

REPO_ROOT = Path(__file__).resolve().parents[1]
for candidate in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from genloss.artifacts import prepare_output_dir, sha256_file, sha256_tree
from genloss.manifest import write_manifest

BACKGROUND = (255, 255, 255)
DATASET_NAMES = {
    0: "color_count_0distractor_1800",
    1: "color_count_1distractor_1800",
}
PROMPTS = {0: ["answer_only"], 1: ["answer_only", "one_reference"]}


def balanced_retention_assignment(rows: list[dict[str, Any]]) -> dict[str, str]:
    """Choose one source distractor with exact color and optimal count balance.

    The two-distractor source does not admit exact simultaneous balance over
    retained color and count. We enforce 600 retained examples per color and
    minimize the L1 deviation from 90 examples per retained count.
    """

    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp

    n_rows = len(rows)
    n_counts = 20
    constraints: list[list[float]] = []
    lower: list[float] = []
    upper: list[float] = []
    for color in ("red", "blue", "black"):
        base = sum(row["reference_order"][0] == color for row in rows)
        delta = [
            int(row["reference_order"][1] == color)
            - int(row["reference_order"][0] == color)
            for row in rows
        ]
        constraints.append(delta + [0.0] * n_counts)
        lower.append(600 - base)
        upper.append(600 - base)
    for count_index, count in enumerate(range(1, 21)):
        base = sum(
            int(row["color_counts"][row["reference_order"][0]]) == count
            for row in rows
        )
        delta = [
            int(row["color_counts"][row["reference_order"][1]]) == count
            - int(row["color_counts"][row["reference_order"][0]]) == count
            for row in rows
        ]
        slack = [0.0] * n_counts
        slack[count_index] = -1.0
        constraints.append(delta + slack)
        lower.append(-np.inf)
        upper.append(90 - base)
        constraints.append([-value for value in delta] + slack)
        lower.append(-np.inf)
        upper.append(base - 90)
    matrix = np.asarray(constraints, dtype=float)
    objective = np.r_[np.zeros(n_rows), np.ones(n_counts)]
    integrality = np.r_[np.ones(n_rows), np.zeros(n_counts)]
    bounds = Bounds(
        np.zeros(n_rows + n_counts),
        np.r_[np.ones(n_rows), np.full(n_counts, 100.0)],
    )
    result = milp(
        c=objective,
        integrality=integrality,
        bounds=bounds,
        constraints=LinearConstraint(matrix, lower, upper),
    )
    if not result.success or result.x is None:
        raise RuntimeError(f"Could not balance retained distractors: {result.message}")
    choices = np.rint(result.x[:n_rows]).astype(int)
    assignment = {
        row["id"]: str(row["reference_order"][int(choices[index])])
        for index, row in enumerate(rows)
    }
    selected_colors = Counter(assignment.values())
    if selected_colors != Counter({"red": 600, "blue": 600, "black": 600}):
        raise AssertionError(f"Retained color assignment is not exact: {selected_colors}")
    return assignment


def load_rows(data_dir: Path) -> list[dict[str, Any]]:
    path = data_dir / "metadata.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if not rows:
        raise ValueError(f"No metadata rows in {path}")
    return rows


def ablate_color_layout(
    source_layout: str,
    *,
    visible_colors: list[str],
    color_label_map: dict[str, str],
) -> str:
    """Remove cells whose color is not visible, preserving all retained cells."""

    visible_labels = {color_label_map[color] for color in visible_colors}
    return "".join(label if label in visible_labels else "." for label in source_layout)


def target_mask(color_layout: str, *, target_color: str, color_label_map: dict[str, str]) -> str:
    target_label = color_label_map[target_color]
    return "".join("." if label == "." else "T" if label == target_label else "D" for label in color_layout)


def ablate_image(source: Image.Image, *, removed_colors: list[str]) -> Image.Image:
    image = source.convert("RGB")
    removed = {ImageColor.getrgb(color) for color in removed_colors}
    pixels = [BACKGROUND if pixel in removed else pixel for pixel in image.getdata()]
    out = Image.new("RGB", image.size, BACKGROUND)
    out.putdata(pixels)
    return out


def derive_row(
    source: dict[str, Any],
    *,
    distractor_groups: int,
    output_dir: Path,
    image_sha256: str,
    retained_reference: str | None = None,
    dataset_name: str | None = None,
    source_dataset_name: str | None = None,
) -> dict[str, Any]:
    if distractor_groups not in (0, 1):
        raise ValueError("distractor_groups must be 0 or 1")
    target_color = str(source["target_color"])
    source_references = list(source["reference_order"])
    retained_references = (
        []
        if distractor_groups == 0
        else [retained_reference or source_references[0]]
    )
    if any(color not in source_references for color in retained_references):
        raise ValueError(f"Invalid retained reference for {source['id']}: {retained_references}")
    visible_colors = [target_color, *retained_references]
    source_counts = {str(k): int(v) for k, v in source["color_counts"].items()}
    color_counts = {color: source_counts[color] for color in visible_colors}
    layout = ablate_color_layout(
        str(source["color_cell_labels"]),
        visible_colors=visible_colors,
        color_label_map=source["color_label_map"],
    )
    labels = target_mask(
        layout,
        target_color=target_color,
        color_label_map=source["color_label_map"],
    )
    expected_target_mask = "".join(
        "T" if label == source["color_label_map"][target_color] else "."
        for label in source["color_cell_labels"]
    )
    observed_target_mask = "".join("T" if label == "T" else "." for label in labels)
    if observed_target_mask != expected_target_mask:
        raise AssertionError(f"Target layout changed for {source['id']}")
    target_count = int(source["target_count"])
    if labels.count("T") != target_count:
        raise AssertionError(f"Target count mismatch for {source['id']}")
    if labels.count("D") != sum(color_counts[c] for c in retained_references):
        raise AssertionError(f"Distractor count mismatch for {source['id']}")

    row = dict(source)
    row.update(
        {
            "schema_version": "matched-color-count-distractor-ablation-v1",
            "dataset_name": dataset_name or DATASET_NAMES[distractor_groups],
            "dataset_nature": f"matched_grid_aligned_color_count_{distractor_groups}distractor_qwen3_v1",
            "source_dataset": source_dataset_name or "three_color_reference_1800",
            "source_image_path": source["image_path"],
            "source_image_sha256": source["image_sha256"],
            "image_path": str(output_dir / "images" / source["id"]),
            "image_sha256": image_sha256,
            "colors": visible_colors,
            "color_vocabulary": list(source["color_label_map"]),
            "color_counts": color_counts,
            "reference_colors": retained_references,
            "reference_order": retained_references,
            "reference_counts": {c: color_counts[c] for c in retained_references},
            "distractor_group_count": distractor_groups,
            "distractor_count": sum(color_counts[c] for c in retained_references),
            "total_objects": sum(color_counts.values()),
            "cell_labels": labels,
            "color_cell_labels": layout,
            "prompt_conditions": PROMPTS[distractor_groups],
            "target_equals_reference": any(target_count == color_counts[c] for c in retained_references),
            "target_equals_reference_sum": False,
            "target_equals_reference_abs_difference": False,
        }
    )
    return row


def audit_rows(
    rows: list[dict[str, Any]],
    source_rows: list[dict[str, Any]],
    *,
    distractor_groups: int,
    output_dir: Path,
    source_dir: Path,
    target_pixels_preserved: bool,
    dataset_name: str | None = None,
) -> dict[str, Any]:
    source_by_id = {row["id"]: row for row in source_rows}
    target_counts = Counter(int(row["target_count"]) for row in rows)
    target_colors = Counter(str(row["target_color"]) for row in rows)
    strata = Counter(str(row["split_stratum"]) for row in rows)
    reference_counts = Counter(
        int(row["color_counts"][color]) for row in rows for color in row["reference_colors"]
    )
    retained_colors = Counter(
        str(row["reference_colors"][0]) for row in rows if row["reference_colors"]
    )
    target_layouts_preserved = all(
        "".join("T" if value == "T" else "." for value in row["cell_labels"])
        == "".join("T" if value == "T" else "." for value in source_by_id[row["id"]]["cell_labels"])
        for row in rows
    )
    totals = [int(row["total_objects"]) for row in rows]
    return {
        "schema_version": "matched-color-count-distractor-audit-v1",
        "dataset_name": dataset_name or DATASET_NAMES[distractor_groups],
        "source_dataset": source_dir.name,
        "derivation": "pixel- and layout-matched distractor ablation",
        "distractor_group_count": distractor_groups,
        "n_examples": len(rows),
        "same_ids_as_source": {row["id"] for row in rows} == set(source_by_id),
        "target_layouts_preserved": target_layouts_preserved,
        "target_pixels_preserved": target_pixels_preserved,
        "target_count_range": [min(target_counts), max(target_counts)],
        "samples_per_target_color_count": sorted(set(strata.values())),
        "target_counts": {str(k): target_counts[k] for k in sorted(target_counts)},
        "target_colors": dict(sorted(target_colors.items())),
        "target_color_count_strata": {k: strata[k] for k in sorted(strata)},
        "visible_group_count": distractor_groups + 1,
        "all_visible_group_counts_match_layout": all(
            all(row["color_cell_labels"].count(row["color_label_map"][color]) == int(count)
                for color, count in row["color_counts"].items())
            for row in rows
        ),
        "all_removed_groups_absent": all(
            set(row["color_cell_labels"]) - {"."}
            == {row["color_label_map"][color] for color in row["colors"]}
            for row in rows
        ),
        "reference_count_occurrences": {str(k): reference_counts[k] for k in range(1, 21)},
        "retained_distractor_colors": dict(sorted(retained_colors.items())),
        "unique_color_layouts": len({row["color_cell_labels"] for row in rows}),
        "unique_target_layouts": len({"".join("T" if x == "T" else "." for x in row["cell_labels"]) for row in rows}),
        "unique_raster_images": len({row["image_sha256"] for row in rows}),
        "total_objects_range": [min(totals), max(totals)],
        "prompt_conditions": PROMPTS[distractor_groups],
        "split_stratum_key": "split_stratum",
        "source_metadata_sha256": sha256_file(source_dir / "metadata.jsonl"),
        "metadata_sha256": sha256_file(output_dir / "metadata.jsonl"),
        "images_sha256": sha256_tree(output_dir / "images"),
        "scientific_caveat": (
            "All variants preserve the source target raster and split assignment. Fixed square size "
            "makes requested-color pixel area a perfect oracle. Reference prompts differ in length."
        ),
    }


def derive_variant(
    source_dir: Path,
    source_rows: list[dict[str, Any]],
    *,
    output_dir: Path,
    distractor_groups: int,
    overwrite: bool,
    args: argparse.Namespace,
    retention_assignment: dict[str, str],
    dataset_name: str | None = None,
) -> None:
    output_dir = prepare_output_dir(output_dir, overwrite=overwrite)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    target_pixels_preserved = True
    for source in source_rows:
        source_path = Path(source["image_path"])
        if not source_path.is_absolute():
            source_path = REPO_ROOT / source_path
        source_image = Image.open(source_path).convert("RGB")
        target_color = str(source["target_color"])
        retained = (
            []
            if distractor_groups == 0
            else [retention_assignment[source["id"]]]
        )
        visible = {target_color, *retained}
        removed = [color for color in source["color_counts"] if color not in visible]
        image = ablate_image(source_image, removed_colors=removed)
        target_rgb = ImageColor.getrgb(target_color)
        source_target_pixels = {i for i, pixel in enumerate(source_image.getdata()) if pixel == target_rgb}
        derived_target_pixels = {i for i, pixel in enumerate(image.getdata()) if pixel == target_rgb}
        target_pixels_preserved &= source_target_pixels == derived_target_pixels
        image_path = images_dir / source["id"]
        image.save(image_path)
        rows.append(
            derive_row(
                source,
                distractor_groups=distractor_groups,
                output_dir=output_dir,
                image_sha256=sha256_file(image_path),
                retained_reference=retained[0] if retained else None,
                dataset_name=dataset_name,
                source_dataset_name=source_dir.name,
            )
        )
    selection_path = output_dir / "retention_assignment.json"
    if distractor_groups == 1:
        selection_path.write_text(
            json.dumps(retention_assignment, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    metadata_path = output_dir / "metadata.jsonl"
    with metadata_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    audit = audit_rows(
        rows,
        source_rows,
        distractor_groups=distractor_groups,
        output_dir=output_dir,
        source_dir=source_dir,
        target_pixels_preserved=target_pixels_preserved,
        dataset_name=dataset_name,
    )
    required = (
        audit["same_ids_as_source"],
        audit["target_layouts_preserved"],
        audit["target_pixels_preserved"],
        audit["all_visible_group_counts_match_layout"],
        audit["all_removed_groups_absent"],
        audit["unique_raster_images"] == len(rows),
    )
    if not all(required):
        raise AssertionError(f"Failed dataset audit for {output_dir}: {audit}")
    audit_path = output_dir / "dataset_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    write_manifest(
        output_dir / "run_manifest.json",
        args=args,
        repo_root=REPO_ROOT,
        inputs={"source_metadata": source_dir / "metadata.jsonl", "source_images": source_dir / "images"},
        outputs={
            "metadata": metadata_path,
            "images": images_dir,
            "dataset_audit": audit_path,
            **({"retention_assignment": selection_path} if distractor_groups == 1 else {}),
        },
        extra={
            "dataset_name": dataset_name or DATASET_NAMES[distractor_groups],
            "distractor_group_count": distractor_groups,
            "prompt_conditions": PROMPTS[distractor_groups],
            "matched_source_ids": True,
        },
        notes="Matched distractor ablation; target objects and canonical source split IDs are preserved.",
    )
    print(f"Wrote {len(rows)} matched examples to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=REPO_ROOT / "data/three_color_reference_1800")
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "data")
    parser.add_argument(
        "--distractor-groups",
        type=int,
        nargs="+",
        choices=(0, 1),
        default=[0, 1],
    )
    parser.add_argument("--expected-rows", type=int, default=1800)
    parser.add_argument(
        "--dataset-name",
        default=None,
        help="Custom output/dataset name; requires one distractor-group value.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    source_dir = args.source_dir.resolve()
    source_rows = load_rows(source_dir)
    if len(source_rows) != args.expected_rows:
        raise ValueError(f"Expected {args.expected_rows} source rows, got {len(source_rows)}")
    groups = list(dict.fromkeys(args.distractor_groups))
    if args.dataset_name is not None and len(groups) != 1:
        raise ValueError("--dataset-name requires exactly one --distractor-groups value")
    retention_assignment = balanced_retention_assignment(source_rows) if 1 in groups else {}
    for distractor_groups in groups:
        output_name = args.dataset_name or DATASET_NAMES[distractor_groups]
        derive_variant(
            source_dir,
            source_rows,
            output_dir=args.output_root.resolve() / output_name,
            distractor_groups=distractor_groups,
            overwrite=args.overwrite,
            args=args,
            retention_assignment=retention_assignment,
            dataset_name=output_name,
        )


if __name__ == "__main__":
    main()
