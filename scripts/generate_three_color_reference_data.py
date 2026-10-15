#!/usr/bin/env python3
"""Generate the minimal paired zero-/two-reference three-color counting dataset.

Each image contains red, blue, and black squares on a 10x10 grid. One color is
the target and the other two colors provide correct within-image count
references in the count_with_two_references prompt. The target count is balanced over
1--20. Reference pairs are drawn from the same range while excluding copying,
sum, and absolute-difference shortcuts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
for candidate in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from genloss.artifacts import prepare_output_dir, sha256_file, sha256_tree
from genloss.manifest import write_manifest

DEFAULT_COLORS = ("red", "blue", "black")
BACKGROUND_COLOR = "white"
TARGET_CHAR = "T"
DISTRACTOR_CHAR = "D"
EMPTY_CHAR = "."
QWEN3_VL_TOKEN_PX = 32


def cell_pixel_box(row: int, col: int, cell_px: int) -> tuple[int, int, int, int]:
    """Return one grid cell's end-exclusive pixel bounds."""

    return col * cell_px, row * cell_px, (col + 1) * cell_px, (row + 1) * cell_px


def expected_image_size(
    grid_rows: int,
    grid_cols: int,
    cell_px: int,
) -> tuple[int, int]:
    """Return the grid image size as ``(width, height)``."""

    return grid_cols * cell_px, grid_rows * cell_px


def expected_num_visual_tokens(
    grid_rows: int,
    grid_cols: int,
    cell_px: int,
    *,
    token_px: int,
) -> int:
    """Validate patch alignment and return the post-merge token count."""

    width, height = expected_image_size(grid_rows, grid_cols, cell_px)
    if width % token_px or height % token_px:
        raise ValueError(
            f"image size {width}x{height} is not a multiple of token size {token_px}"
        )
    return (width // token_px) * (height // token_px)


def valid_reference_pair(
    target_count: int,
    first_count: int,
    second_count: int,
    *,
    count_min: int,
    count_max: int,
) -> bool:
    """Return whether a reference pair avoids the preregistered easy shortcuts."""

    values = (target_count, first_count, second_count)
    if any(value < count_min or value > count_max for value in values):
        return False
    if first_count == second_count:
        return False
    if target_count in (first_count, second_count):
        return False
    if target_count == first_count + second_count:
        return False
    if target_count == abs(first_count - second_count):
        return False
    return True


def sample_reference_pairs(
    *,
    target_count: int,
    num_pairs: int,
    count_min: int,
    count_max: int,
    rng: random.Random,
    usage: Counter[int] | None = None,
) -> list[tuple[int, int]]:
    """Sample unique pairs, optionally balancing the global count marginals."""

    candidates = [
        (first_count, second_count)
        for first_count in range(count_min, count_max + 1)
        for second_count in range(count_min, count_max + 1)
        if valid_reference_pair(
            target_count,
            first_count,
            second_count,
            count_min=count_min,
            count_max=count_max,
        )
    ]
    if num_pairs > len(candidates):
        raise ValueError(
            f"Requested {num_pairs} reference pairs for target={target_count}, "
            f"but only {len(candidates)} satisfy the shortcut exclusions."
        )
    rng.shuffle(candidates)
    if usage is None:
        return candidates[:num_pairs]

    selected: list[tuple[int, int]] = []
    available = list(candidates)
    while len(selected) < num_pairs:
        available.sort(
            key=lambda pair: (
                usage[pair[0]] + usage[pair[1]],
                max(usage[pair[0]], usage[pair[1]]),
                min(usage[pair[0]], usage[pair[1]]),
            )
        )
        pair = available.pop(0)
        selected.append(pair)
        usage[pair[0]] += 1
        usage[pair[1]] += 1
    return selected


def sample_color_layout(
    color_counts: dict[str, int],
    *,
    color_to_char: dict[str, str],
    grid_rows: int,
    grid_cols: int,
    rng: random.Random,
    seen_layouts: set[str],
    max_attempts: int = 500,
) -> str:
    """Sample a raster-order color layout with at most one square per cell."""

    num_cells = grid_rows * grid_cols
    total_objects = sum(color_counts.values())
    if total_objects > num_cells:
        raise ValueError(f"Total object count {total_objects} exceeds grid capacity {num_cells}")

    object_labels = [
        color_to_char[color]
        for color, count in color_counts.items()
        for _ in range(count)
    ]
    for _ in range(max_attempts):
        occupied = rng.sample(range(num_cells), total_objects)
        shuffled_labels = list(object_labels)
        rng.shuffle(shuffled_labels)
        labels = [EMPTY_CHAR] * num_cells
        for cell_index, label in zip(occupied, shuffled_labels):
            labels[cell_index] = label
        layout = "".join(labels)
        if layout not in seen_layouts:
            seen_layouts.add(layout)
            return layout
    raise RuntimeError(f"Could not sample a unique colored layout after {max_attempts} attempts")


def target_mask_from_color_layout(
    color_layout: str,
    *,
    target_color: str,
    color_to_char: dict[str, str],
) -> str:
    """Convert a three-color layout to target/distractor/empty labels."""

    target_label = color_to_char[target_color]
    return "".join(
        EMPTY_CHAR if label == EMPTY_CHAR else TARGET_CHAR if label == target_label else DISTRACTOR_CHAR
        for label in color_layout
    )


def render_color_grid(
    color_layout: str,
    *,
    char_to_color: dict[str, str],
    grid_rows: int,
    grid_cols: int,
    cell_px: int,
    shape_padding_px: int,
    jitter_px: int,
    rng: random.Random,
) -> Image.Image:
    """Render fixed-size colored squares with optional within-cell jitter."""

    width, height = expected_image_size(grid_rows, grid_cols, cell_px)
    image = Image.new("RGB", (width, height), BACKGROUND_COLOR)
    draw = ImageDraw.Draw(image)
    for token_index, label in enumerate(color_layout):
        if label == EMPTY_CHAR:
            continue
        color = char_to_color.get(label)
        if color is None:
            raise ValueError(f"Unknown color-layout label {label!r}")
        row, col = divmod(token_index, grid_cols)
        x1, y1, x2, y2 = cell_pixel_box(row, col, cell_px)
        dx = rng.randint(-jitter_px, jitter_px)
        dy = rng.randint(-jitter_px, jitter_px)
        box = (
            x1 + shape_padding_px + dx,
            y1 + shape_padding_px + dy,
            x2 - 1 - shape_padding_px + dx,
            y2 - 1 - shape_padding_px + dy,
        )
        draw.rectangle(box, fill=color, outline=color)
    return image


def pearson(values_a: list[int], values_b: list[int]) -> float:
    """Small dependency-free Pearson correlation helper for the dataset audit."""

    if len(values_a) != len(values_b) or not values_a:
        raise ValueError("Pearson inputs must be nonempty and equal length")
    mean_a = sum(values_a) / len(values_a)
    mean_b = sum(values_b) / len(values_b)
    centered_a = [value - mean_a for value in values_a]
    centered_b = [value - mean_b for value in values_b]
    numerator = sum(a * b for a, b in zip(centered_a, centered_b))
    denom_a = sum(value * value for value in centered_a) ** 0.5
    denom_b = sum(value * value for value in centered_b) ** 0.5
    if denom_a == 0 or denom_b == 0:
        return 0.0
    return numerator / (denom_a * denom_b)


def validate_args(args: argparse.Namespace) -> tuple[str, ...]:
    colors = tuple(str(color).strip().lower() for color in args.colors)
    if len(colors) != 3 or len(set(colors)) != 3 or any(not color for color in colors):
        raise ValueError("--colors must contain exactly three distinct nonempty color names")
    if args.count_min < 1 or args.count_max < args.count_min:
        raise ValueError("Expected 1 <= count_min <= count_max")
    if args.samples_per_target_color_count <= 0:
        raise ValueError("samples_per_target_color_count must be positive")
    if 3 * args.count_max > args.grid_rows * args.grid_cols:
        raise ValueError("The grid must hold the maximum count for all three colors")
    if args.cell_px != QWEN3_VL_TOKEN_PX:
        raise ValueError(
            f"One-cell/one-token geometry requires cell_px={QWEN3_VL_TOKEN_PX}; got {args.cell_px}"
        )
    expected_num_visual_tokens(
        args.grid_rows,
        args.grid_cols,
        args.cell_px,
        token_px=QWEN3_VL_TOKEN_PX,
    )
    if 2 * args.shape_padding_px >= args.cell_px:
        raise ValueError("shape_padding_px leaves no room for a square")
    if args.jitter_px < 0 or args.jitter_px > args.shape_padding_px:
        raise ValueError("jitter_px must be between zero and shape_padding_px")
    return colors


def build_audit(
    rows: list[dict[str, Any]],
    *,
    colors: tuple[str, ...],
    args: argparse.Namespace,
    unique_rasters: int,
    metadata_path: Path,
    images_dir: Path,
) -> dict[str, Any]:
    target_counts = Counter(int(row["target_count"]) for row in rows)
    target_colors = Counter(str(row["target_color"]) for row in rows)
    strata = Counter(str(row["split_stratum"]) for row in rows)
    reference_counts = Counter(
        int(row["color_counts"][color])
        for row in rows
        for color in row["reference_colors"]
    )
    prompt_first_colors = Counter(str(row["reference_order"][0]) for row in rows)
    totals = [int(row["total_objects"]) for row in rows]
    color_correlations = {
        f"{first}_vs_{second}": pearson(
            [int(row["color_counts"][first]) for row in rows],
            [int(row["color_counts"][second]) for row in rows],
        )
        for index, first in enumerate(colors)
        for second in colors[index + 1 :]
    }

    return {
        "schema_version": "grid-32-three-color-reference-audit-v1",
        "n_examples": len(rows),
        "target_count_range": [args.count_min, args.count_max],
        "reference_count_range": [args.count_min, args.count_max],
        "samples_per_target_color_count": args.samples_per_target_color_count,
        "target_counts": {str(key): target_counts[key] for key in sorted(target_counts)},
        "target_colors": {key: target_colors[key] for key in colors},
        "target_color_count_strata": {key: strata[key] for key in sorted(strata)},
        "reference_count_occurrences": {
            str(key): reference_counts[key]
            for key in range(args.count_min, args.count_max + 1)
        },
        "reference_prompt_first_colors": {key: prompt_first_colors[key] for key in colors},
        "all_target_counts_match_count_label": all(
            int(row["target_count"]) == int(row["count"]) for row in rows
        ),
        "all_total_counts_match_color_sums": all(
            int(row["total_objects"]) == sum(int(value) for value in row["color_counts"].values())
            for row in rows
        ),
        "all_reference_pairs_valid": all(
            valid_reference_pair(
                int(row["target_count"]),
                int(row["color_counts"][row["reference_colors"][0]]),
                int(row["color_counts"][row["reference_colors"][1]]),
                count_min=args.count_min,
                count_max=args.count_max,
            )
            for row in rows
        ),
        "all_reference_orders_valid": all(
            len(row["reference_order"]) == 2
            and len(set(row["reference_order"])) == 2
            and row["target_color"] not in row["reference_order"]
            and set(row["reference_order"]) == set(row["reference_colors"])
            for row in rows
        ),
        "unique_color_layouts": len({row["color_cell_labels"] for row in rows}),
        "unique_target_masks": len({row["cell_labels"] for row in rows}),
        "unique_raster_images": unique_rasters,
        "total_objects_range": [min(totals), max(totals)],
        "mean_total_objects": sum(totals) / len(totals),
        "color_count_correlations": color_correlations,
        "grid_rows": args.grid_rows,
        "grid_cols": args.grid_cols,
        "cell_px": args.cell_px,
        "visual_token_px": QWEN3_VL_TOKEN_PX,
        "image_size": list(expected_image_size(args.grid_rows, args.grid_cols, args.cell_px)),
        "shape": "square",
        "colors": list(colors),
        "prompt_conditions": ["count_answer", "count_with_two_references"],
        "prompt_regime": "paired within-image correct references; frozen VLM; not cross-image ICL",
        "split_stratum_key": "split_stratum",
        "question_template": "How many {target_color} squares are in this image?",
        "shortcut_exclusions": [
            "target equals either reference",
            "target equals reference sum",
            "target equals absolute reference difference",
            "reference counts are equal",
        ],
        "scientific_caveat": (
            "Fixed square size makes per-color pixel area proportional to each color count. "
            "The zero- and two-reference conditions are paired on the same images, but the "
            "two-reference prompt is necessarily longer. With exactly three groups, a model "
            "could also estimate the total and subtract the two supplied counts."
        ),
        "metadata_sha256": sha256_file(metadata_path),
        "images_sha256": sha256_tree(images_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", default="data/three_color_reference_1800")
    parser.add_argument("--count_min", type=int, default=1)
    parser.add_argument("--count_max", type=int, default=20)
    parser.add_argument("--samples_per_target_color_count", type=int, default=30)
    parser.add_argument("--colors", nargs=3, default=list(DEFAULT_COLORS))
    parser.add_argument("--grid_rows", type=int, default=10)
    parser.add_argument("--grid_cols", type=int, default=10)
    parser.add_argument("--cell_px", type=int, default=QWEN3_VL_TOKEN_PX)
    parser.add_argument("--shape_padding_px", type=int, default=4)
    parser.add_argument("--jitter_px", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--id_prefix",
        default="",
        help="Optional filename prefix for disjoint replication IDs.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    colors = validate_args(args)
    rng = random.Random(args.seed)
    output_dir = prepare_output_dir(Path(args.output_dir), overwrite=args.overwrite)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    color_to_char = {color: chr(ord("A") + index) for index, color in enumerate(colors)}
    char_to_color = {label: color for color, label in color_to_char.items()}
    rows: list[dict[str, Any]] = []
    seen_layouts: set[str] = set()
    seen_raster_digests: set[str] = set()
    reference_count_usage: Counter[int] = Counter()
    global_index = 0

    for target_color in colors:
        reference_colors = [color for color in colors if color != target_color]
        for target_count in range(args.count_min, args.count_max + 1):
            reference_pairs = sample_reference_pairs(
                target_count=target_count,
                num_pairs=args.samples_per_target_color_count,
                count_min=args.count_min,
                count_max=args.count_max,
                rng=rng,
                usage=reference_count_usage,
            )
            for pair_index, (first_reference_count, second_reference_count) in enumerate(
                reference_pairs
            ):
                color_counts = {
                    target_color: target_count,
                    reference_colors[0]: first_reference_count,
                    reference_colors[1]: second_reference_count,
                }
                color_layout = sample_color_layout(
                    color_counts,
                    color_to_char=color_to_char,
                    grid_rows=args.grid_rows,
                    grid_cols=args.grid_cols,
                    rng=rng,
                    seen_layouts=seen_layouts,
                )
                target_mask = target_mask_from_color_layout(
                    color_layout,
                    target_color=target_color,
                    color_to_char=color_to_char,
                )
                reference_order = list(reference_colors)
                if pair_index % 2:
                    reference_order.reverse()

                for _ in range(500):
                    image = render_color_grid(
                        color_layout,
                        char_to_color=char_to_color,
                        grid_rows=args.grid_rows,
                        grid_cols=args.grid_cols,
                        cell_px=args.cell_px,
                        shape_padding_px=args.shape_padding_px,
                        jitter_px=args.jitter_px,
                        rng=rng,
                    )
                    raster_digest = hashlib.sha256(image.tobytes()).hexdigest()
                    if raster_digest not in seen_raster_digests:
                        seen_raster_digests.add(raster_digest)
                        break
                else:
                    raise RuntimeError("Could not produce a raster-unique image after 500 attempts")

                image_filename = f"{args.id_prefix}{global_index:06d}.png"
                image_path = images_dir / image_filename
                image.save(image_path)
                question = f"How many {target_color} squares are in this image?"
                total_objects = sum(color_counts.values())
                row = {
                    "id": image_filename,
                    "prompt_pair_id": image_filename,
                    "schema_version": "grid-32-three-color-reference-v1",
                    "count": target_count,
                    "target_count": target_count,
                    "total_objects": total_objects,
                    "count_semantics": "target_color",
                    "target_color": target_color,
                    "target_shape": "square",
                    "colors": list(colors),
                    "color_counts": color_counts,
                    "reference_colors": reference_colors,
                    "reference_order": reference_order,
                    "reference_counts": {
                        color: color_counts[color] for color in reference_colors
                    },
                    "distractor_count": total_objects - target_count,
                    "grid_rows": args.grid_rows,
                    "grid_cols": args.grid_cols,
                    "cell_px": args.cell_px,
                    "visual_token_px": QWEN3_VL_TOKEN_PX,
                    "jitter_px": args.jitter_px,
                    "shape_padding_px": args.shape_padding_px,
                    "cell_labels": target_mask,
                    "color_cell_labels": color_layout,
                    "color_label_map": color_to_char,
                    "split_stratum": f"{target_color}:{target_count:02d}",
                    "target_equals_reference": False,
                    "target_equals_reference_sum": False,
                    "target_equals_reference_abs_difference": False,
                    "dataset_nature": "grid_aligned_three_color_within_image_references_qwen3_v1",
                    "image_path": str(output_dir / "images" / image_filename),
                    "image_sha256": sha256_file(image_path),
                    "question": question,
                }
                rows.append(row)
                global_index += 1

    metadata_path = output_dir / "metadata.jsonl"
    with metadata_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    audit = build_audit(
        rows,
        colors=colors,
        args=args,
        unique_rasters=len(seen_raster_digests),
        metadata_path=metadata_path,
        images_dir=images_dir,
    )
    audit_path = output_dir / "dataset_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    write_manifest(
        output_dir / "run_manifest.json",
        args=args,
        repo_root=REPO_ROOT,
        outputs={
            "metadata": metadata_path,
            "images": images_dir,
            "dataset_audit": audit_path,
        },
        extra={
            "prompt_conditions": ["count_answer", "count_with_two_references"],
            "split_stratum_key": "split_stratum",
        },
        notes=(
            "Minimal paired zero-/two-reference three-color dataset. Target counts are "
            "balanced over 1--20; correct reference counts use the same range and exclude "
            "copy, sum, and absolute-difference shortcuts."
        ),
    )
    print(
        f"Wrote {len(rows)} images to {output_dir}; "
        f"{args.samples_per_target_color_count} per target-color/count stratum."
    )


if __name__ == "__main__":
    main()
