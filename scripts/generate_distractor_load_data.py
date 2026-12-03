#!/usr/bin/env python3
"""Generate the matched distractor-load datasets (Clean, Load, Fixed-total) and training-dose mixtures.

One id space of 2,080 images (1,080 train / 500 val / 500 test, 104 per target count 1--20). Every id has the
same target squares (cells and pixel jitter) in every variant:

  clean        targets only.
  load         targets plus one distractor colour; distractor count k is uniform on 1--40 within each split and
               independent of the target count (|r| < 0.01 per split).
  fixed_total  test ids only: the same targets plus T - t distractors, T in {25, 35} alternating within each
               target count, so target count varies while total count is held fixed.
  mix_pXXX     training-dose mixtures: a nested, target-stratified fraction p of train/val/test ids uses the load
               image and the rest the clean image (images are symlinks; metadata is the chosen variant's row).

Target colours are balanced over red/blue/black; the distractor colour alternates between the two other colours.
Squares are fixed-size, so per-colour pixel area is proportional to count (deferred size-varied set addresses this).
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

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
for candidate in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from genloss.artifacts import prepare_output_dir, sha256_file, sha256_tree
from genloss.manifest import write_manifest
from genloss.splits import write_split_file

COLORS = ("red", "blue", "black")
SPLITS = {"train": 54, "val": 25, "test": 25}  # per target count
K_RANGE = (1, 40)
FIXED_TOTALS = (25, 35)
DOSES = (0.0, 0.25, 0.5, 1.0)
GRID, CELL_PX, PADDING_PX, JITTER_PX = 10, 32, 4, 2
EMPTY, TARGET, DISTRACTOR = ".", "T", "D"


def assign_k(t_values: list[int], rng: random.Random, n_levels: int) -> list[int]:
    """Uniform k over K_RANGE, independent of t by construction.

    The repeated k levels are sorted and dealt in rounds of one value per target count (random order each round),
    so every target count receives one value from each k band; retried until |r(t, k)| < 0.01.
    """

    lo, _ = K_RANGE
    levels = sorted(lo + i % n_levels for i in range(len(t_values)))
    targets = sorted(set(t_values))
    t = np.array(t_values, float)
    for _ in range(1000):
        hands: dict[int, list[int]] = {v: [] for v in targets}
        for start in range(0, len(levels), len(targets)):
            order = list(targets)
            rng.shuffle(order)
            for v, k in zip(order, levels[start:start + len(targets)]):
                hands[v].append(k)
        for hand in hands.values():
            rng.shuffle(hand)
        out = [hands[v].pop() for v in t_values]
        if abs(np.corrcoef(t, np.array(out, float))[0, 1]) < 0.01:
            return out
    raise RuntimeError("Could not find an independent k assignment")


def render(cells: dict[int, str], jitter: dict[int, tuple[int, int]]) -> Image.Image:
    image = Image.new("RGB", (GRID * CELL_PX, GRID * CELL_PX), "white")
    draw = ImageDraw.Draw(image)
    for index, color in cells.items():
        row, col = divmod(index, GRID)
        dx, dy = jitter[index]
        x1, y1 = col * CELL_PX + PADDING_PX + dx, row * CELL_PX + PADDING_PX + dy
        x2, y2 = (col + 1) * CELL_PX - 1 - PADDING_PX + dx, (row + 1) * CELL_PX - 1 - PADDING_PX + dy
        draw.rectangle((x1, y1, x2, y2), fill=color, outline=color)
    return image


def layout_strings(target_cells, distractor_cells, target_color, distractor_color):
    labels = [EMPTY] * GRID * GRID
    colours = [EMPTY] * GRID * GRID
    char = {c: chr(ord("A") + i) for i, c in enumerate(COLORS)}
    for i in target_cells:
        labels[i], colours[i] = TARGET, char[target_color]
    for i in distractor_cells:
        labels[i], colours[i] = DISTRACTOR, char[distractor_color]
    return "".join(labels), "".join(colours), char


def write_variant(out_dir: Path, image_id: str, variant: str, spec: dict[str, Any], seen: set[str]) -> dict[str, Any]:
    t, k = len(spec["target_cells"]), len(spec["distractor_cells"])
    cells = {i: spec["target_color"] for i in spec["target_cells"]}
    cells.update({i: spec["distractor_color"] for i in spec["distractor_cells"]})
    image = render(cells, spec["jitter"])
    digest = hashlib.sha256(image.tobytes()).hexdigest()
    if digest in seen:
        raise RuntimeError(f"Duplicate raster for {variant}/{image_id}")
    seen.add(digest)
    path = out_dir / "images" / image_id
    image.save(path)
    cell_labels, colour_labels, char = layout_strings(
        spec["target_cells"], spec["distractor_cells"], spec["target_color"], spec["distractor_color"])
    colour_counts = {spec["target_color"]: t}
    if k:
        colour_counts[spec["distractor_color"]] = k
    return {
        "id": image_id,
        "schema_version": "grid-32-distractor-load-v1",
        "variant": variant,
        "split": spec["split"],
        "count": t,
        "target_count": t,
        "distractor_count": k,
        "total_objects": t + k,
        "count_semantics": "target_color",
        "target_color": spec["target_color"],
        "distractor_color": spec["distractor_color"] if k else None,
        "target_shape": "square",
        "colors": list(COLORS),
        "color_counts": colour_counts,
        "grid_rows": GRID,
        "grid_cols": GRID,
        "cell_px": CELL_PX,
        "jitter_px": JITTER_PX,
        "shape_padding_px": PADDING_PX,
        "cell_labels": cell_labels,
        "color_cell_labels": colour_labels,
        "color_label_map": char,
        "split_stratum": f"{spec['target_color']}:{t:02d}",
        "image_path": str(path),
        "image_sha256": sha256_file(path),
        "question": f"How many {spec['target_color']} squares are in this image?",
    }


def audit(rows: list[dict[str, Any]], split_ids: dict[str, list[str]]) -> dict[str, Any]:
    by_id = {r["id"]: r for r in rows}
    out: dict[str, Any] = {"n_examples": len(rows)}
    for name, ids in split_ids.items():
        present = [by_id[i] for i in ids if i in by_id]
        if not present:
            continue
        t = np.array([r["target_count"] for r in present], float)
        k = np.array([r["distractor_count"] for r in present], float)
        out[name] = {
            "n": len(present),
            "target_counts": dict(sorted(Counter(int(v) for v in t).items())),
            "target_colors": dict(Counter(r["target_color"] for r in present)),
            "distractor_range": [int(k.min()), int(k.max())],
            "distractor_mean": float(k.mean()),
            "r_target_distractor": float(np.corrcoef(t, k)[0, 1]) if k.std() > 0 else None,
            "r_target_total": float(np.corrcoef(t, t + k)[0, 1]) if (t + k).std() > 0 else None,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_root", default="data/distractor_load_v1")
    parser.add_argument("--split_file", default="data/splits/distractor_load_v1_seed42.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    rng = random.Random(args.seed)
    root = Path(args.output_root)
    if root.exists() and any(root.iterdir()) and not args.overwrite:
        raise FileExistsError(f"{root} is not empty; rerun with --overwrite")

    # ids, split membership and target colours
    specs: dict[str, dict[str, Any]] = {}
    split_ids: dict[str, list[str]] = {s: [] for s in SPLITS}
    index = 0
    for split, per_t in SPLITS.items():
        for t in range(1, 21):
            for j in range(per_t):
                image_id = f"{index:06d}.png"
                target_color = COLORS[(j + t) % 3]
                others = [c for c in COLORS if c != target_color]
                specs[image_id] = dict(split=split, t=t, target_color=target_color,
                                       distractor_color=others[(j // 3 + t) % 2])
                split_ids[split].append(image_id)
                index += 1
    n_levels = K_RANGE[1] - K_RANGE[0] + 1
    for split, ids in split_ids.items():
        for image_id, k in zip(ids, assign_k([specs[i]["t"] for i in ids], rng, n_levels)):
            specs[image_id]["k"] = k
        rng.shuffle(ids)
    # fixed totals alternate within each target count on the test split
    seen_t: Counter[int] = Counter()
    for image_id in sorted(split_ids["test"]):
        s = specs[image_id]
        s["T"] = FIXED_TOTALS[seen_t[s["t"]] % 2]
        seen_t[s["t"]] += 1

    # layouts: shared target cells and jitter; distractors only in load / fixed_total
    seen_layouts: set[str] = set()
    for image_id, s in specs.items():
        while True:
            cells = rng.sample(range(GRID * GRID), s["t"] + s["k"])
            key = s["target_color"] + ":" + ",".join(map(str, sorted(cells[: s["t"]])))
            if key not in seen_layouts:
                seen_layouts.add(key)
                break
        s["target_cells"], s["load_distractors"] = cells[: s["t"]], cells[s["t"]:]
        s["jitter"] = {i: (rng.randint(-JITTER_PX, JITTER_PX), rng.randint(-JITTER_PX, JITTER_PX))
                       for i in range(GRID * GRID)}
        if "T" in s:
            free = [i for i in range(GRID * GRID) if i not in set(s["target_cells"])]
            s["fixed_distractors"] = rng.sample(free, s["T"] - s["t"])

    variants = {
        "clean": lambda s: [],
        "load": lambda s: s["load_distractors"],
        "fixed_total": lambda s: s.get("fixed_distractors"),
    }
    variant_rows: dict[str, list[dict[str, Any]]] = {}
    for variant, distractors in variants.items():
        out_dir = prepare_output_dir(root / variant, overwrite=args.overwrite)
        (out_dir / "images").mkdir()
        seen: set[str] = set()
        rows = []
        for image_id in sorted(specs):
            s = specs[image_id]
            cells = distractors(s)
            if cells is None:
                continue
            rows.append(write_variant(out_dir, image_id, variant, dict(s, distractor_cells=cells), seen))
        with (out_dir / "metadata.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        variant_rows[variant] = rows
        (out_dir / "dataset_audit.json").write_text(json.dumps(audit(rows, split_ids), indent=2))
        print(f"{variant}: {len(rows)} images")

    # nested, target-stratified dose assignment: rank ids within (split, t); the first quota[t] ranks use load,
    # with quotas floor(p * n_t) plus one for the first targets until the split total equals round(p * N)
    position: dict[str, tuple[str, int, int]] = {}
    for split, ids in split_ids.items():
        for t in range(1, 21):
            group = [i for i in ids if specs[i]["t"] == t]
            rng.shuffle(group)
            for r, image_id in enumerate(group):
                position[image_id] = (split, t, r)

    def quota(split: str, t: int, p: float) -> int:
        n_t = SPLITS[split]
        base = int(np.floor(p * n_t))
        extra = round(p * n_t * 20) - 20 * base
        return base + (1 if t <= extra else 0)

    def uses_load(image_id: str, p: float) -> bool:
        split, t, r = position[image_id]
        return r < quota(split, t, p)

    by_variant = {v: {r["id"]: r for r in rows} for v, rows in variant_rows.items()}
    for p in DOSES:
        out_dir = prepare_output_dir(root / f"mix_p{round(p * 100):03d}", overwrite=args.overwrite)
        (out_dir / "images").mkdir()
        rows = []
        for image_id in sorted(specs):
            source = "load" if uses_load(image_id, p) else "clean"
            row = dict(by_variant[source][image_id], variant=f"mix_p{round(p * 100):03d}:{source}")
            link = out_dir / "images" / image_id
            link.symlink_to(Path("../..") / source / "images" / image_id)
            row["image_path"] = str(link)
            rows.append(row)
        with (out_dir / "metadata.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        mix_audit = audit(rows, split_ids)
        for split, ids in split_ids.items():
            mix_audit[split]["load_fraction"] = float(np.mean([uses_load(i, p) for i in ids]))
        (out_dir / "dataset_audit.json").write_text(json.dumps(mix_audit, indent=2))
        print(f"mix p={p:.2f}: train load fraction {mix_audit['train']['load_fraction']:.3f}")

    write_split_file(args.split_file, split_ids)
    write_manifest(
        root / "run_manifest.json",
        args=args,
        repo_root=REPO_ROOT,
        outputs={"split_file": Path(args.split_file),
                 **{v: root / v / "metadata.jsonl" for v in variants},
                 **{f"mix_p{round(p * 100):03d}": root / f"mix_p{round(p * 100):03d}" / "metadata.jsonl" for p in DOSES}},
        extra={"images_sha256": {v: sha256_tree(root / v / "images") for v in variants}},
        notes="Matched Clean/Load/Fixed-total distractor-load datasets with nested training-dose mixtures.",
    )


if __name__ == "__main__":
    main()
