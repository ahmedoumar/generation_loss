#!/usr/bin/env python3
"""Generate the v2 core datasets (d0, d1, d2, fixed_total) and the nested training-dose mixtures, once.

Contract: configs/finetuning/distractor_load_v2.json. One id space of 2,580 images (1,080 train / 500 val / 1,000
test; 108 / 50 / 100 per target count t = 0..9). Every id has the same target squares (cells and pixel jitter) in
every variant, so variants differ only in their distractors:

  d0           targets only (t = 0 is a blank image).
  d1           targets plus k distractors of one colour; k uniform on 2..30 within each split, independent of t.
  d2           the d1 image with k2 of its k distractors recoloured to the third colour (k2 uniform on 1..k-1, so both
               distractor colours are present). Same cells, same total k, same pixels except that colour change.
  fixed_total  test ids only: the same targets plus T - t distractors of the d1 colour at freshly sampled cells,
               T in {20, 30} alternating within each target count, so t varies while the total is fixed.
  mix_*        training-dose mixtures: mix_p000 is d0 everywhere; mix_d1_pXXX / mix_d2_pXXX use the d1 / d2 image for
               a nested, target-stratified fraction p of the train, val and test ids and the d0 image otherwise. The d1
               and d2 mixtures of a dose use exactly the same ids. Images are symlinks to the variant folders.

Target colours are balanced over red/blue/black. Squares are fixed-size (area tracks count; see the contract).
Usage: python scripts/generate_distractor_load_v2_data.py [--output_root ... --split_file ... --seed ...]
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

from genloss.artifacts import prepare_output_dir, sha256_file, sha256_tree  # noqa: E402
from genloss.manifest import write_manifest  # noqa: E402
from genloss.splits import write_split_file  # noqa: E402

SCHEMA = "grid-32-distractor-load-v2"
COLORS = ("red", "blue", "black")
T_VALUES = tuple(range(0, 10))
SPLITS = {"train": 108, "val": 50, "test": 100}  # per target count
K_RANGE = (2, 30)
FIXED_TOTALS = (20, 30)
DOSES = (0.05, 0.10, 0.25, 0.50, 1.00)
SOURCES = ("d1", "d2")
GRID, CELL_PX, PADDING_PX, JITTER_PX = 10, 32, 4, 2
EMPTY, TARGET, DISTRACTOR = ".", "T", "D"
MAX_ABS_R = 0.01


def corr(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0


def assign_k(t_values: list[int], rng: random.Random) -> list[int]:
    """k uniform on K_RANGE, independent of t by construction (as in v1, with |r(t, k)| < MAX_ABS_R).

    The repeated k levels are sorted and dealt in rounds of one value per target count (random order each round), so
    every target count receives one value from each k band.
    """
    lo, hi = K_RANGE
    n_levels = hi - lo + 1
    levels = sorted(lo + i % n_levels for i in range(len(t_values)))
    targets = sorted(set(t_values))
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
        if abs(corr(t_values, out)) < MAX_ABS_R:
            return out
    raise RuntimeError("Could not find an independent k assignment")


def assign_k2(t_values: list[int], k_values: list[int], rng: random.Random) -> list[int]:
    """Recoloured count k2 uniform on 1..k-1 per image, redrawn until k2 and k2/k are uncorrelated with t."""
    for _ in range(10000):
        k2 = [rng.randint(1, k - 1) for k in k_values]
        frac = [a / b for a, b in zip(k2, k_values)]
        if abs(corr(t_values, k2)) < MAX_ABS_R and abs(corr(t_values, frac)) < MAX_ABS_R:
            return k2
    raise RuntimeError("Could not find an independent k2 assignment")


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


def write_variant(out_dir: Path, image_id: str, variant: str, s: dict[str, Any], groups: list[tuple[str, list[int]]],
                  seen: set[str]) -> dict[str, Any]:
    """groups: [(colour, cells)] of distractors, the d1 colour first."""
    t = len(s["target_cells"])
    cells = {i: s["target_color"] for i in s["target_cells"]}
    for colour, idx in groups:
        cells.update({i: colour for i in idx})
    image = render(cells, s["jitter"])
    digest = hashlib.sha256(image.tobytes()).hexdigest()
    blank_allowed = variant == "d0" and t == 0  # every d0 t = 0 image is the same blank canvas, by design
    if digest in seen and not blank_allowed:
        raise RuntimeError(f"Duplicate raster for {variant}/{image_id}")
    seen.add(digest)
    path = out_dir / "images" / image_id
    image.save(path)
    char = {c: chr(ord("A") + i) for i, c in enumerate(COLORS)}
    labels, colours = [EMPTY] * GRID * GRID, [EMPTY] * GRID * GRID
    for i in s["target_cells"]:
        labels[i], colours[i] = TARGET, char[s["target_color"]]
    for colour, idx in groups:
        for i in idx:
            labels[i], colours[i] = DISTRACTOR, char[colour]
    counts = [len(idx) for _, idx in groups if idx]
    k = sum(counts)
    colour_counts = {s["target_color"]: t} if t else {}
    colour_counts.update({c: len(idx) for c, idx in groups if idx})
    k1 = len(groups[0][1]) if groups else 0
    k2 = len(groups[1][1]) if len(groups) > 1 else 0
    return {
        "id": image_id,
        "schema_version": SCHEMA,
        "variant": variant,
        "split": s["split"],
        "count": t,
        "target_count": t,
        "distractor_count": k,
        "distractor_count_1": k1,
        "distractor_count_2": k2,
        "distractor_groups": len(counts),
        "total_objects": t + k,
        "count_semantics": "target_color",
        "target_color": s["target_color"],
        "distractor_color": groups[0][0] if k1 else None,
        "distractor_color_2": groups[1][0] if k2 else None,
        "target_shape": "square",
        "colors": list(COLORS),
        "color_counts": colour_counts,
        "grid_rows": GRID,
        "grid_cols": GRID,
        "cell_px": CELL_PX,
        "jitter_px": JITTER_PX,
        "shape_padding_px": PADDING_PX,
        "cell_labels": "".join(labels),
        "color_cell_labels": "".join(colours),
        "color_label_map": char,
        "split_stratum": f"{s['target_color']}:{t:02d}",
        "image_path": str(path),
        "image_sha256": sha256_file(path),
        "raster_sha256": digest,
        "question": f"How many {s['target_color']} squares are in this image?",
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
        k2 = np.array([r["distractor_count_2"] for r in present], float)
        rec = {
            "n": len(present),
            "target_counts": dict(sorted(Counter(int(v) for v in t).items())),
            "target_colors": dict(Counter(r["target_color"] for r in present)),
            "distractor_groups": dict(Counter(r["distractor_groups"] for r in present)),
            "distractor_range": [int(k.min()), int(k.max())],
            "distractor_mean": float(k.mean()),
            "r_target_distractor": corr(t, k) if k.std() > 0 else None,
            "r_target_total": corr(t, t + k) if (t + k).std() > 0 else None,
            "max_objects": int((t + k).max()),
        }
        if k2.std() > 0:
            rec.update(k2_range=[int(k2.min()), int(k2.max())], r_target_k2=corr(t, k2),
                       r_target_k2_fraction=corr(t, k2 / np.where(k > 0, k, 1)), r_k_k2=corr(k, k2))
        out[name] = rec
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_root", default="data/distractor_load_v2")
    parser.add_argument("--split_file", default="data/splits/distractor_load_v2_seed2026.json")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    rng = random.Random(args.seed)
    root = Path(args.output_root)
    if root.exists() and any(root.iterdir()) and not args.overwrite:
        raise FileExistsError(f"{root} is not empty; rerun with --overwrite")
    if Path(args.split_file).exists() and not args.overwrite:
        raise FileExistsError(f"{args.split_file} exists; rerun with --overwrite")

    # ids, split membership, target colour and the two distractor colours (d1 colour first)
    specs: dict[str, dict[str, Any]] = {}
    split_ids: dict[str, list[str]] = {s: [] for s in SPLITS}
    index = 0
    for split, per_t in SPLITS.items():
        for t in T_VALUES:
            for j in range(per_t):
                image_id = f"{index:06d}.png"
                target_color = COLORS[(j + t) % 3]
                others = [c for c in COLORS if c != target_color]
                first = others[(j // 3 + t) % 2]
                specs[image_id] = dict(split=split, t=t, target_color=target_color, color_1=first,
                                       color_2=next(c for c in others if c != first))
                split_ids[split].append(image_id)
                index += 1
    for split, ids in split_ids.items():
        ts = [specs[i]["t"] for i in ids]
        ks = assign_k(ts, rng)
        k2s = assign_k2(ts, ks, rng)
        for image_id, k, k2 in zip(ids, ks, k2s):
            specs[image_id].update(k=k, k2=k2)
        rng.shuffle(ids)
    seen_t: Counter[int] = Counter()  # fixed totals alternate within each target count on the test split
    for image_id in sorted(split_ids["test"]):
        s = specs[image_id]
        s["T"] = FIXED_TOTALS[seen_t[s["t"]] % 2]
        seen_t[s["t"]] += 1

    # layouts: shared target cells and jitter. Target layouts are unique per colour for t >= 1 (so d0 rasters are
    # unique); d1 layouts are unique overall.
    seen_targets: set[str] = set()
    seen_d1: set[str] = set()
    for image_id in sorted(specs):
        s = specs[image_id]
        while True:
            cells = rng.sample(range(GRID * GRID), s["t"] + s["k"])
            tkey = s["target_color"] + ":" + ",".join(map(str, sorted(cells[: s["t"]])))
            dkey = tkey + "|" + s["color_1"] + ":" + ",".join(map(str, sorted(cells[s["t"]:])))
            if (s["t"] == 0 or tkey not in seen_targets) and dkey not in seen_d1:
                seen_targets.add(tkey)
                seen_d1.add(dkey)
                break
        s["target_cells"], s["d1_cells"] = cells[: s["t"]], cells[s["t"]:]
        recolour = set(rng.sample(s["d1_cells"], s["k2"]))
        s["d2_cells_1"] = [i for i in s["d1_cells"] if i not in recolour]
        s["d2_cells_2"] = [i for i in s["d1_cells"] if i in recolour]
        s["jitter"] = {i: (rng.randint(-JITTER_PX, JITTER_PX), rng.randint(-JITTER_PX, JITTER_PX))
                       for i in range(GRID * GRID)}
        if "T" in s:
            free = [i for i in range(GRID * GRID) if i not in set(s["target_cells"])]
            s["ft_cells"] = rng.sample(free, s["T"] - s["t"])

    variants = {
        "d0": lambda s: [],
        "d1": lambda s: [(s["color_1"], s["d1_cells"])],
        "d2": lambda s: [(s["color_1"], s["d2_cells_1"]), (s["color_2"], s["d2_cells_2"])],
        "fixed_total": lambda s: [(s["color_1"], s["ft_cells"])] if "T" in s else None,
    }
    variant_rows: dict[str, dict[str, dict[str, Any]]] = {}
    for variant, groups in variants.items():
        out_dir = prepare_output_dir(root / variant, overwrite=args.overwrite)
        (out_dir / "images").mkdir()
        seen: set[str] = set()
        rows = []
        for image_id in sorted(specs):
            g = groups(specs[image_id])
            if g is None:
                continue
            rows.append(write_variant(out_dir, image_id, variant, specs[image_id], g, seen))
        with (out_dir / "metadata.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        variant_rows[variant] = {r["id"]: r for r in rows}
        (out_dir / "dataset_audit.json").write_text(json.dumps(audit(rows, split_ids), indent=2))
        print(f"{variant}: {len(rows)} images", flush=True)

    # nested, target-stratified dose assignment: rank ids within (split, t); the first quota(t, p) ranks use the
    # distractor image. Quotas are floor(p * n_t) plus one for the first `extra` target counts in a fixed random order
    # of t, so the split total equals round(p * N) and quotas never decrease with p (asserted).
    position: dict[str, tuple[str, int, int]] = {}
    for split, ids in split_ids.items():
        for t in T_VALUES:
            group = sorted(i for i in ids if specs[i]["t"] == t)
            rng.shuffle(group)
            for r, image_id in enumerate(group):
                position[image_id] = (split, t, r)
    extra_order = list(T_VALUES)
    rng.shuffle(extra_order)
    rank_of_t = {t: i for i, t in enumerate(extra_order)}

    def quota(split: str, t: int, p: float) -> int:
        n_t = SPLITS[split]
        base = int(np.floor(p * n_t + 1e-9))
        extra = round(p * n_t * len(T_VALUES)) - len(T_VALUES) * base
        return base + (1 if rank_of_t[t] < extra else 0)

    for split in SPLITS:
        for t in T_VALUES:
            q = [quota(split, t, p) for p in DOSES]
            assert q == sorted(q) and q[-1] == SPLITS[split], (split, t, q)

    def uses_distractors(image_id: str, p: float) -> bool:
        split, t, r = position[image_id]
        return r < quota(split, t, p)

    mixtures = {"mix_p000": (None, 0.0)}
    mixtures.update({f"mix_{src}_p{round(p * 100):03d}": (src, p) for src in SOURCES for p in DOSES})
    for name, (src, p) in mixtures.items():
        out_dir = prepare_output_dir(root / name, overwrite=args.overwrite)
        (out_dir / "images").mkdir()
        rows = []
        for image_id in sorted(specs):
            source = src if (src is not None and uses_distractors(image_id, p)) else "d0"
            row = dict(variant_rows[source][image_id], variant=f"{name}:{source}")
            link = out_dir / "images" / image_id
            link.symlink_to(Path("../..") / source / "images" / image_id)
            row["image_path"] = str(link)
            rows.append(row)
        with (out_dir / "metadata.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        mix_audit = audit(rows, split_ids)
        for split, ids in split_ids.items():
            members = set(ids)
            mix_audit[split]["distractor_fraction"] = float(np.mean([r["distractor_count"] > 0 for r in rows
                                                                     if r["id"] in members]))
        (out_dir / "dataset_audit.json").write_text(json.dumps(mix_audit, indent=2))
        print(f"{name}: train distractor fraction {mix_audit['train']['distractor_fraction']:.3f}", flush=True)

    write_split_file(args.split_file, split_ids)
    write_manifest(
        root / "run_manifest.json",
        args=args,
        repo_root=REPO_ROOT,
        outputs={"split_file": Path(args.split_file),
                 **{v: root / v / "metadata.jsonl" for v in variants},
                 **{m: root / m / "metadata.jsonl" for m in mixtures}},
        extra={"images_sha256": {v: sha256_tree(root / v / "images") for v in variants}},
        notes="v2 matched d0/d1/d2/fixed-total datasets (t = 0..9) with nested d1 and d2 training-dose mixtures.",
    )


if __name__ == "__main__":
    main()
