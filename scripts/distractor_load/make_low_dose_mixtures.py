#!/usr/bin/env python3
"""Low-dose training mixtures (2, 5, 10% Load) added after the locked study; see
configs/finetuning/distractor_load_v1_dose_extension.json.

The original generator assigned Load to the first quota(p, t) items of a per-(split, t) random ranking that was not
saved, so the new doses cannot be cut from that exact ranking. Instead each new mixture's Load items are a nested,
target-stratified subset of the 25% mixture's Load items: within every (split, t) cell, the 25% Load ids are shuffled
once with a fixed seed and the first quota(p, t) are taken, using the generator's own quota rule. Hence
p002 ⊂ p005 ⊂ p010 ⊂ p025 ⊂ p050 ⊂ p100 in Load ids, with the same per-target-count quotas the generator would give.

Usage: python scripts/distractor_load/make_low_dose_mixtures.py
"""
import importlib.util
import json
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/distractor_load_v1"
EXT = json.loads((ROOT / "configs/finetuning/distractor_load_v1_dose_extension.json").read_text())
spec = importlib.util.spec_from_file_location("gen", ROOT / "scripts/generate_distractor_load_data.py")
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)


def read(path):
    return [json.loads(line) for line in open(path)]


def quota(split, t, p):  # identical to the generator's rule
    n_t = gen.SPLITS[split]
    base = int(np.floor(p * n_t))
    extra = round(p * n_t * 20) - 20 * base
    return base + (1 if t <= extra else 0)


def main():
    split_ids = json.loads((ROOT / "data/splits/distractor_load_v1_seed42.json").read_text())
    rows = {v: {r["id"]: r for r in read(DATA / v / "metadata.jsonl")} for v in ("clean", "load")}
    p025 = {r["id"]: r["distractor_count"] > 0 for r in read(DATA / "mix_p025" / "metadata.jsonl")}
    rng = random.Random(EXT["subset_seed"])
    order = {}  # (split, t) -> 25% Load ids in a fixed random order
    for split in ("train", "val", "test"):
        for t in range(1, 21):
            ids = sorted(i for i in split_ids[split] if p025[i] and rows["clean"][i]["target_count"] == t)
            assert len(ids) == quota(split, t, 0.25), (split, t, len(ids))
            rng.shuffle(ids)
            order[(split, t)] = ids
    for dose, mix in EXT["training_doses"].items():
        p = int(dose[1:]) / 100
        load_ids = {i for (split, t), ids in order.items() for i in ids[:quota(split, t, p)]}
        out = DATA / mix
        if out.exists():
            raise SystemExit(f"{out} exists; refusing to overwrite")
        (out / "images").mkdir(parents=True)
        mix_rows = []
        for image_id in sorted(rows["clean"]):
            source = "load" if image_id in load_ids else "clean"
            row = dict(rows[source][image_id], variant=f"{mix}:{source}")
            link = out / "images" / image_id
            link.symlink_to(Path("../..") / source / "images" / image_id)
            row["image_path"] = str(link.relative_to(ROOT))
            mix_rows.append(row)
        with (out / "metadata.jsonl").open("w") as handle:
            for row in mix_rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        a = gen.audit(mix_rows, split_ids)
        for split, ids in split_ids.items():
            a[split]["load_fraction"] = float(np.mean([i in load_ids for i in ids]))
        a["construction"] = "nested target-stratified subset of mix_p025 Load ids (distractor_load_v1_dose_extension.json)"
        (out / "dataset_audit.json").write_text(json.dumps(a, indent=2))
        print(mix, {s: (a[s]["n"], round(a[s]["load_fraction"], 4)) for s in ("train", "val", "test")})


if __name__ == "__main__":
    main()
