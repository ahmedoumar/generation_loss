#!/usr/bin/env python3
"""Independent audit of the v2 core datasets, from the rendered pixels rather than the generator's bookkeeping.

Checks (any failure raises):
  1. counts      per image, connected components of each colour in the PNG equal the metadata (target, k1, k2).
  2. targets     d0, d1, d2 and fixed_total share every target pixel: the target-colour mask is identical.
  3. d1 vs d2    identical non-white masks (same cells, same jitter); the only differing pixels are the k2 recoloured
                 squares, which are d1-colour in d1 and the third colour in d2.
  4. design      per split: t balanced 0..9, target colour balanced, k in 2..30, |r(t, k)|, |r(t, k2)|,
                 |r(t, k2 / k)| < 0.01; fixed_total totals in {20, 30}; d0 t = 0 images are blank.
  5. mixtures    every mixture has the split's ids; d1 and d2 mixtures of a dose pick the same ids; doses are nested;
                 the distractor fraction per split equals the dose; train fractions are stratified by t.
  6. leakage     no d1 / d2 / fixed_total raster occurs in two splits; d0 rasters are unique except the t = 0 blanks.
Writes <root>/audit_v2.json.
Usage: python scripts/audit_distractor_load_v2.py [--root data/distractor_load_v2] [--split_file ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

RGB = {"red": (255, 0, 0), "blue": (0, 0, 255), "black": (0, 0, 0)}
VARIANTS = ("d0", "d1", "d2", "fixed_total")
DOSES = ("p005", "p010", "p025", "p050", "p100")


def load_meta(root, variant):
    return {json.loads(line)["id"]: json.loads(line) for line in open(root / variant / "metadata.jsonl")}


def masks(path):
    a = np.asarray(Image.open(path).convert("RGB"))
    return {c: np.all(a == v, -1) for c, v in RGB.items()}, a


def n_components(mask):
    return int(ndimage.label(mask)[1])


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.corrcoef(a, b)[0, 1])


def check(cond, msg, failures):
    if not cond:
        failures.append(msg)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="data/distractor_load_v2")
    ap.add_argument("--split_file", default="data/splits/distractor_load_v2_seed2026.json")
    args = ap.parse_args()
    root = Path(args.root)
    split = json.loads(Path(args.split_file).read_text())
    meta = {v: load_meta(root, v) for v in VARIANTS}
    split_of = {i: s for s, ids in split.items() for i in ids}
    failures, report = [], {}

    # 1-3 pixel checks
    n_checked = 0
    rasters = defaultdict(lambda: defaultdict(set))  # variant -> raster -> splits
    for i in sorted(meta["d0"]):
        m0 = meta["d0"][i]
        tc = m0["target_color"]
        mk, a0 = {}, {}
        for v in VARIANTS:
            if i not in meta[v]:
                continue
            row = meta[v][i]
            mk[v], a0[v] = masks(root / v / "images" / i)
            rasters[v][hashlib.sha256(a0[v].tobytes()).hexdigest()].add(split_of[i])
            check(n_components(mk[v][tc]) == row["target_count"], f"{v}/{i}: target components", failures)
            if row["distractor_count_1"]:
                check(n_components(mk[v][row["distractor_color"]]) == row["distractor_count_1"], f"{v}/{i}: k1", failures)
            if row["distractor_count_2"]:
                check(n_components(mk[v][row["distractor_color_2"]]) == row["distractor_count_2"], f"{v}/{i}: k2", failures)
            used = {tc, row["distractor_color"], row["distractor_color_2"]} - {None}
            for c in set(RGB) - used:
                check(not mk[v][c].any(), f"{v}/{i}: unexpected colour {c}", failures)
            nonwhite = ~np.all(a0[v] == 255, -1)
            check(nonwhite.sum() == sum(mk[v][c].sum() for c in RGB), f"{v}/{i}: antialiased or stray pixels", failures)
        for v in mk:
            check(np.array_equal(mk[v][tc], mk["d0"][tc]), f"{v}/{i}: target pixels differ from d0", failures)
        nw1, nw2 = ~np.all(a0["d1"] == 255, -1), ~np.all(a0["d2"] == 255, -1)
        check(np.array_equal(nw1, nw2), f"{i}: d1/d2 occupied pixels differ", failures)
        diff = np.any(a0["d1"] != a0["d2"], -1)
        c2 = meta["d2"][i]["distractor_color_2"]
        check(np.array_equal(diff, mk["d2"][c2]), f"{i}: d1/d2 differ outside the recoloured squares", failures)
        check(meta["d1"][i]["distractor_count"] == meta["d2"][i]["distractor_count"], f"{i}: d1/d2 total k differs", failures)
        check(meta["d1"][i]["distractor_color"] == meta["d2"][i]["distractor_color"], f"{i}: d1/d2 first colour", failures)
        if m0["target_count"] == 0:
            check(not ~np.all(a0["d0"] == 255, -1).any(), f"{i}: d0 t=0 not blank", failures)
        n_checked += 1
    report["pixel_checked_ids"] = n_checked

    # 4 design
    for s, ids in split.items():
        d1 = [meta["d1"][i] for i in ids]
        t = np.array([r["target_count"] for r in d1])
        k = np.array([r["distractor_count"] for r in d1])
        k2 = np.array([meta["d2"][i]["distractor_count_2"] for i in ids])
        rec = dict(n=len(ids), t_counts=dict(sorted(Counter(t.tolist()).items())),
                   colours=dict(Counter(r["target_color"] for r in d1)), k_range=[int(k.min()), int(k.max())],
                   r_t_k=corr(t, k), r_t_k2=corr(t, k2), r_t_k2frac=corr(t, k2 / k), k2_min=int(k2.min()),
                   k1_min=int((k - k2).min()))
        check(set(t.tolist()) == set(range(10)) and len(set(Counter(t.tolist()).values())) == 1, f"{s}: t unbalanced", failures)
        cc = Counter(r["target_color"] for r in d1).values()
        check(max(cc) - min(cc) <= 10, f"{s}: target colours unbalanced {dict(Counter(r['target_color'] for r in d1))}", failures)
        check(k.min() >= 2 and k.max() <= 30, f"{s}: k out of range", failures)
        check(rec["k2_min"] >= 1 and rec["k1_min"] >= 1, f"{s}: a d2 image lacks one distractor colour", failures)
        for key in ("r_t_k", "r_t_k2", "r_t_k2frac"):
            check(abs(rec[key]) < 0.01, f"{s}: {key} = {rec[key]:.4f}", failures)
        report[f"design_{s}"] = rec
    ft = [meta["fixed_total"][i] for i in split["test"]]
    totals = Counter(r["total_objects"] for r in ft)
    check(set(totals) == {20, 30} and len(ft) == len(split["test"]), f"fixed_total totals {totals}", failures)
    check(all(r["distractor_groups"] == 1 for r in ft), "fixed_total has more than one distractor colour", failures)
    tft = np.array([r["target_count"] for r in ft])
    report["fixed_total"] = dict(n=len(ft), totals=dict(totals), r_t_k=corr(tft, [r["distractor_count"] for r in ft]),
                                 r_t_total=corr(tft, [r["total_objects"] for r in ft]))
    check(abs(report["fixed_total"]["r_t_total"]) < 0.01, "fixed_total: t correlates with the total", failures)

    # 5 mixtures
    p000 = load_meta(root, "mix_p000")
    check(all(r["distractor_count"] == 0 for r in p000.values()), "mix_p000 contains distractors", failures)
    chosen = {}
    for src in ("d1", "d2"):
        prev = set()
        for dose in DOSES:
            mix = load_meta(root, f"mix_{src}_{dose}")
            check(set(mix) == set(meta["d0"]), f"mix_{src}_{dose}: id set", failures)
            pick = {i for i, r in mix.items() if r["distractor_count"] > 0}
            for i in pick:
                check(mix[i]["image_sha256"] == meta[src][i]["image_sha256"], f"mix_{src}_{dose}/{i}: wrong source", failures)
            check(prev <= pick, f"mix_{src}_{dose}: not nested in the previous dose", failures)
            prev = pick
            chosen[(src, dose)] = pick
            p = int(dose[1:]) / 100
            for s, ids in split.items():
                frac = np.mean([i in pick for i in ids])
                check(abs(frac - p) < 1e-9, f"mix_{src}_{dose} {s}: fraction {frac}", failures)
                per_t = Counter(meta["d0"][i]["target_count"] for i in ids if i in pick)
                n_t = len(ids) // 10
                check(max(per_t.values(), default=0) - min([per_t.get(v, 0) for v in range(10)]) <= 1 and
                      all(abs(per_t.get(v, 0) - p * n_t) <= 1 for v in range(10)), f"mix_{src}_{dose} {s}: not stratified", failures)
    for dose in DOSES:
        check(chosen[("d1", dose)] == chosen[("d2", dose)], f"{dose}: d1 and d2 mixtures pick different ids", failures)

    # 6 leakage across splits
    for v in VARIANTS:
        multi = [h for h, ss in rasters[v].items() if len(ss) > 1]
        if v == "d0":
            blanks = {hashlib.sha256(np.full((320, 320, 3), 255, np.uint8).tobytes()).hexdigest()}
            multi = [h for h in multi if h not in blanks]
        check(not multi, f"{v}: {len(multi)} rasters occur in more than one split", failures)
    report["unique_rasters"] = {v: len(rasters[v]) for v in VARIANTS}

    report["failures"] = failures
    report["passed"] = not failures
    (root / "audit_v2.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "failures"}, indent=1))
    if failures:
        print(f"{len(failures)} FAILURES, first 20:", *failures[:20], sep="\n  ")
        raise SystemExit(1)
    print("AUDIT PASSED")


if __name__ == "__main__":
    main()
