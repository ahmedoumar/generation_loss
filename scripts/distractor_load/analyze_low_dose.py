#!/usr/bin/env python3
"""Geometry and behaviour for the post-hoc low-dose adapters (p002, p005, p010), merged into the main tables.

analyze_dose_geometry.cell draws one random stream per model (seed 1729) across its conditions in order, so
re-running it with the new doses inserted would shift the cross-fit splits and bootstrap draws of the published
conditions. Instead the new doses get their own run, [raw, p002, p005, p010], into analysis/low_dose/. raw comes
first in both runs, so its rows must reproduce the published raw rows exactly: a check that data and code are
unchanged. The new rows are then appended to analysis/geometry_layers.csv and behaviour.csv (originals backed up
once to *_locked.csv; re-running replaces the low-dose rows, nothing else).

Usage: python scripts/distractor_load/analyze_low_dose.py [n_boot]
"""
import csv
import multiprocessing
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from genloss.distractor_load import ANALYSIS, CONTRACT, write_csv  # noqa: E402
from scripts.distractor_load.analyze_dose_geometry import cell  # noqa: E402

NEW = ["p002", "p005", "p010"]
OUT = ANALYSIS / "low_dose"


def read(path):
    return list(csv.DictReader(open(path)))


def same(a, b):
    try:
        return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(a)))
    except ValueError:
        return a == b


def main():
    n_boot = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    OUT.mkdir(parents=True, exist_ok=True)
    keys = [m["key"] for m in CONTRACT["models"]]
    with ProcessPoolExecutor(len(keys), mp_context=multiprocessing.get_context("spawn")) as ex:
        results = list(ex.map(cell, keys, [n_boot] * len(keys), [["raw", *NEW]] * len(keys), ["states"] * 2,
                              [""] * 2, [OUT] * 2))
    geo = [r for res in results for r in res[0]]
    beh = [r for res in results for r in res[1]]
    for name, new, idx in (("geometry_layers", geo, ("model", "condition", "layer")),
                           ("behaviour", beh, ("model", "condition", "domain"))):
        main_path, locked = ANALYSIS / f"{name}.csv", ANALYSIS / f"{name}_locked.csv"
        if not locked.exists():
            shutil.copy(main_path, locked)
        published = {tuple(r[k] for k in idx): r for r in read(locked) if r["condition"] == "raw"}
        bad = [(key, f) for r in new if r["condition"] == "raw"
               for key in [tuple(str(r[k]) for k in idx)] for f, v in r.items()
               if f in published[key] and not same(v, published[key][f])]
        if bad:
            raise SystemExit(f"{name}: raw rows do not reproduce the published table, e.g. {bad[:3]}")
        print(f"{name}: raw rows reproduce the published table exactly ({sum(r['condition'] == 'raw' for r in new)} rows)")
        new = [r for r in new if r["condition"] in NEW]
        write_csv(OUT / f"{name}.csv", new)
        write_csv(main_path, [r for r in read(locked)] + new)
        print(f"{name}: appended {len(new)} low-dose rows to {main_path.name}")


if __name__ == "__main__":
    main()
