#!/usr/bin/env python3
"""Prompt-order control: the RQ1-RQ3 geometry of analyze_dose_geometry.cell, unchanged, on states collected with
collect_states.py --order, at two sites.

  orders  image_first (canonical prompt), question_first (Q <image> Answer:), sandwich (Q <image> Q Answer:)
  sites   prompt_final  the token every other analysis uses; image_first reads the canonical states/ (the
                        recollection is verified bit-identical at collection time and not stored twice)
          image_mean    mean over image-token positions. In image_first these cannot see the question (causal
                        attention), so their S is the question-blind baseline. sandwich shares question_first's
                        prefix (equal up to batch-padding noise), so only question_first is run.

transition = relative depth (as in the figures) at which S first falls below 0.5, linearly interpolated: the
midpoint between coding a distractor as a target (1) and ignoring it (0); NaN if it never does.

Writes analysis/prompt_order/{geometry_layers,behaviour,transition}.csv and lattices per run.
Usage: python scripts/distractor_load/analyze_prompt_order.py [n_boot]
"""
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_dose_geometry import cell  # noqa: E402
from genloss.distractor_load import ANALYSIS, CONDITIONS, CONTRACT, write_csv  # noqa: E402

# (order, site suffix, states folder under the model's results)
RUNS = [("image_first", "", "states"),
        ("question_first", "", "states_order/question_first"),
        ("sandwich", "", "states_order/sandwich"),
        ("image_first", "_image", "states_order/image_first"),
        ("question_first", "_image", "states_order/question_first")]
PO = ANALYSIS / "prompt_order"


def run(model_key, order, site, states, n_boot):
    out = PO / f"{order}{site}"
    out.mkdir(parents=True, exist_ok=True)
    rows, behaviour = cell(model_key, n_boot, CONDITIONS, states, site, out)
    tag = dict(order=order, site="image_mean" if site else "prompt_final")
    return [{**tag, **r} for r in rows], [] if site else [{**tag, **r} for r in behaviour]


def depth(layer, n):
    return 1.0 if layer == "final_norm" else int(layer.split("_")[1]) / (n + 1)


def transitions(rows):
    out = []
    for key in sorted({(r["model"], r["order"], r["site"], r["condition"]) for r in rows}):
        sub = [r for r in rows if (r["model"], r["order"], r["site"], r["condition"]) == key]
        n = max(int(r["layer"].split("_")[1]) for r in sub if r["layer"].startswith("block"))
        x = np.array([depth(r["layer"], n) for r in sub])
        o = np.argsort(x)
        x, S = x[o], np.array([r["S"] for r in sub], float)[o]
        below = np.flatnonzero((S[1:] < 0.5) & (S[:-1] >= 0.5))
        if len(below):
            i = below[0]
            tr = x[i] + (S[i] - 0.5) / (S[i] - S[i + 1]) * (x[i + 1] - x[i])
        else:
            tr = np.nan
        out.append(dict(zip(("model", "order", "site", "condition"), key), transition=tr,
                        S_early=float(np.mean(S[x <= 0.4])), S_final=float(S[-1])))
    return out


def main():
    n_boot = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    PO.mkdir(parents=True, exist_ok=True)
    jobs = [(m["key"], *r) for m in CONTRACT["models"] for r in RUNS]
    with ProcessPoolExecutor(len(jobs), mp_context=multiprocessing.get_context("spawn")) as ex:
        results = list(ex.map(run, *zip(*jobs), [n_boot] * len(jobs)))
    rows = [r for res in results for r in res[0]]
    write_csv(PO / "geometry_layers.csv", rows)
    write_csv(PO / "behaviour.csv", [r for res in results for r in res[1]])
    write_csv(PO / "transition.csv", transitions(rows))


if __name__ == "__main__":
    main()
