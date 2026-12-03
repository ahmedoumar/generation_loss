#!/usr/bin/env python3
"""Score the pre-registered predictions (contract: predictions_before_training) and write the summary tables.

Operational rules (fixed here before any adapter result was read; one verdict per model x seed, and a prediction
holds only if it holds in every listed model x seed):
  P1 shortcut       S_beh_lo(p000, d1) > S_beh(raw, d1).
  P2 dose           S_beh(c, d1) < S_beh(p000, d1) for every distractor-trained c, and S_beh_lo(c, d1) <= S_beh(raw, d1)
                    for c in {d1_p025, d2_p025}.
  P3 raw transition (raw model, no seed) max S over blocks with relative depth < .4 exceeds .5, and the first block whose S
                    falls below .2 lies at relative depth .4-.65.
  P4 edit           remove in p000 at depth .75: dS_beh_hi < 0 and dS_beh < dS_beh of the random control at that layer.
  P5 zero target    p_pos_t0(p000, d1) > p_pos_t0(p000, d0) and > p_pos_t0(raw, d1).
  P6 swaps          (qwen2b, internvl1b) middle-window attention swap, p000 <-> d1_p025: gap share >= .5 in both
                    directions (gap = recipient-to-donor S_beh difference on d1).
Writes analysis/predictions.json and analysis/tables.md.
Usage: python scripts/distractor_load_v2/summarize_results.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from genloss.distractor_load_v2 import ANALYSIS, DOSES, MODELS, RESULTS, SEEDS, edit_layers, model_spec  # noqa: E402


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def rows(path):
    return list(csv.DictReader(open(path))) if Path(path).exists() else []


def get(R, **kw):
    out = [r for r in R if all(str(r.get(k)) == str(v) for k, v in kw.items())]
    return out[0] if out else None


def seed_of(cond, seed):
    return "raw" if cond == "raw" else seed


def main():
    B = rows(ANALYSIS / "behaviour.csv")
    G = rows(ANALYSIS / "geometry_layers.csv")
    verdicts = {}

    def beh(m, c, s, d, f):
        r = get(B, model=m, condition=c, seed=seed_of(c, s), domain=d)
        return num(r[f]) if r else np.nan

    for m in MODELS:
        for s in SEEDS:
            key = f"{m}_seed{s}"
            raw, p0, p0_lo = beh(m, "raw", s, "d1", "S_beh"), beh(m, "p000", s, "d1", "S_beh"), beh(m, "p000", s, "d1", "S_beh_lo")
            if np.isnan(p0):
                continue
            v = verdicts.setdefault(key, {})
            v["P1"] = dict(pass_=bool(p0_lo > raw), S_beh_p000=p0, S_beh_p000_lo=p0_lo, S_beh_raw=raw)
            trained = [c for c in DOSES if c != "p000" and not np.isnan(beh(m, c, s, "d1", "S_beh"))]
            below = {c: beh(m, c, s, "d1", "S_beh") < p0 for c in trained}
            at25 = {c: beh(m, c, s, "d1", "S_beh_lo") <= raw for c in ("d1_p025", "d2_p025") if c in trained}
            v["P2"] = dict(pass_=bool(all(below.values()) and all(at25.values()) and len(trained) == 10),
                           n_trained=len(trained), all_below_p000=all(below.values()), at_or_below_raw_at_25=at25)
            ft = lambda c, d: beh(m, c, s, d, "p_pos_t0")  # noqa: E731
            v["P5"] = dict(pass_=bool(ft("p000", "d1") > ft("p000", "d0") and ft("p000", "d1") > ft("raw", "d1")),
                           p000_d1=ft("p000", "d1"), p000_d0=ft("p000", "d0"), raw_d1=ft("raw", "d1"))
            # P4
            path = RESULTS / model_spec(m)["model_tag"] / f"interventions/seed_{s}/d1.csv"
            E = rows(path)
            if E:
                layer = edit_layers(model_spec(m)["n_layers"], [0.75])[0]
                e = get(E, condition="p000", mode="remove", layer=layer)
                rnd = get(E, condition="p000", mode="random", layer=layer)
                v["P4"] = dict(pass_=bool(num(e["dS_beh_hi"]) < 0 and num(e["dS_beh"]) < num(rnd["dS_beh"])),
                               dS_beh=num(e["dS_beh"]), dS_beh_hi=num(e["dS_beh_hi"]), random_dS_beh=num(rnd["dS_beh"]))
            # P6
            if m in ("qwen2b", "internvl1b"):
                Sw = rows(RESULTS / model_spec(m)["model_tag"] / f"swaps/seed_{s}/swaps.csv")
                if Sw:
                    shares = {}
                    for rec, don, name in (("p000", "d1_p025", "remove"), ("d1_p025", "p000", "install")):
                        b_r = num(get(Sw, kind="baseline", recipient=rec, domain="d1")["S_beh"])
                        b_d = num(get(Sw, kind="baseline", recipient=don, domain="d1")["S_beh"])
                        r = get(Sw, kind="attention", recipient=rec, donor=don, window="middle", domain="d1")
                        shares[name] = num(r["dS_beh"]) / (b_d - b_r)
                    v["P6"] = dict(pass_=bool(all(x >= 0.5 for x in shares.values())), gap_share=shares)
    for m in MODELS:  # P3 is a raw-model property (seed-independent)
        sub = [r for r in G if r["model"] == m and r["condition"] == "raw" and r["layer"].startswith("block")]
        if not sub:
            continue
        n = max(int(r["layer"].split("_")[1]) for r in sub)
        prof = sorted(((int(r["layer"].split("_")[1]) / (n + 1), num(r["S"])) for r in sub))
        early = max(S for d, S in prof if d < 0.4)
        first = next((d for d, S in prof if S < 0.2), np.nan)
        verdicts.setdefault(f"{m}_raw", {})["P3"] = dict(pass_=bool(early > 0.5 and 0.4 <= first <= 0.65),
                                                          max_S_early=early, first_depth_below_02=first)
    summary = {}
    for p in ("P1", "P2", "P3", "P4", "P5", "P6"):
        got = {k: v[p]["pass_"] for k, v in verdicts.items() if p in v}
        summary[p] = dict(holds_everywhere=bool(got) and all(got.values()), per_cell=got)
    (ANALYSIS / "predictions.json").write_text(json.dumps(dict(summary=summary, detail=verdicts), indent=1, default=float))

    # tables.md: behaviour per model x condition (seed mean, and per seed for S_beh) -----------------------------
    lines = ["# v2 summary tables (generated by summarize_results.py)", ""]
    for m in MODELS:
        if not get(B, model=m):
            continue
        lines += [f"## {m}", "", "| condition | seed | acc d0 | acc d1 | acc d2 | acc fixed | S_beh d1 [95% CI] | S_beh d2 | "
                  "d2 − d1 [95% CI] | P(ans>0 | t=0) d0 / d1 / d2 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for c in ["raw", *DOSES]:
            for s in (["raw"] if c == "raw" else SEEDS):
                rr = {d: get(B, model=m, condition=c, seed=s, domain=d) for d in ("d0", "d1", "d2", "fixed_total")}
                if not rr["d1"]:
                    continue
                f = lambda d, k, fmt=".3f": format(num(rr[d][k]), fmt) if rr[d] and rr[d].get(k) not in ("", None) else "–"  # noqa: E731
                lines.append(f"| {c} | {s} | {f('d0', 'accuracy')} | {f('d1', 'accuracy')} | {f('d2', 'accuracy')} | "
                             f"{f('fixed_total', 'accuracy')} | {f('d1', 'S_beh', '.2f')} [{f('d1', 'S_beh_lo', '.2f')}, "
                             f"{f('d1', 'S_beh_hi', '.2f')}] | {f('d2', 'S_beh', '.2f')} | {f('d2', 'dS_beh_d2_d1', '+.2f')} "
                             f"[{f('d2', 'dS_beh_d2_d1_lo', '+.2f')}, {f('d2', 'dS_beh_d2_d1_hi', '+.2f')}] | "
                             f"{f('d0', 'p_pos_t0', '.2f')} / {f('d1', 'p_pos_t0', '.2f')} / {f('d2', 'p_pos_t0', '.2f')} |")
        lines.append("")
    lines += ["## Pre-registered predictions", "", "| prediction | holds in every cell | cells |", "|---|---|---|"]
    for p, v in summary.items():
        lines.append(f"| {p} | {v['holds_everywhere']} | " + ", ".join(f"{k}: {'pass' if ok else 'FAIL'}" for k, ok in v["per_cell"].items()) + " |")
    (ANALYSIS / "tables.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
