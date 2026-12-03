#!/usr/bin/env python3
"""Analysis steps between and after the localise_swaps.py stages (v2; criteria of
configs/finetuning/distractor_load_v1_head_localisation.json, pairs p000 <-> d1_p025, middle-third window).

  blocks        after Stage A: gap shares for every run, block ranking, the 3 blocks to screen  -> blocks.json
  freeze        after Stage B: head ranking, best row set, best block                           -> selection.json
  confirm-data  after freeze: confirmation ids minus rasters shared with the main data          -> confirm_data.json
  confirm       after Stage C (both seeds): criteria C1-C3 per model and seed                   -> criteria.json

gap share = (S_beh(swapped) - S_beh(recipient)) / (S_beh(donor) - S_beh(recipient)) on d1, 95% CIs from 1,000 paired
image bootstraps; relative share = gap share / gap share of the full middle-window swap (same model, direction, draw).

blocks / freeze / confirm-data are per model and append-only (--models, default all): a model's entry is written once
and never changed, so a model can go on to its next stage without waiting for the others. Each model's entry depends on
that model's own Stage A/B results only. Stage C checks the hash of the model's own frozen entry (entry_sha256).

Usage: python scripts/distractor_load_v2/analyze_head_localisation.py {blocks,freeze,confirm-data,confirm} [--models ...]
"""
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from genloss.distractor_load_v2 import ANALYSIS, CONFIRM_DATA, CONTRACT, MODELS, RESULTS, ROOT, SEEDS, model_spec, thirds, write_csv  # noqa: E402
from genloss.geometry import ratio  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from localise_swaps import confirm_ids  # noqa: E402

OUT = ANALYSIS / "head_localisation"
CONTRACT_V2 = ROOT / "configs/finetuning/distractor_load_v2.json"
DIRECTIONS = {"remove": ("p000", "d1_p025"), "install": ("d1_p025", "p000")}
N_BOOT = 1000
COLOURS = ("red", "blue", "black")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def entry_sha256(obj):
    """Hash of one model's frozen entry (canonical JSON), checked by localise_swaps.py Stage C."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def load_json(path):
    return json.loads(path.read_text()) if path.is_file() else None


def merge_csv(path, new_rows, models):
    """Keep other models' rows, replace these models' rows."""
    old = [r for r in csv.DictReader(open(path))] if path.is_file() else []
    write_csv(path, [r for r in old if r["model"] not in models] + new_rows)


def s_beh_batch(pred, t, k, colour, idx):
    out = np.empty(len(idx))
    for b, ii in enumerate(idx):
        p, tt, kk, cc = pred[ii], t[ii], k[ii], colour[ii]
        ok = ~np.isnan(p)
        p, tt, kk, cc = p[ok], tt[ok], kk[ok], cc[ok]
        d = np.stack([cc == c for c in COLOURS], 1).astype(float)
        beta = np.linalg.lstsq(d, np.c_[p, tt, kk], rcond=None)[0]
        r = np.c_[p, tt, kk] - d @ beta
        out[b] = ratio(r[:, 0], r[:, 1:])[0]
    return out


def load_stage(model_tag, name):
    runs = {}
    for r in csv.DictReader(open(RESULTS / model_tag / "head_localisation" / f"{name}_predictions.csv")):
        runs.setdefault((r["run"], r["direction"], r["domain"]), []).append(r)
    return runs


def arrays(rows):
    f = lambda v: np.nan if v in ("", "nan", "None") else float(v)  # noqa: E731
    return (np.array([f(r["predicted"]) for r in rows]), np.array([float(r["target_count"]) for r in rows]),
            np.array([float(r["distractor_count"]) for r in rows]), np.array([r["target_color"] for r in rows]))


def summarise(model_key, name):
    runs = load_stage(model_spec(model_key)["model_tag"], name)
    base = {c: arrays(runs[("baseline", c, "d1")]) for c in ("p000", "d1_p025")}
    ids = [r["id"] for r in runs[("baseline", "p000", "d1")]]
    for key, rows in runs.items():
        if key[2] == "d1" and [r["id"] for r in rows] != ids:
            raise RuntimeError(f"{key}: image order differs from the baseline")
    _, t, k, colour = base["p000"]
    n = len(t)
    full = np.vstack([np.arange(n)[None], np.random.default_rng(1729).integers(0, n, (N_BOOT, n))])
    s_base = {c: s_beh_batch(base[c][0], t, k, colour, full) for c in base}
    clean = {c: np.mean(arrays(runs[("baseline", c, "d0")])[0] == arrays(runs[("baseline", c, "d0")])[1])
             for c in base if ("baseline", c, "d0") in runs}
    shares = {}
    for (rn, direction, domain) in runs:
        if rn == "baseline" or domain != "d1":
            continue
        rec, don = DIRECTIONS[direction]
        s = s_beh_batch(arrays(runs[(rn, direction, "d1")])[0], t, k, colour, full)
        shares[(rn, direction)] = (s, (s - s_base[rec]) / (s_base[don] - s_base[rec]))
    out = []
    for (rn, direction), (s, g) in shares.items():
        rec, don = DIRECTIONS[direction]
        row = dict(model=model_key, stage=name, run=rn, direction=direction, S_beh=s[0], S_recipient=s_base[rec][0],
                   S_donor=s_base[don][0], gap_share=g[0], gap_lo=np.percentile(g[1:], 2.5), gap_hi=np.percentile(g[1:], 97.5))
        if ("window", direction) in shares:
            rel = g / shares[("window", direction)][1]
            row.update(rel_share=rel[0], rel_lo=np.percentile(rel[1:], 2.5), rel_hi=np.percentile(rel[1:], 97.5))
        if (rn, direction, "d0") in runs:
            p, tt, _, _ = arrays(runs[(rn, direction, "d0")])
            row.update(clean_acc=np.mean(p == tt), d_clean_pp=100 * (np.mean(p == tt) - clean[rec]))
            row["clean_flag"] = abs(row["d_clean_pp"]) > 10
        out.append(row)
    return out


def mean_over_directions(rows, field):
    acc = {}
    for r in rows:
        acc.setdefault(r["run"], []).append(r[field])
    return {k: float(np.mean(v)) for k, v in acc.items() if len(v) == 2}


def cmd_blocks(models):
    OUT.mkdir(parents=True, exist_ok=True)
    rec = load_json(OUT / "blocks.json") or dict(selected_blocks={}, stage_A={}, created_utc={})
    if clash := [m for m in models if m in rec["selected_blocks"]]:
        raise SystemExit(f"blocks already selected (frozen) for {clash}")
    rows, sel, labels = [], rec["selected_blocks"], rec["stage_A"]
    for key in models:
        r = summarise(key, "stageA")
        rows += r
        m = mean_over_directions(r, "rel_share")
        window = [b + 1 for b in thirds(model_spec(key)["n_layers"])["middle"]]
        blocks = sorted(window, key=lambda b: (-m[f"block_{b}"], b))
        sel[key] = blocks[:3]
        top2 = m[f"block_{blocks[0]}"] + m[f"block_{blocks[1]}"]
        labels[key] = dict(window=window, block_ranking=blocks, top2_summed_mean_rel_share=top2,
                           label="concentrated" if top2 >= 0.5 else "distributed",
                           rows_mean_rel_share={x: m[f"rows_{x}"] for x in ("image", "text", "final")})
        rec["created_utc"][key] = datetime.now(timezone.utc).isoformat()
    merge_csv(OUT / "stageA_summary.csv", rows, models)
    rec["contract_sha256"] = sha256(CONTRACT_V2)
    (OUT / "blocks.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({m: sel[m] for m in models}), json.dumps({m: labels[m] for m in models}, indent=1))


def cmd_freeze(models):
    sel = load_json(OUT / "selection.json") or dict(models={}, entry_sha256={}, frozen_utc={})
    if clash := [m for m in models if m in sel["models"]]:
        raise SystemExit(f"selection already frozen for {clash}")
    blocks = json.loads((OUT / "blocks.json").read_text())
    stage_a = {(r["model"], r["run"], r["direction"]): r for r in csv.DictReader(open(OUT / "stageA_summary.csv"))}
    rows, out = [], sel["models"]
    for key in models:
        r = summarise(key, "stageB")
        rows += r
        g = mean_over_directions(r, "gap_share")
        heads = sorted(((int(n.split("_")[1]), int(n.split("_")[2])) for n in g), key=lambda bh: (-g[f"head_{bh[0]}_{bh[1]}"], bh))
        window = [b + 1 for b in thirds(model_spec(key)["n_layers"])["middle"]]
        a = {n: np.mean([float(stage_a[(key, n, d)]["rel_share"]) for d in DIRECTIONS]) for n in
             [f"rows_{x}" for x in ("image", "text", "final")] + [f"block_{b}" for b in window]}
        best_rows = max(("image", "text", "final"), key=lambda x: a[f"rows_{x}"])
        best_block = max(window, key=lambda b: (a[f"block_{b}"], -b))
        out[key] = dict(selected_blocks=blocks["selected_blocks"][key], head_ranking=[list(h) for h in heads],
                        head_mean_gap_share=[g[f"head_{b}_{h}"] for b, h in heads], best_rows=best_rows, best_block=best_block,
                        blocks_entry_sha256=entry_sha256(blocks["selected_blocks"][key]))
        sel["entry_sha256"][key] = entry_sha256(out[key])
        sel["frozen_utc"][key] = datetime.now(timezone.utc).isoformat()
    merge_csv(OUT / "stageB_summary.csv", rows, models)
    sel["contract_sha256"] = sha256(CONTRACT_V2)
    (OUT / "selection.json").write_text(json.dumps(sel, indent=1))
    print("frozen", {m: sel["entry_sha256"][m] for m in models})


def cmd_confirm_data(models):
    sel = load_json(OUT / "selection.json")
    if not sel or (missing := [m for m in models if m not in sel["models"]]):
        raise SystemExit(f"freeze the selection first ({models if not sel else missing})")
    old = load_json(OUT / "confirm_data.json")
    if old and (clash := [m for m in models if m in old["selection_sha256"]]):
        raise SystemExit(f"confirm_data.json already released for {clash}")
    ids, dropped = confirm_ids()
    rec = dict(root=str(CONFIRM_DATA.relative_to(ROOT)), n=({d: len(v) for d, v in ids.items()}),
               dropped=dropped, n_dropped={d: len(v) for d, v in dropped.items()},
               note="the confirmation images were generated with the main data on 2026-12-01 and are read by no script "
                    "other than this one and localise_swaps.py Stage C",
               selection_sha256=dict(old["selection_sha256"] if old else {}),
               created_utc=dict(old["created_utc"] if old else {}))
    if old and (old["n"] != rec["n"] or old["dropped"] != rec["dropped"]):
        raise SystemExit("confirmation ids differ from the ones already released")
    for m in models:  # the entry hash of the frozen selection, recomputed from the file
        rec["selection_sha256"][m] = entry_sha256(sel["models"][m])
        rec["created_utc"][m] = datetime.now(timezone.utc).isoformat()
    (OUT / "confirm_data.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if k != "dropped"}, indent=1))


def cmd_confirm(models):
    rows, crit = [], {}
    for key in MODELS:
        for seed in SEEDS:
            name = f"stageC_seed{seed}"
            path = RESULTS / model_spec(key)["model_tag"] / "head_localisation" / f"{name}_predictions.csv"
            if not path.exists():
                continue
            r = summarise(key, name)
            rows += r
            by = {(x["run"], x["direction"]): x for x in r}
            c = {"C1_window_replicates": {d: dict(gap_share=by[("window", d)]["gap_share"], lo=by[("window", d)]["gap_lo"],
                                                  hi=by[("window", d)]["gap_hi"]) for d in DIRECTIONS}}
            c["C1_pass"] = all(v["gap_share"] >= 0.5 and v["lo"] > 0 for v in c["C1_window_replicates"].values())
            for kk in (8, 16):
                c[f"C2_top{kk}"] = {d: dict(rel_share=by[(f"top{kk}", d)]["rel_share"], lo=by[(f"top{kk}", d)]["rel_lo"],
                                            hi=by[(f"top{kk}", d)]["rel_hi"],
                                            random_max=max(by[(f"rand{kk}_d{i}", d)]["rel_share"] for i in range(5)),
                                            random_mean=float(np.mean([by[(f"rand{kk}_d{i}", d)]["rel_share"] for i in range(5)])))
                                    for d in DIRECTIONS}
                c[f"C2_top{kk}_pass"] = all(v["rel_share"] >= 0.5 and v["rel_share"] > v["random_max"] for v in c[f"C2_top{kk}"].values())
            c["C2_outcome"] = ("sparse: top-8 heads" if c["C2_top8_pass"] else "top-16 heads" if c["C2_top16_pass"]
                               else "distributed across heads")
            c["C3_minus_top8"] = {d: dict(rel_share=by[("minus_top8", d)]["rel_share"], lo=by[("minus_top8", d)]["rel_lo"],
                                          hi=by[("minus_top8", d)]["rel_hi"]) for d in DIRECTIONS}
            c["C3_pass"] = all(v["rel_share"] <= 0.5 for v in c["C3_minus_top8"].values())
            c["clean_flags"] = [f"{x['run']}/{x['direction']}" for x in r if x.get("clean_flag")]
            crit[f"{key}_seed{seed}"] = c
    write_csv(OUT / "stageC_summary.csv", rows)
    (OUT / "criteria.json").write_text(json.dumps(dict(criteria=crit, contract_sha256=sha256(CONTRACT_V2),
                                                       selection_entry_sha256=json.loads((OUT / "selection.json").read_text())["entry_sha256"]),
                                                  indent=1, default=float))
    print(json.dumps(crit, indent=1, default=float))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("blocks", "freeze", "confirm-data", "confirm"))
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    a = ap.parse_args()
    {"blocks": cmd_blocks, "freeze": cmd_freeze, "confirm-data": cmd_confirm_data, "confirm": cmd_confirm}[a.cmd](a.models)
