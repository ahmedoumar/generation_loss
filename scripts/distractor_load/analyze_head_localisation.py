#!/usr/bin/env python3
"""Analysis steps between and after the localise_swaps.py stages (contract:
configs/finetuning/distractor_load_v1_head_localisation.json).

  blocks        after Stage A: gap shares for every run, block ranking, the 3 blocks to screen  -> blocks.json
  freeze        after Stage B: head ranking, best row set, best block                           -> selection.json
  confirm-data  after freeze: generate the fresh images (seed 7331), drop raster duplicates     -> confirm_data.json
  confirm       after Stage C: the pre-registered criteria C1-C3                                -> criteria.json

gap share = (S_beh(swapped) - S_beh(recipient)) / (S_beh(donor) - S_beh(recipient)) on Load, with 95% CIs from 1,000
paired image bootstraps that resample all three answer vectors together (one index matrix per model and stage).
relative share = gap share / gap share of the full middle-window swap, same model, direction and bootstrap draw.

Usage: python scripts/distractor_load/analyze_head_localisation.py {blocks,freeze,confirm-data,confirm}
"""
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from genloss.distractor_load import ANALYSIS, CONTRACT, ROOT, RESULTS, write_csv  # noqa: E402
from genloss.geometry import ratio  # noqa: E402

OUT = ANALYSIS / "head_localisation"
CONFIG = ROOT / "configs/finetuning/distractor_load_v1_head_localisation.json"
CONFIRM_ROOT = ROOT / "data/distractor_load_v1_confirm"
CONFIRM_SPLIT = ROOT / "data/splits/distractor_load_v1_confirm_seed7331.json"
DIRECTIONS = {"remove": ("p000", "p025"), "install": ("p025", "p000")}
N_BOOT = 1000
COLOURS = ("red", "blue", "black")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def s_beh_batch(pred, t, k, colour, idx):
    """S_beh for each bootstrap row of idx (answers ~ t + k with colour partialled, unparsed answers dropped)."""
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


def load_stage(model_tag, stage):
    path = RESULTS / model_tag / "head_localisation" / f"stage{stage}_predictions.csv"
    runs = {}
    for r in csv.DictReader(open(path)):
        runs.setdefault((r["run"], r["direction"], r["domain"]), []).append(r)
    return runs


def arrays(rows):
    f = lambda v: np.nan if v in ("", "nan", "None") else float(v)  # noqa: E731
    return (np.array([f(r["predicted"]) for r in rows]), np.array([float(r["target_count"]) for r in rows]),
            np.array([float(r["distractor_count"]) for r in rows]), np.array([r["target_color"] for r in rows]))


def summarise(model_key, model_tag, stage):
    """One row per (run, direction) with S_beh, gap share, relative share (when the window run exists) and Clean accuracy."""
    runs = load_stage(model_tag, stage)
    base = {c: arrays(runs[("baseline", c, "load")]) for c in ("p000", "p025")}
    ids = [r["id"] for r in runs[("baseline", "p000", "load")]]
    for key, rows in runs.items():
        if key[2] == "load" and [r["id"] for r in rows] != ids:
            raise RuntimeError(f"{key}: image order differs from the baseline")
    _, t, k, colour = base["p000"]
    n = len(t)
    full = np.vstack([np.arange(n)[None], np.random.default_rng(1729).integers(0, n, (N_BOOT, n))])  # row 0 = point estimate
    s_base = {c: s_beh_batch(base[c][0], t, k, colour, full) for c in base}
    clean = {c: np.mean(arrays(runs[("baseline", c, "clean")])[0] == arrays(runs[("baseline", c, "clean")])[1])
             for c in base if ("baseline", c, "clean") in runs}
    shares = {}
    for (name, direction, domain) in runs:
        if name == "baseline" or domain != "load":
            continue
        rec, don = DIRECTIONS[direction]
        s = s_beh_batch(arrays(runs[(name, direction, "load")])[0], t, k, colour, full)
        shares[(name, direction)] = (s, (s - s_base[rec]) / (s_base[don] - s_base[rec]))
    out = []
    for (name, direction), (s, g) in shares.items():
        rec, don = DIRECTIONS[direction]
        row = dict(model=model_key, stage=stage, run=name, direction=direction, S_beh=s[0], S_recipient=s_base[rec][0],
                   S_donor=s_base[don][0], gap_share=g[0], gap_lo=np.percentile(g[1:], 2.5), gap_hi=np.percentile(g[1:], 97.5))
        if ("window", direction) in shares:
            rel = g / shares[("window", direction)][1]
            row.update(rel_share=rel[0], rel_lo=np.percentile(rel[1:], 2.5), rel_hi=np.percentile(rel[1:], 97.5))
        if (name, direction, "clean") in runs:
            p, tt, _, _ = arrays(runs[(name, direction, "clean")])
            row.update(clean_acc=np.mean(p == tt), d_clean_pp=100 * (np.mean(p == tt) - clean[rec]))
            row["clean_flag"] = abs(row["d_clean_pp"]) > 10
        out.append(row)
    return out


def models():
    return [(m["key"], m["model_tag"]) for m in CONTRACT["models"]]


def mean_over_directions(rows, field):
    acc = {}
    for r in rows:
        acc.setdefault(r["run"], []).append(r[field])
    return {k: float(np.mean(v)) for k, v in acc.items() if len(v) == 2}


def cmd_blocks():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, sel, labels = [], {}, {}
    for key, tag in models():
        r = summarise(key, tag, "A")
        rows += r
        m = mean_over_directions(r, "rel_share")
        blocks = sorted((int(n.split("_")[1]) for n in m if n.startswith("block_")), key=lambda b: (-m[f"block_{b}"], b))
        sel[key] = blocks[:3]
        top2 = m[f"block_{blocks[0]}"] + m[f"block_{blocks[1]}"]
        labels[key] = dict(block_ranking=blocks, top2_summed_mean_rel_share=top2,
                           label="concentrated" if top2 >= 0.5 else "distributed",
                           rows_mean_rel_share={x: m[f"rows_{x}"] for x in ("image", "text", "final")})
    write_csv(OUT / "stageA_summary.csv", rows)
    (OUT / "blocks.json").write_text(json.dumps(dict(selected_blocks=sel, stage_A=labels, config_sha256=sha256(CONFIG),
                                                    created_utc=datetime.now(timezone.utc).isoformat()), indent=1))
    print(json.dumps(sel), json.dumps(labels, indent=1))


def cmd_freeze():
    if (OUT / "selection.json").exists():
        raise SystemExit("selection.json already exists; it is frozen")
    blocks = json.loads((OUT / "blocks.json").read_text())
    rows, out = [], {}
    stage_a = {(r["model"], r["run"], r["direction"]): r for r in csv.DictReader(open(OUT / "stageA_summary.csv"))}
    for key, tag in models():
        r = summarise(key, tag, "B")
        rows += r
        g = mean_over_directions(r, "gap_share")
        heads = sorted(((int(n.split("_")[1]), int(n.split("_")[2])) for n in g), key=lambda bh: (-g[f"head_{bh[0]}_{bh[1]}"], bh))
        a = {n: np.mean([float(stage_a[(key, n, d)]["rel_share"]) for d in DIRECTIONS]) for n in
             [f"rows_{x}" for x in ("image", "text", "final")] + [f"block_{b}" for b in range(10, 19)]}
        best_rows = max(("image", "text", "final"), key=lambda x: a[f"rows_{x}"])
        best_block = max(range(10, 19), key=lambda b: (a[f"block_{b}"], -b))
        out[key] = dict(selected_blocks=blocks["selected_blocks"][key], head_ranking=[list(h) for h in heads],
                        head_mean_gap_share=[g[f"head_{b}_{h}"] for b, h in heads], best_rows=best_rows, best_block=best_block)
    write_csv(OUT / "stageB_summary.csv", rows)
    sel = dict(models=out, config_sha256=sha256(CONFIG), blocks_sha256=sha256(OUT / "blocks.json"),
               frozen_utc=datetime.now(timezone.utc).isoformat())
    (OUT / "selection.json").write_text(json.dumps(sel, indent=1))
    print(json.dumps({k: dict(v, head_ranking=v["head_ranking"][:16], head_mean_gap_share=[round(x, 3) for x in v["head_mean_gap_share"][:16]])
                      for k, v in out.items()}, indent=1))
    print("selection.json sha256", sha256(OUT / "selection.json"))


def raster(path):
    return hashlib.sha256(Image.open(path).convert("RGB").tobytes()).hexdigest()


def cmd_confirm_data():
    if not (OUT / "selection.json").is_file():
        raise SystemExit("freeze the selection first")
    if CONFIRM_ROOT.exists():
        raise SystemExit(f"{CONFIRM_ROOT} exists; the confirmation images are generated once")
    subprocess.run([sys.executable, str(ROOT / "scripts/generate_distractor_load_data.py"), "--output_root", str(CONFIRM_ROOT),
                    "--split_file", str(CONFIRM_SPLIT), "--seed", "7331"], check=True, cwd=ROOT)
    old = {raster(p) for v in ("clean", "load", "fixed_total") for p in (ROOT / CONTRACT["data_root"] / v / "images").glob("*.png")}
    split = json.loads(CONFIRM_SPLIT.read_text())
    split = split.get("splits", split)
    use = {"load": split["val"] + split["test"], "clean": split["test"]}
    dropped, audit = {}, {}
    for domain, ids in use.items():
        dropped[domain] = [i for i in ids if raster(CONFIRM_ROOT / domain / "images" / i) in old]
        meta = {json.loads(line)["id"]: json.loads(line) for line in open(CONFIRM_ROOT / domain / "metadata.jsonl")}
        kept = [meta[i] for i in ids if i not in set(dropped[domain])]
        t = np.array([m["target_count"] for m in kept], float)
        kk = np.array([m["distractor_count"] for m in kept], float)
        audit[domain] = dict(n=len(kept), n_dropped=len(dropped[domain]), t_mean=t.mean(), k_mean=kk.mean(),
                             k_range=[kk.min(), kk.max()], r_t_k=float(np.corrcoef(t, kk)[0, 1]) if kk.std() else None)
    rec = dict(seed=7331, root=str(CONFIRM_ROOT.relative_to(ROOT)), dropped=dropped, audit=audit,
               selection_sha256=sha256(OUT / "selection.json"), created_utc=datetime.now(timezone.utc).isoformat())
    (OUT / "confirm_data.json").write_text(json.dumps(rec, indent=1, default=float))
    print(json.dumps(audit, indent=1, default=float))


def cmd_confirm():
    rows, crit = [], {}
    for key, tag in models():
        r = summarise(key, tag, "C")
        rows += r
        by = {(x["run"], x["direction"]): x for x in r}
        c = {}
        c["C1_window_replicates"] = {d: dict(gap_share=by[("window", d)]["gap_share"], lo=by[("window", d)]["gap_lo"],
                                             hi=by[("window", d)]["gap_hi"]) for d in DIRECTIONS}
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
        crit[key] = c
    write_csv(OUT / "stageC_summary.csv", rows)
    (OUT / "criteria.json").write_text(json.dumps(dict(criteria=crit, config_sha256=sha256(CONFIG),
                                                       selection_sha256=sha256(OUT / "selection.json")), indent=1, default=float))
    print(json.dumps(crit, indent=1, default=float))


if __name__ == "__main__":
    {"blocks": cmd_blocks, "freeze": cmd_freeze, "confirm-data": cmd_confirm_data, "confirm": cmd_confirm}[sys.argv[1]]()
