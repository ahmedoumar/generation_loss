#!/usr/bin/env python3
"""Head- and row-level attention-pattern swaps inside each model's middle-third window (v2; design of
configs/finetuning/distractor_load_v1_head_localisation.json, pairs p000 <-> d1_p025).

Stages (run in order; analyze_head_localisation.py sits between them):
  A  exploration (seed 42 adapters, main d1 + d0 test images): full middle window, query rows restricted to image /
     text / prompt-final positions, and each single block of the window.
  B  exploration (seed 42, d1 only): every query head of the 3 blocks chosen by `analyze_head_localisation.py blocks`.
  C  confirmation (data/distractor_load_v2_confirm; d1 val+test ids, d0 test ids, minus any raster that occurs in the
     main data): the frozen selection, for the seed 42 adapters and for the seed 43 adapters (--seed).
Both directions every time: remove = p000 <- d1_p025, install = d1_p025 <- p000. Per-image answers are saved and an
interrupted stage resumes from them.

Usage: python scripts/distractor_load_v2/localise_swaps.py --model qwen2b --stage A
       python scripts/distractor_load_v2/localise_swaps.py --model qwen2b --stage C --seed 43
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from genloss.distractor_load_v2 import ANALYSIS, CONFIRM_DATA, CONFIRM_SPLIT, DATA, RESULTS, ROOT, SPLIT_PATH, adapter_path, load_meta, model_spec, thirds, write_csv  # noqa: E402
from genloss.finetuning import load_counting_examples, split_examples  # noqa: E402
from genloss.lora import LoRAConfig, inject_lora, load_lora_state_dict  # noqa: E402
from genloss.mechanism import AttentionSwap, predict, prefill, query_rows  # noqa: E402
from genloss.models import language_model_root, load_model_and_processor, model_device  # noqa: E402
from genloss.splits import load_split_file  # noqa: E402

CONTRACT_V2 = ROOT / "configs/finetuning/distractor_load_v2.json"
DIRECTIONS = {"remove": ("p000", "d1_p025"), "install": ("d1_p025", "p000")}  # recipient, donor
OUT = ANALYSIS / "head_localisation"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(name, layers, heads=None, rows=None):
    return dict(name=name, layers=list(layers), heads=heads, rows=rows)


def stage_runs(stage, model_key):
    spec = model_spec(model_key)
    window, n_heads = thirds(spec["n_layers"])["middle"], spec["n_heads"]
    if stage == "A":
        return ([run("window", window)] + [run(f"rows_{r}", window, rows=r) for r in ("image", "text", "final")]
                + [run(f"block_{b + 1}", [b]) for b in window])
    if stage == "B":
        blocks = json.loads((OUT / "blocks.json").read_text())["selected_blocks"][model_key]  # 1-based
        return [run(f"head_{b}_{h}", [b - 1], heads={b - 1: [h]}) for b in blocks for h in range(n_heads)]
    sel = json.loads((OUT / "selection.json").read_text())["models"][model_key]
    ranked = [tuple(x) for x in sel["head_ranking"]]
    blocks = sel["selected_blocks"]

    def as_heads(pairs):
        d = {}
        for b, h in pairs:
            d.setdefault(b - 1, []).append(h)
        return d

    runs = [run("window", window), run(f"rows_{sel['best_rows']}", window, rows=sel["best_rows"]),
            run(f"block_{sel['best_block']}", [sel["best_block"] - 1])]
    for k in (1, 4, 8, 16):
        top = ranked[:k]
        runs.append(run(f"top{k}", sorted({b - 1 for b, _ in top}), heads=as_heads(top)))
    pool = [(b, h) for b in blocks for h in range(n_heads)]
    rng = np.random.default_rng(7331)
    for k in (8, 16):
        for d in range(5):
            pick = [pool[i] for i in sorted(rng.choice(len(pool), k, replace=False))]
            runs.append(run(f"rand{k}_d{d}", sorted({b - 1 for b, _ in pick}), heads=as_heads(pick)))
    for k in (8, 16):
        drop = set(ranked[:k])
        keep = {b: [h for h in range(n_heads) if (b + 1, h) not in drop] for b in window}
        runs.append(run(f"minus_top{k}", window, heads=keep))
    return runs


def confirm_ids():
    """Confirmation ids per domain, minus rasters that also occur in the main data (recorded in confirm_data.json)."""
    split = load_split_file(CONFIRM_SPLIT)
    use = {"d1": split["val"] + split["test"], "d0": split["test"]}
    out, dropped = {}, {}
    for d, ids in use.items():
        main = {r["raster_sha256"] for r in load_meta(d).values()}
        meta = load_meta(d, CONFIRM_DATA)
        dropped[d] = [i for i in ids if meta[i]["raster_sha256"] in main]
        out[d] = [i for i in ids if i not in set(dropped[d])]
    return out, dropped


def stage_data(stage, model_key):
    if stage in ("A", "B"):
        split = load_split_file(SPLIT_PATH)
        domains = ("d1", "d0") if stage == "A" else ("d1",)
        return {d: (split_examples(load_counting_examples(DATA / d), split["test"]), DATA) for d in domains}
    if not (OUT / "selection.json").is_file():
        raise SystemExit("Stage C needs analysis/head_localisation/selection.json (run analyze_head_localisation.py freeze)")
    rec = json.loads((OUT / "confirm_data.json").read_text())
    entry = json.loads((OUT / "selection.json").read_text())["models"][model_key]
    want = rec["selection_sha256"].get(model_key)
    if want is None:
        raise SystemExit(f"confirmation data not released for {model_key} (analyze_head_localisation.py confirm-data)")
    if want != hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest():
        raise SystemExit(f"{model_key}'s frozen selection changed after confirm_data.json was written")
    ids, _ = confirm_ids()
    return {d: (split_examples(load_counting_examples(CONFIRM_DATA / d), ids[d]), CONFIRM_DATA) for d in ids}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--stage", required=True, choices=("A", "B", "C"))
    parser.add_argument("--seed", type=int, default=42, help="adapter training seed (A/B: 42 only)")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--limit", type=int, help="smoke test: first n images, output under <out>/smoke")
    args = parser.parse_args()
    if args.stage in ("A", "B") and args.seed != 42 and not args.limit:
        raise SystemExit("Stages A and B are run on the seed 42 adapters only (contract)")
    m = model_spec(args.model)
    out = RESULTS / m["model_tag"] / "head_localisation"
    out = out / "smoke" if args.limit else out
    out.mkdir(parents=True, exist_ok=True)
    data = {d: (ex[: args.limit], root) for d, (ex, root) in stage_data(args.stage, args.model).items()}
    runs = stage_runs(args.stage, args.model)
    name = f"stage{args.stage}" + (f"_seed{args.seed}" if args.stage == "C" else "")

    pred_path = out / f"{name}_predictions.csv"
    done = {}
    if pred_path.is_file():
        for r in csv.DictReader(open(pred_path)):
            done.setdefault((r["run"], r["direction"], r["domain"]), []).append(r)
    done = {k: v for k, v in done.items() if len(v) == len(data[k[2]][0])}
    rows = [r for v in done.values() for r in v]

    model, processor = load_model_and_processor(m["model_id"], m["revision"])
    model.eval()
    decoder = language_model_root(model)
    states = {c: torch.load(adapter_path(m["model_tag"], c, args.seed), map_location="cpu") for c in ("p000", "d1_p025")}
    cfg = states["p000"]["lora_config"]
    inject_lora(decoder, LoRAConfig(rank=cfg["rank"], alpha=cfg["alpha"], dropout=cfg["dropout"],
                                    target_modules=tuple(cfg["target_modules"])))
    model.to(model_device(model))
    model.eval()
    dev = model_device(model)
    adapters = {c: {k: v.to(dev) for k, v in s["state_dict"].items()} for c, s in states.items()}
    swap = AttentionSwap(decoder)
    image_token_id = processor.image_token_id
    metas = {(root, d): load_meta(d, root) for d, (_, root) in data.items()}

    def use(state):
        load_lora_state_dict(model, state)
        model.eval()

    def save(run_name, direction, domain, p):
        ex, root = data[domain]
        meta = metas[(root, domain)]
        new = [dict(run=run_name, direction=direction, domain=domain, id=e.sample_id, predicted=v,
                    target_count=meta[e.sample_id]["target_count"], distractor_count=meta[e.sample_id]["distractor_count"],
                    target_color=meta[e.sample_id]["target_color"]) for e, v in zip(ex, p)]
        rows.extend(new)
        done[(run_name, direction, domain)] = new
        write_csv(pred_path, rows)
        t = np.array([r["target_count"] for r in new], float)
        print(f"{run_name:14s} {direction:8s} {domain:3s} acc {np.mean(p == t):.3f}", flush=True)

    swap.set(None)
    for cond in ("p000", "d1_p025"):
        for domain in data:
            if ("baseline", cond, domain) in done:
                continue
            use(adapters[cond])
            save("baseline", cond, domain, predict(model, processor, data[domain][0], args.batch_size))

    for spec in runs:
        for direction, (recipient, donor) in DIRECTIONS.items():
            for domain in data:
                if (spec["name"], direction, domain) in done:
                    continue

                def before(chunk, spec=spec, recipient=recipient, donor=donor):
                    use(adapters[donor])
                    swap.set("capture", spec["layers"])
                    ids = prefill(model, processor, chunk)
                    use(adapters[recipient])
                    swap.set("inject", spec["layers"], heads=spec["heads"])
                    swap.set_rows(None if spec["rows"] is None else query_rows(ids, image_token_id, spec["rows"]))

                p = predict(model, processor, data[domain][0], args.batch_size, before_batch=before)
                swap.set(None)
                save(spec["name"], direction, domain, p)

    manifest = dict(stage=args.stage, seed=args.seed, model=args.model, contract_sha256=sha256(CONTRACT_V2),
                    batch_size=args.batch_size, limit=args.limit, runs=runs, n_images={d: len(v[0]) for d, v in data.items()})
    (out / f"{name}_manifest.json").write_text(json.dumps(manifest, indent=1, default=str))


if __name__ == "__main__":
    main()
