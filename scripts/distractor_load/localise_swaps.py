#!/usr/bin/env python3
"""Head- and row-level attention-pattern swaps inside the middle window (contract:
configs/finetuning/distractor_load_v1_head_localisation.json).

Stages (run in order; analyze_head_localisation.py sits between them):
  A  exploration set (original 500 Load + 500 Clean test images): full middle window (reproducibility check), query
     rows restricted to image / text / prompt-final positions, and each single block 10..18.
  B  exploration set, Load only: every query head of the 3 blocks chosen by `analyze_head_localisation.py blocks`,
     swapped alone.
  C  fresh confirmation images (data/distractor_load_v1_confirm): the frozen selection from
     `analyze_head_localisation.py freeze` (top-K heads, random-K controls, window minus top-K, best rows, best block).
Both directions every time: remove = p000 <- p025, install = p025 <- p000. Per-image answers are saved for every run;
an interrupted stage resumes from them.

Usage: python scripts/distractor_load/localise_swaps.py --model qwen2b --stage A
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
from genloss.distractor_load import ANALYSIS, CONTRACT, ROOT, RESULTS, adapter_path, model_spec, write_csv  # noqa: E402
from genloss.finetuning import load_counting_examples, split_examples  # noqa: E402
from genloss.lora import LoRAConfig, inject_lora, load_lora_state_dict  # noqa: E402
from genloss.mechanism import AttentionSwap, predict, prefill, query_rows  # noqa: E402
from genloss.models import language_model_root, load_model_and_processor, model_device  # noqa: E402
from genloss.splits import load_split_file  # noqa: E402

CONFIG = ROOT / "configs/finetuning/distractor_load_v1_head_localisation.json"
WINDOW = list(range(9, 18))  # 0-based blocks 9..17 = blocks 10..18
N_HEADS = 16
DIRECTIONS = {"remove": ("p000", "p025"), "install": ("p025", "p000")}  # recipient, donor
CONFIRM_ROOT = ROOT / "data/distractor_load_v1_confirm"
CONFIRM_SPLIT = ROOT / "data/splits/distractor_load_v1_confirm_seed7331.json"
OUT = ANALYSIS / "head_localisation"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(name, layers, heads=None, rows=None):
    """layers: 0-based blocks; heads: {0-based block: [heads]} (absent blocks swap all heads); rows: None/image/text/final."""
    return dict(name=name, layers=list(layers), heads=heads, rows=rows)


def stage_runs(stage, model_key):
    if stage == "A":
        return ([run("window", WINDOW)] + [run(f"rows_{r}", WINDOW, rows=r) for r in ("image", "text", "final")]
                + [run(f"block_{b + 1}", [b]) for b in WINDOW])
    if stage == "B":
        blocks = json.loads((OUT / "blocks.json").read_text())["selected_blocks"][model_key]  # 1-based
        return [run(f"head_{b}_{h}", [b - 1], heads={b - 1: [h]}) for b in blocks for h in range(N_HEADS)]
    sel = json.loads((OUT / "selection.json").read_text())["models"][model_key]
    ranked = [tuple(x) for x in sel["head_ranking"]]  # (1-based block, head), best first
    blocks = sel["selected_blocks"]

    def as_heads(pairs):
        d = {}
        for b, h in pairs:
            d.setdefault(b - 1, []).append(h)
        return d

    runs = [run("window", WINDOW), run(f"rows_{sel['best_rows']}", WINDOW, rows=sel["best_rows"]),
            run(f"block_{sel['best_block']}", [sel["best_block"] - 1])]
    for k in (1, 4, 8, 16):
        top = ranked[:k]
        runs.append(run(f"top{k}", sorted({b - 1 for b, _ in top}), heads=as_heads(top)))
    pool = [(b, h) for b in blocks for h in range(N_HEADS)]
    rng = np.random.default_rng(7331)
    for k in (8, 16):
        for d in range(5):
            pick = [pool[i] for i in sorted(rng.choice(len(pool), k, replace=False))]
            runs.append(run(f"rand{k}_d{d}", sorted({b - 1 for b, _ in pick}), heads=as_heads(pick)))
    for k in (8, 16):
        drop = set(ranked[:k])
        keep = {b: [h for h in range(N_HEADS) if (b + 1, h) not in drop] for b in WINDOW}
        runs.append(run(f"minus_top{k}", WINDOW, heads=keep))
    return runs


def stage_data(stage):
    """{domain: (examples, root)} for the stage."""
    if stage in ("A", "B"):
        split = load_split_file(ROOT / CONTRACT["split"]["path"])
        root = ROOT / CONTRACT["data_root"]
        domains = ("load", "clean") if stage == "A" else ("load",)
        return {d: (split_examples(load_counting_examples(root / d), split["test"]), root) for d in domains}
    if not (OUT / "selection.json").is_file():
        raise SystemExit("Stage C needs analysis/head_localisation/selection.json (run analyze_head_localisation.py freeze)")
    excl = json.loads((OUT / "confirm_data.json").read_text())
    if excl["selection_sha256"] != sha256(OUT / "selection.json"):
        raise SystemExit("selection.json changed after the confirmation images were generated")
    split = load_split_file(CONFIRM_SPLIT)
    ids = {"load": [i for i in split["val"] + split["test"] if i not in set(excl["dropped"]["load"])],
           "clean": [i for i in split["test"] if i not in set(excl["dropped"]["clean"])]}
    return {d: (split_examples(load_counting_examples(CONFIRM_ROOT / d), ids[d]), CONFIRM_ROOT) for d in ids}


def labels(examples, root, domain):
    meta = {json.loads(line)["id"]: json.loads(line) for line in open(root / domain / "metadata.jsonl")}
    return {e.sample_id: (meta[e.sample_id]["target_count"], meta[e.sample_id]["distractor_count"],
                          meta[e.sample_id]["target_color"]) for e in examples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--stage", required=True, choices=("A", "B", "C"))
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--limit", type=int, help="smoke test: first n images, output under <out>/smoke")
    args = parser.parse_args()
    m = model_spec(args.model)
    out = RESULTS / m["model_tag"] / "head_localisation"
    out = out / "smoke" if args.limit else out
    out.mkdir(parents=True, exist_ok=True)
    data = {d: (ex[: args.limit], root) for d, (ex, root) in stage_data(args.stage).items()}
    runs = stage_runs(args.stage, args.model)

    pred_path = out / f"stage{args.stage}_predictions.csv"
    done = {}
    if pred_path.is_file():
        for r in csv.DictReader(open(pred_path)):
            done.setdefault((r["run"], r["direction"], r["domain"]), []).append(r)
    rows = [r for v in done.values() if len(v) == len(data[v[0]["domain"]][0]) for r in v]
    done = {k: v for k, v in done.items() if len(v) == len(data[k[2]][0])}

    model, processor = load_model_and_processor(m["model_id"], m["revision"])
    model.eval()
    decoder = language_model_root(model)
    states = {c: torch.load(adapter_path(m["model_tag"], c), map_location="cpu") for c in ("p000", "p025")}
    cfg = states["p000"]["lora_config"]
    inject_lora(decoder, LoRAConfig(rank=cfg["rank"], alpha=cfg["alpha"], dropout=cfg["dropout"],
                                    target_modules=tuple(cfg["target_modules"])))
    model.to(model_device(model))
    model.eval()
    dev = model_device(model)
    adapters = {c: {k: v.to(dev) for k, v in s["state_dict"].items()} for c, s in states.items()}
    swap = AttentionSwap(decoder)
    image_token_id = processor.image_token_id

    def use(state):
        load_lora_state_dict(model, state)
        model.eval()

    def save(name, direction, domain, p):
        ex, root = data[domain]
        lab = labels(ex, root, domain)
        new = [dict(run=name, direction=direction, domain=domain, id=e.sample_id, predicted=v, target_count=lab[e.sample_id][0],
                    distractor_count=lab[e.sample_id][1], target_color=lab[e.sample_id][2]) for e, v in zip(ex, p)]
        rows.extend(new)
        done[(name, direction, domain)] = new
        write_csv(pred_path, rows)
        t = np.array([r["target_count"] for r in new], float)
        print(f"{name:14s} {direction:8s} {domain:6s} acc {np.mean(p == t):.3f}", flush=True)

    swap.set(None)
    for cond in ("p000", "p025"):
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

    manifest = dict(stage=args.stage, model=args.model, config_sha256=sha256(CONFIG), batch_size=args.batch_size,
                    limit=args.limit, runs=runs, n_images={d: len(v[0]) for d, v in data.items()})
    (out / f"stage{args.stage}_manifest.json").write_text(json.dumps(manifest, indent=1, default=str))


if __name__ == "__main__":
    main()
