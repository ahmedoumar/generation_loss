#!/usr/bin/env python3
"""SVD truncation of the LoRA update (v2; same method as scripts/distractor_load/truncate_lora.py).

Per adapted matrix, Delta W = (alpha / r) B A is replaced by its top-k singular directions (k = 1, 2, 4, 8) or, as a
control, by k randomly chosen ones (seeded per k); k = 16 is the full adapter and the raw model is k = 0.
Conditions p000, d1_p025, d2_p025, d1_p100, d2_p100; test sets d1 and d0; canonical SDPA attention. Reports accuracy,
signed error and S_beh (bootstrap 95% CI), plus the kept share of squared singular values. Resumable.

Usage: python scripts/distractor_load_v2/truncate_lora.py --model qwen2b --seed 42
"""
import argparse
import csv
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from genloss.distractor_load_v2 import DATA, RESULTS, SPLIT_PATH, adapter_path, labels, load_meta, model_spec, write_csv  # noqa: E402
from genloss.finetuning import load_counting_examples, split_examples  # noqa: E402
from genloss.lora import LoRAConfig, inject_lora, load_lora_state_dict  # noqa: E402
from genloss.mechanism import behaviour, lora_svd, predict, s_beh_boot, truncate_lora  # noqa: E402
from genloss.models import language_model_root, load_model_and_processor, model_device  # noqa: E402
from genloss.splits import load_split_file  # noqa: E402

KS = (1, 2, 4, 8)
CONDS = ("p000", "d1_p025", "d2_p025", "d1_p100", "d2_p100")
DOMAINS = ("d1", "d0")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--limit", type=int, help="smoke test: first n test images, output under <out>/smoke")
    args = parser.parse_args()
    m = model_spec(args.model)
    tag = m["model_tag"]
    out = RESULTS / tag / "svd_truncation" / f"seed_{args.seed}"
    out = out / "smoke" if args.limit else out
    out.mkdir(parents=True, exist_ok=True)
    split = load_split_file(SPLIT_PATH)
    data = {d: split_examples(load_counting_examples(DATA / d), split["test"])[: args.limit] for d in DOMAINS}
    lab = {d: labels(load_meta(d), [e.sample_id for e in data[d]]) for d in DOMAINS}

    pred_path, csv_path = out / "truncation_predictions.csv", out / "truncation.csv"
    done, rows = set(), []
    preds = []
    if pred_path.exists() and csv_path.exists():
        counts = {}
        for r in csv.DictReader(open(pred_path)):
            counts.setdefault((r["condition"], int(r["k"]), r["mode"], r["domain"]), []).append(r)
        done = {key for key, v in counts.items() if len(v) == len(data[key[3]])}
        preds = [r for key in done for r in counts[key]]
        rows = [r for r in csv.DictReader(open(csv_path)) if (r["condition"], int(r["k"]), r["mode"], r["domain"]) in done]

    model, processor = load_model_and_processor(m["model_id"], m["revision"])
    model.eval()
    ckpts = {c: torch.load(adapter_path(tag, c, args.seed), map_location="cpu") for c in CONDS}
    cfg = ckpts["p000"]["lora_config"]
    scaling = cfg["alpha"] / cfg["rank"]
    inject_lora(language_model_root(model), LoRAConfig(rank=cfg["rank"], alpha=cfg["alpha"], dropout=cfg["dropout"],
                                                      target_modules=tuple(cfg["target_modules"])))
    model.to(model_device(model))

    if not (out / "spectra.csv").exists():
        spectra = []
        for cond, ck in ckpts.items():
            st = ck["state_dict"]
            for name in [n for n in st if n.endswith(".lora_a")]:
                _, s, _ = lora_svd(st[name], st[name[:-len(".lora_a")] + ".lora_b"], scaling)
                spectra.append(dict(model=args.model, seed=args.seed, condition=cond, module=name[:-len(".lora_a")],
                                    **{f"s{i + 1}": float(v) for i, v in enumerate(s)}))
        write_csv(out / "spectra.csv", spectra)

    plan = [(c, 16, "full") for c in CONDS] + [(c, k, mode) for c in CONDS for mode in ("top", "random") for k in KS]
    plan.append(("raw", 0, "none"))
    for cond, k, mode in plan:
        if all((cond, k, mode, d) in done for d in DOMAINS):
            continue
        if cond == "raw":
            state, share = {n: torch.zeros_like(v) for n, v in ckpts["p000"]["state_dict"].items()}, 0.0
        elif mode == "full":
            state, share = ckpts[cond]["state_dict"], 1.0
        else:
            state, share = truncate_lora(ckpts[cond]["state_dict"], scaling, k, mode, np.random.default_rng(100 + k))
        load_lora_state_dict(model, state)
        model.eval()
        for domain in DOMAINS:
            if (cond, k, mode, domain) in done:
                continue
            lb = lab[domain]
            p = predict(model, processor, data[domain], args.batch_size)
            rec = dict(model=args.model, seed=args.seed, condition=cond, k=k, mode=mode, domain=domain, energy_kept=share,
                       **behaviour(p, lb["t"], lb["k"], lb["colour"]))
            if domain == "d1":
                rng = np.random.default_rng(zlib.crc32(f"{cond}|{k}|{mode}".encode()))
                rec["S_beh_lo"], rec["S_beh_hi"] = s_beh_boot(p, lb["t"], lb["k"], lb["colour"], rng)
            rows.append(rec)
            preds.extend(dict(condition=cond, k=k, mode=mode, domain=domain, id=e.sample_id, predicted=v)
                         for e, v in zip(data[domain], p))
            print({a: (round(b, 3) if isinstance(b, float) else b) for a, b in rec.items()}, flush=True)
            write_csv(csv_path, rows)
            write_csv(pred_path, preds)
    if not args.limit:
        (out / "complete.json").write_text(json.dumps(dict(model=args.model, seed=args.seed, n_rows=len(rows)), indent=1))


if __name__ == "__main__":
    main()
