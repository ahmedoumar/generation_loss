#!/usr/bin/env python3
"""Attention-pattern and LoRA-weight swaps between adapters (v2; same method as scripts/distractor_load/swap_mechanism.py).

Recipient <- donor in a window of blocks (early / middle / late thirds of the decoder, and all blocks):
  attention  the donor's post-softmax attention probabilities (all heads and query positions, prefill pass only)
             replace the recipient's; the recipient keeps its own values, output projections and MLPs.
  weights    the recipient's LoRA tensors in the window are replaced by the donor's (raw donor = zero update).
Pairs: p000 <- raw, p000 <- d1_p025, d1_p025 <- p000, p000 <- d2_p025, d2_p025 <- p000; the all-block window for the
non-raw pairs. Every run, baselines included, uses the same eager attention (genloss.mechanism.AttentionSwap).
Test sets: d1 (S_beh, signed error, accuracy with paired bootstrap CIs against the recipient's own baseline) and d0
(accuracy). Per-image answers are saved; finished runs are skipped on restart.

Usage: python scripts/distractor_load_v2/swap_mechanism.py --model qwen2b --seed 42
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
from genloss.distractor_load_v2 import DATA, RESULTS, SPLIT_PATH, adapter_path, labels, load_meta, model_spec, thirds, write_csv  # noqa: E402
from genloss.finetuning import load_counting_examples, split_examples  # noqa: E402
from genloss.lora import LoRAConfig, inject_lora, load_lora_state_dict  # noqa: E402
from genloss.mechanism import AttentionSwap, behaviour, lora_layer, predict, prefill, s_beh_boot  # noqa: E402
from genloss.models import language_model_root, load_model_and_processor, model_device  # noqa: E402
from genloss.splits import load_split_file  # noqa: E402

PAIRS = [("p000", "raw"), ("p000", "d1_p025"), ("d1_p025", "p000"), ("p000", "d2_p025"), ("d2_p025", "p000")]
ADAPTERS = ("p000", "d1_p025", "d2_p025")
DOMAINS = ("d1", "d0")


def runs():
    out = [(kind, r, d, w) for kind in ("attention", "weights") for r, d in PAIRS for w in ("early", "middle", "late")]
    return out + [(kind, r, d, "all") for kind in ("attention", "weights") for r, d in PAIRS if d != "raw"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--limit", type=int, help="smoke test: first n test images, output under <out>/smoke")
    args = parser.parse_args()
    m = model_spec(args.model)
    tag = m["model_tag"]
    out = RESULTS / tag / "swaps" / f"seed_{args.seed}"
    out = out / "smoke" if args.limit else out
    out.mkdir(parents=True, exist_ok=True)
    split = load_split_file(SPLIT_PATH)
    data = {d: split_examples(load_counting_examples(DATA / d), split["test"])[: args.limit] for d in DOMAINS}
    lab = {d: labels(load_meta(d), [e.sample_id for e in data[d]]) for d in DOMAINS}

    pred_path, csv_path = out / "swap_predictions.csv", out / "swaps.csv"
    done, rows = {}, []
    if pred_path.exists() and csv_path.exists():
        for r in csv.DictReader(open(pred_path)):
            done.setdefault((r["kind"], r["recipient"], r["donor"], r["window"], r["domain"]), []).append(
                float(r["predicted"]) if r["predicted"] not in ("", "nan") else np.nan)
        done = {key: np.array(v) for key, v in done.items() if len(v) == len(data[key[4]])}
        rows = [r for r in csv.DictReader(open(csv_path))
                if (r["kind"], r["recipient"], r["donor"], r["window"], r["domain"]) in done]
    preds = [dict(kind=key[0], recipient=key[1], donor=key[2], window=key[3], domain=key[4], id=e.sample_id, predicted=v)
             for key, arr in done.items() for e, v in zip(data[key[4]], arr)]

    model, processor = load_model_and_processor(m["model_id"], m["revision"])
    model.eval()
    decoder = language_model_root(model)
    windows = thirds(len(decoder.layers))
    states = {c: torch.load(adapter_path(tag, c, args.seed), map_location="cpu") for c in ADAPTERS}
    cfg = states["p000"]["lora_config"]
    inject_lora(decoder, LoRAConfig(rank=cfg["rank"], alpha=cfg["alpha"], dropout=cfg["dropout"],
                                    target_modules=tuple(cfg["target_modules"])))
    model.to(model_device(model))
    model.eval()
    dev = model_device(model)
    adapters = {c: {k: v.to(dev) for k, v in s["state_dict"].items()} for c, s in states.items()}
    adapters["raw"] = {k: torch.zeros_like(v) for k, v in adapters["p000"].items()}
    swap = AttentionSwap(decoder)

    def use(state):
        load_lora_state_dict(model, state)
        model.eval()

    base = {}

    def record(kind, recipient, donor, window, domain, p):
        lb = lab[domain]
        t, k, colour = lb["t"], lb["k"], lb["colour"]
        rng = np.random.default_rng(zlib.crc32(f"{kind}|{recipient}|{donor}|{window}|{domain}".encode()))
        rec = dict(model=args.model, seed=args.seed, kind=kind, recipient=recipient, donor=donor, window=window,
                   window_blocks=f"{windows[window][0] + 1}-{windows[window][-1] + 1}" if window in windows else "",
                   domain=domain, **behaviour(p, t, k, colour))
        if domain == "d1":
            if kind == "baseline":
                rec["S_beh_lo"], rec["S_beh_hi"] = s_beh_boot(p, t, k, colour, rng)
            else:
                ref = base[(recipient, domain)]
                both = ~np.isnan(p) & ~np.isnan(ref)
                rec["dS_beh"] = rec["S_beh"] - behaviour(ref, t, k, colour)["S_beh"]
                rec["dS_beh_lo"], rec["dS_beh_hi"] = s_beh_boot(p, t, k, colour, rng, ref=ref)
                d = p[both] - ref[both]
                rec["d_signed"] = float(d.mean())
                rec["d_signed_lo"], rec["d_signed_hi"] = np.percentile(
                    [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)], [2.5, 97.5])
        if kind != "baseline":
            rec["d_accuracy"] = rec["accuracy"] - float(np.mean(base[(recipient, domain)] == t))
        rows.append(rec)
        preds.extend(dict(kind=kind, recipient=recipient, donor=donor, window=window, domain=domain, id=e.sample_id,
                          predicted=v) for e, v in zip(data[domain], p))
        print({a: (round(b, 3) if isinstance(b, float) else b) for a, b in rec.items()}, flush=True)
        write_csv(csv_path, rows)
        write_csv(pred_path, preds)

    swap.set(None)
    for cond in ("raw", *ADAPTERS):
        for domain in DOMAINS:
            key = ("baseline", cond, cond, "none", domain)
            if key in done:
                base[(cond, domain)] = done[key]
                continue
            use(adapters[cond])
            base[(cond, domain)] = predict(model, processor, data[domain], args.batch_size)
            record("baseline", cond, cond, "none", domain, base[(cond, domain)])

    for kind, recipient, donor, window in runs():
        layers = windows[window]
        for domain in DOMAINS:
            if (kind, recipient, donor, window, domain) in done:
                continue
            if kind == "weights":
                use({n: (adapters[donor][n] if lora_layer(n) in layers else v) for n, v in adapters[recipient].items()})
                swap.set(None)
                p = predict(model, processor, data[domain], args.batch_size)
            else:
                def before(chunk, recipient=recipient, donor=donor, layers=layers):
                    use(adapters[donor])
                    swap.set("capture", layers)
                    prefill(model, processor, chunk)
                    use(adapters[recipient])
                    swap.set("inject", layers)
                p = predict(model, processor, data[domain], args.batch_size, before_batch=before)
                swap.set(None)
            record(kind, recipient, donor, window, domain, p)
    if not args.limit:
        (out / "complete.json").write_text(json.dumps(dict(model=args.model, seed=args.seed, n_rows=len(rows),
                                                          windows={k: [v[0] + 1, v[-1] + 1] for k, v in windows.items()}), indent=1))


if __name__ == "__main__":
    main()
