#!/usr/bin/env python3
"""Attention-pattern and LoRA-weight swaps between adapters (contract: distractor_load_v1_mechanism.json, "swaps").

Recipient <- donor in a window of blocks:
  attention  the donor's post-softmax attention probabilities (all heads and query positions, prefill pass only)
             replace the recipient's; the recipient keeps its own values, output projections and MLPs. Per batch the
             donor's adapter is loaded, its patterns captured on the exact generation inputs, then the recipient's
             adapter is loaded and generates with the patterns injected.
  weights    the recipient's LoRA tensors in the window are replaced by the donor's (raw donor = zero update).
Pairs: p000 <- raw, p000 <- p025, p025 <- p000, each in early (1-9), middle (10-18) and late (19-28) windows, plus
the all-block window for p000 <- p025 and p025 <- p000. Every run, the unswapped baselines included, uses the same
eager attention (genloss.mechanism.AttentionSwap), so baselines are recomputed here rather than read from the
SDPA-generated caches (bf16 kernels differ on a few borderline answers).

Load: S_beh, signed error, accuracy with paired bootstrap CIs (1,000) against the recipient's own baseline; clean:
accuracy. Per-image answers are saved.

Usage: python scripts/distractor_load/swap_mechanism.py --model qwen2b
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from genloss.distractor_load import CONTRACT, ROOT, RESULTS, adapter_path, model_spec, write_csv  # noqa: E402
from genloss.finetuning import load_counting_examples, split_examples  # noqa: E402
from genloss.lora import LoRAConfig, inject_lora, load_lora_state_dict  # noqa: E402
from genloss.mechanism import AttentionSwap, behaviour, lora_layer, predict, prefill, s_beh_boot  # noqa: E402
from genloss.models import language_model_root, load_model_and_processor, model_device  # noqa: E402
from genloss.splits import load_split_file  # noqa: E402

WINDOWS = {"early": range(0, 9), "middle": range(9, 18), "late": range(18, 28), "all": range(0, 28)}
PAIRS = [("p000", "raw"), ("p000", "p025"), ("p025", "p000")]
RUNS = ([(kind, r, d, w) for kind in ("attention", "weights") for r, d in PAIRS for w in ("early", "middle", "late")]
        + [(kind, r, d, "all") for kind in ("attention", "weights") for r, d in PAIRS if d != "raw"])


def labels(examples, domain):
    meta = {json.loads(line)["id"]: json.loads(line) for line in open(ROOT / CONTRACT["data_root"] / domain / "metadata.jsonl")}
    ids = [e.sample_id for e in examples]
    return tuple(np.array([meta[i][key] for i in ids], float if key != "target_color" else object)
                 for key in ("target_count", "distractor_count", "target_color"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--limit", type=int, help="smoke test: first n test images, output under <out>/smoke")
    args = parser.parse_args()
    m = model_spec(args.model)
    out = RESULTS / m["model_tag"] / "swaps"
    out = out / "smoke" if args.limit else out
    out.mkdir(parents=True, exist_ok=True)
    split = load_split_file(ROOT / CONTRACT["split"]["path"])
    data = {d: split_examples(load_counting_examples(ROOT / CONTRACT["data_root"] / d), split["test"])[: args.limit] for d in ("load", "clean")}
    lab = {d: labels(data[d], d) for d in data}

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
    adapters["raw"] = {k: torch.zeros_like(v) for k, v in adapters["p000"].items()}
    swap = AttentionSwap(decoder)

    def use(state):
        load_lora_state_dict(model, state)
        model.eval()

    rows, preds, base = [], [], {}
    rng = np.random.default_rng(7)

    def record(tag, kind, recipient, donor, window, domain, p):
        t, k, colour = lab[domain]
        rec = dict(model=args.model, kind=kind, recipient=recipient, donor=donor, window=window, domain=domain,
                   **behaviour(p, t, k, colour))
        if domain == "load":
            if kind == "baseline":
                rec["S_beh_lo"], rec["S_beh_hi"] = s_beh_boot(p, t, k, colour, rng)
            else:
                ref = base[(recipient, domain)]
                both = ~np.isnan(p) & ~np.isnan(ref)
                rec["dS_beh"] = rec["S_beh"] - behaviour(ref, t, k, colour)["S_beh"]
                rec["dS_beh_lo"], rec["dS_beh_hi"] = s_beh_boot(p, t, k, colour, rng, ref=ref)
                d = p[both] - ref[both]
                rec["d_signed"] = float(d.mean())
                rec["d_signed_lo"], rec["d_signed_hi"] = np.percentile([d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)], [2.5, 97.5])
        if kind != "baseline":
            ref = base[(recipient, domain)]
            rec["d_accuracy"] = rec["accuracy"] - float(np.mean(ref == lab[domain][0]))
        rows.append(rec)
        preds.extend(dict(kind=kind, recipient=recipient, donor=donor, window=window, domain=domain, id=e.sample_id,
                          predicted=v) for e, v in zip(data[domain], p))
        print({k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in rec.items()}, flush=True)
        write_csv(out / "swaps.csv", rows)
        write_csv(out / "swap_predictions.csv", preds)

    swap.set(None)
    for cond in ("raw", "p000", "p025"):
        use(adapters[cond])
        for domain in ("load", "clean"):
            base[(cond, domain)] = predict(model, processor, data[domain], args.batch_size)
            record("baseline", "baseline", cond, cond, "none", domain, base[(cond, domain)])

    for kind, recipient, donor, window in RUNS:
        layers = list(WINDOWS[window])
        for domain in ("load", "clean"):
            if kind == "weights":
                mixed = {n: (adapters[donor][n] if lora_layer(n) in layers else v) for n, v in adapters[recipient].items()}
                use(mixed)
                swap.set(None)
                p = predict(model, processor, data[domain], args.batch_size)
            else:
                def before(chunk):
                    use(adapters[donor])
                    swap.set("capture", layers)
                    prefill(model, processor, chunk)
                    use(adapters[recipient])
                    swap.set("inject", layers)
                p = predict(model, processor, data[domain], args.batch_size, before_batch=before)
                swap.set(None)
            record(kind, kind, recipient, donor, window, domain, p)


if __name__ == "__main__":
    main()
