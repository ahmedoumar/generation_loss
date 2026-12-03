#!/usr/bin/env python3
"""RQ4: is the distractor component along the target axis used? Prompt-final residual interventions at fixed depths.

Axes come from cached load-test states of the same model/condition, colour partialled, in raw residual units:
b_t, b_k = OLS of the block output on (t, k). The distractor component along the target axis is
c = (b_k . u) u with u = b_t / |b_t|. Cross-fitting: axes are fit on one half of the test images and applied to
the other half, and vice versa, so no image defines its own intervention.

  remove   h <- h - k_i c         (in the distractor-free p000 adapter: should reduce over-counting)
  add      h <- h + k_i s_ref b_t   (in the p100 adapter, s_ref = p000's raw-unit S at that layer: each distractor
                                    is pushed along p100's own target axis as far as p000 pushes it; should
                                    induce over-counting)
  random   same per-image norm as the intervention, direction orthogonal to u (control)
  shuffled the intervention with k permuted across images (control: specific to each image's distractors?)
The edit is applied once, at the prompt-final position of the prefill pass, at relative depths 0.25 ... 0.9.
Answers are greedy free generations scored with the canonical parser. Effects are reported against the unedited
adapter on the same images with paired bootstrap CIs (1,000 resamples); per-image predictions are saved.

Usage: python scripts/distractor_load/intervene.py --model qwen2b
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from genloss.distractor_load import CONTRACT, ROOT, adapter_path, model_spec, states_dir, write_csv  # noqa: E402
from genloss.finetuning import greedy_responses, load_counting_examples, score_responses, split_examples  # noqa: E402
from genloss.geometry import COLOURS  # noqa: E402
from genloss.lora import LoRAConfig, inject_lora, load_lora_state_dict  # noqa: E402
from genloss.models import language_model_root, load_model_and_processor, message_builder, model_device  # noqa: E402
from genloss.representation_cache import load_states  # noqa: E402
from genloss.splits import load_split_file  # noqa: E402

DEPTHS = (0.25, 0.4, 0.5, 0.6, 0.75, 0.9)


def axes(path, layer, t, k, colour, idx):
    H = load_states(path, [layer])[layer].astype(np.float64)[idx]
    C = np.stack([colour[idx] == c for c in COLOURS], 1).astype(float)
    res = lambda A: A - C @ np.linalg.lstsq(C, A, rcond=None)[0]  # noqa: E731
    B = np.linalg.lstsq(res(np.c_[t[idx], k[idx]]), res(H), rcond=None)[0]
    return B[0], B[1]


class Edit:
    def __init__(self, layer_module):
        self.delta = None
        self.handle = layer_module.register_forward_hook(self.hook)

    def hook(self, module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        if self.delta is None or h.shape[1] == 1:  # decode steps are left untouched
            return output
        h = h.clone()
        h[:, -1] += self.delta.to(h.device, h.dtype)
        return (h, *output[1:]) if isinstance(output, tuple) else h


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()
    m = model_spec(args.model)
    base = ROOT / "results/distractor_load_v1" / m["model_tag"]
    states = states_dir(m["model_tag"])
    split = load_split_file(ROOT / CONTRACT["split"]["path"])
    meta = {json.loads(line)["id"]: json.loads(line) for line in open(ROOT / CONTRACT["data_root"] / "load/metadata.jsonl")}
    examples = split_examples(load_counting_examples(ROOT / CONTRACT["data_root"] / "load"), split["test"])
    ids = [e.sample_id for e in examples]
    t = np.array([meta[i]["target_count"] for i in ids], float)
    k = np.array([meta[i]["distractor_count"] for i in ids], float)
    colour = np.array([meta[i]["target_color"] for i in ids])
    rng = np.random.default_rng(1729)
    half = rng.permutation(len(ids)) < len(ids) // 2
    k_shuffled = rng.permutation(k)

    model, processor = load_model_and_processor(m["model_id"], m["revision"])
    model.eval()
    decoder = language_model_root(model)
    n_layers = len(decoder.layers)
    out_path = base / "interventions" / "load.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows, pred_rows, base_preds = [], [], {}
    rng_boot = np.random.default_rng(7)
    C = np.stack([colour == c for c in COLOURS], 1).astype(float)

    def beh(preds, sel):
        """S_beh = b_k / b_t from answer ~ t + k + target colour on the selected images (index or mask)."""
        X = np.c_[C, t, k][sel]
        b = np.linalg.lstsq(X, preds[sel], rcond=None)[0]
        return b[4] / b[3], b[3], b[4]

    injected = False
    for cond, mode in (("p000", "remove"), ("p100", "add")):
        ckpt = torch.load(adapter_path(m["model_tag"], cond), map_location="cpu")
        if not injected:
            cfg = ckpt["lora_config"]
            inject_lora(decoder, LoRAConfig(rank=cfg["rank"], alpha=cfg["alpha"], dropout=cfg["dropout"],
                                            target_modules=tuple(cfg["target_modules"])))
            model.to(model_device(model))
            injected = True
        load_lora_state_dict(model, ckpt["state_dict"])
        model.eval()

        def run(tag, layer, deltas):
            preds = np.full(len(ids), np.nan)
            edit = Edit(decoder.layers[layer]) if deltas is not None else None
            try:
                for start in range(0, len(ids), args.batch_size):
                    sl = slice(start, start + args.batch_size)
                    if edit is not None:
                        edit.delta = torch.tensor(deltas[sl], dtype=torch.float32)  # one row per example
                    resp = greedy_responses(model, processor, examples[sl], build_messages=message_builder(),
                                            device=model_device(model), batch_size=args.batch_size)
                    for j, r in enumerate(score_responses(examples[sl], resp)):
                        preds[start + j] = np.nan if r["predicted_answer"] is None else r["predicted_answer"]
            finally:
                if edit is not None:
                    edit.handle.remove()
            ok = ~np.isnan(preds)
            s_beh, b_t, b_k = beh(preds, ok)
            rec = dict(model=args.model, condition=cond, mode=tag, layer=layer,
                       depth=round((layer + 1) / (n_layers + 1), 3) if layer >= 0 else np.nan,
                       accuracy=float(np.mean(preds == t)), signed_error=float(np.nanmean(preds - t)),
                       mae=float(np.nanmean(np.abs(preds - t))), S_beh=s_beh, slope_t=b_t, slope_k=b_k,
                       n_unparsed=int((~ok).sum()))
            if tag == "none":
                base_preds[cond] = preds
            else:  # paired bootstrap over images: edited minus unedited on the same resampled images
                ref = base_preds[cond]
                both = ok & ~np.isnan(ref)
                idx = np.flatnonzero(both)
                d_s, d_e = [], []
                for _ in range(1000):
                    b = rng_boot.choice(idx, len(idx))
                    d_s.append(beh(preds, b)[0] - beh(ref, b)[0])
                    d_e.append(np.mean(preds[b] - ref[b]))
                rec["dS_beh"] = s_beh - beh(ref, both)[0]
                rec["dS_beh_lo"], rec["dS_beh_hi"] = np.percentile(d_s, [2.5, 97.5])
                rec["d_signed"] = float(np.mean(preds[both] - ref[both]))
                rec["d_signed_lo"], rec["d_signed_hi"] = np.percentile(d_e, [2.5, 97.5])
            rows.append(rec)
            for i, p_ in zip(ids, preds):
                pred_rows.append(dict(condition=cond, mode=tag, layer=layer, id=i, predicted=p_))
            print(rec, flush=True)
            write_csv(out_path, rows)
            write_csv(out_path.with_name("load_predictions.csv"), pred_rows)

        run("none", -1, None)
        for depth in DEPTHS:
            layer = int(round(depth * n_layers)) - 1
            key = f"block_{layer + 1:02d}"
            deltas, ctrl, shuf = (np.zeros((len(ids), decoder.config.hidden_size)) for _ in range(3))
            for fit, apply in ((half, ~half), (~half, half)):
                bt, bk = axes(states / cond / "load.npz", key, t, k, colour, np.flatnonzero(fit))
                u = bt / np.linalg.norm(bt)
                if mode == "remove":
                    direction = -(bk @ u) * u
                else:  # p000's own S at this layer (raw units, same fit half) sets how target-like each distractor becomes
                    bt0, bk0 = axes(states / "p000/load.npz", key, t, k, colour, np.flatnonzero(fit))
                    direction = (bk0 @ bt0) / (bt0 @ bt0) * np.linalg.norm(bt) * u
                r = rng.standard_normal(len(u))
                r -= (r @ u) * u
                r *= np.linalg.norm(direction) / np.linalg.norm(r)
                a = np.flatnonzero(apply)
                deltas[a] = k[a, None] * direction
                ctrl[a] = k[a, None] * r
                shuf[a] = k_shuffled[a, None] * direction
            run(mode, layer, deltas)
            run("random", layer, ctrl)
            run(f"{mode}_shuffled", layer, shuf)


if __name__ == "__main__":
    main()
