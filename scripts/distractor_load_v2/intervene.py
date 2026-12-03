#!/usr/bin/env python3
"""RQ4: is the distractor component along the target axis used? Prompt-final residual edits at fixed depths (v2).

Same design as v1 (scripts/distractor_load/intervene.py), per model and training seed, on the d1 test set (1,000 ids).
Axes come from the cached d1 test states of the same model / condition / seed, colour partialled, raw residual units:
b_t, b_k = OLS of the block output on (t, k); u = b_t / |b_t|; distractor component c = (b_k . u) u. Cross-fitted:
axes are fit on one half of the images and applied to the other half, and vice versa.

  remove   h <- h - k_i c                 in p000 (should reduce the shortcut)
  add      h <- h + k_i s_ref |b_t| u     in d1_p100 and d2_p100, s_ref = p000's raw-unit S at that layer (same seed,
                                          same fit half): each distractor is pushed along the adapter's own target axis
                                          as far as p000 pushes it (should induce over-counting)
  random   same per-image norm, direction orthogonal to u (control)
  shuffled the edit with k permuted across images (control)
Applied once, at the prompt-final position of the prefill pass, at relative depths 0.25 0.4 0.5 0.6 0.75 0.9.
Effects are edited - unedited on the same images with paired bootstrap CIs (1,000). Resumable: finished runs are
read back from the predictions file. Writes interventions/seed_<s>/{d1.csv, d1_predictions.csv, complete.json}.

Usage: python scripts/distractor_load_v2/intervene.py --model qwen2b --seed 42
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
from genloss.distractor_load_v2 import ANSWER_MAX, ANSWER_MIN, DATA, RESULTS, SPLIT_PATH, adapter_path, edit_layers, labels, load_meta, model_spec, states_dir, write_csv  # noqa: E402
from genloss.finetuning import greedy_responses, load_counting_examples, score_responses, split_examples  # noqa: E402
from genloss.geometry import COLOURS  # noqa: E402
from genloss.lora import LoRAConfig, inject_lora, load_lora_state_dict  # noqa: E402
from genloss.models import language_model_root, load_model_and_processor, message_builder, model_device  # noqa: E402
from genloss.representation_cache import load_states  # noqa: E402
from genloss.splits import load_split_file  # noqa: E402

DEPTHS = (0.25, 0.4, 0.5, 0.6, 0.75, 0.9)
PLAN = (("p000", "remove"), ("d1_p100", "add"), ("d2_p100", "add"))


def axes(path, layer, t, k, colour, idx):
    H = load_states(path, [layer])[layer].astype(np.float64)[: len(t)][idx]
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
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--limit", type=int, help="smoke test: first n test images, output under <out>/smoke")
    args = parser.parse_args()
    m = model_spec(args.model)
    tag = m["model_tag"]
    out = RESULTS / tag / "interventions" / f"seed_{args.seed}"
    out = out / "smoke" if args.limit else out
    out.mkdir(parents=True, exist_ok=True)
    split = load_split_file(SPLIT_PATH)
    examples = split_examples(load_counting_examples(DATA / "d1"), split["test"])[: args.limit]
    ids = [e.sample_id for e in examples]
    lab = labels(load_meta("d1"), ids)
    t, k, colour = lab["t"], lab["k"], lab["colour"]
    rng = np.random.default_rng(1729)
    half = rng.permutation(len(ids)) < len(ids) // 2
    k_shuffled = rng.permutation(k)
    C = np.stack([colour == c for c in COLOURS], 1).astype(float)

    def beh(preds, sel):
        X = np.c_[C, t, k][sel]
        b = np.linalg.lstsq(X, preds[sel], rcond=None)[0]
        return b[4] / b[3], b[3], b[4]

    # resume
    pred_path, csv_path = out / "d1_predictions.csv", out / "d1.csv"
    done_preds, rows = {}, []
    if pred_path.exists() and csv_path.exists():
        for r in csv.DictReader(open(pred_path)):
            done_preds.setdefault((r["condition"], r["mode"], int(r["layer"])), {})[r["id"]] = \
                float(r["predicted"]) if r["predicted"] not in ("", "nan") else np.nan
        done_preds = {key: v for key, v in done_preds.items() if len(v) == len(ids)}
        rows = [r for r in csv.DictReader(open(csv_path)) if (r["condition"], r["mode"], int(r["layer"])) in done_preds]
    pred_rows = [dict(condition=c, mode=md, layer=ly, id=i, predicted=v[i]) for (c, md, ly), v in done_preds.items() for i in ids]

    model, processor = load_model_and_processor(m["model_id"], m["revision"])
    model.eval()
    decoder = language_model_root(model)
    n_layers = len(decoder.layers)
    base_preds = {}
    injected = False
    for cond, mode in PLAN:
        ckpt = torch.load(adapter_path(tag, cond, args.seed), map_location="cpu")
        if not injected:
            cfg = ckpt["lora_config"]
            inject_lora(decoder, LoRAConfig(rank=cfg["rank"], alpha=cfg["alpha"], dropout=cfg["dropout"],
                                            target_modules=tuple(cfg["target_modules"])))
            model.to(model_device(model))
            injected = True
        load_lora_state_dict(model, ckpt["state_dict"])
        model.eval()

        def run(tagname, layer, deltas):
            key = (cond, tagname, layer)
            if key in done_preds:
                preds = np.array([done_preds[key][i] for i in ids])
                if tagname == "none":
                    base_preds[cond] = preds
                return
            preds = np.full(len(ids), np.nan)
            edit = Edit(decoder.layers[layer]) if deltas is not None else None
            try:
                for start in range(0, len(ids), args.batch_size):
                    sl = slice(start, start + args.batch_size)
                    if edit is not None:
                        edit.delta = torch.tensor(deltas[sl], dtype=torch.float32)
                    resp = greedy_responses(model, processor, examples[sl], build_messages=message_builder(),
                                            device=model_device(model), batch_size=args.batch_size)
                    for j, r in enumerate(score_responses(examples[sl], resp, answer_min=ANSWER_MIN, answer_max=ANSWER_MAX)):
                        preds[start + j] = np.nan if r["predicted_answer"] is None else r["predicted_answer"]
            finally:
                if edit is not None:
                    edit.handle.remove()
            ok = ~np.isnan(preds)
            s_beh, b_t, b_k = beh(preds, ok)
            rec = dict(model=args.model, seed=args.seed, condition=cond, mode=tagname, layer=layer,
                       depth=round((layer + 1) / (n_layers + 1), 3) if layer >= 0 else np.nan,
                       accuracy=float(np.mean(preds == t)), signed_error=float(np.nanmean(preds - t)),
                       mae=float(np.nanmean(np.abs(preds - t))), S_beh=s_beh, slope_t=b_t, slope_k=b_k,
                       n_unparsed=int((~ok).sum()))
            if tagname == "none":
                base_preds[cond] = preds
            else:
                ref = base_preds[cond]
                both = ok & ~np.isnan(ref)
                idx = np.flatnonzero(both)
                rng_boot = np.random.default_rng(zlib.crc32(f"{cond}|{tagname}|{layer}".encode()))  # per run: resumable
                d_s, d_e = [], []
                for _ in range(1000):
                    b = rng_boot.choice(idx, len(idx))
                    d_s.append(beh(preds, b)[0] - beh(ref, b)[0])
                    d_e.append(np.mean(preds[b] - ref[b]))
                rec["dS_beh"] = s_beh - beh(ref, both)[0]
                rec["dS_beh_lo"], rec["dS_beh_hi"] = np.percentile(d_s, [2.5, 97.5])
                rec["d_signed"] = float(np.mean(preds[both] - ref[both]))
                rec["d_signed_lo"], rec["d_signed_hi"] = np.percentile(d_e, [2.5, 97.5])
                rec["d_accuracy"] = rec["accuracy"] - float(np.mean(ref == t))
            rows.append(rec)
            pred_rows.extend(dict(condition=cond, mode=tagname, layer=layer, id=i, predicted=p_) for i, p_ in zip(ids, preds))
            print({a: (round(b, 3) if isinstance(b, float) else b) for a, b in rec.items()}, flush=True)
            write_csv(csv_path, rows)
            write_csv(pred_path, pred_rows)

        run("none", -1, None)
        for layer in edit_layers(n_layers, DEPTHS):
            key = f"block_{layer + 1:02d}"
            deltas, ctrl, shuf = (np.zeros((len(ids), decoder.config.hidden_size)) for _ in range(3))
            for fit, apply in ((half, ~half), (~half, half)):
                bt, bk = axes(states_dir(tag, cond, args.seed) / "d1.npz", key, t, k, colour, np.flatnonzero(fit))
                u = bt / np.linalg.norm(bt)
                if mode == "remove":
                    direction = -(bk @ u) * u
                else:
                    bt0, bk0 = axes(states_dir(tag, "p000", args.seed) / "d1.npz", key, t, k, colour, np.flatnonzero(fit))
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
    if args.limit:
        return
    (out / "complete.json").write_text(json.dumps(dict(model=args.model, seed=args.seed, n_runs=len(rows), depths=DEPTHS,
                                                      layers=edit_layers(n_layers, DEPTHS)), indent=1))


if __name__ == "__main__":
    main()
