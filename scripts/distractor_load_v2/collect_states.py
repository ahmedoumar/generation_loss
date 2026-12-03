#!/usr/bin/env python3
"""Greedy answers and prompt-final residual states for the raw model and each v2 adapter on the four test sets.

Per condition x seed x test domain (d0, d1, d2, fixed_total; 1,000 test ids each): <domain>_predictions.csv and a
state cache [n_sites, n, width] (decoder input, each block output, final norm; genloss.representation_cache). The
cache is validated on the fly: the frozen lm_head applied to the cached final-norm state must reproduce the first
generated token for >= 99% of images. These predictions are the canonical test predictions of the study. The
predictions file is written last and marks a cell as complete; finished cells are skipped.

Usage: python scripts/distractor_load_v2/collect_states.py --model qwen2b --conditions raw
       python scripts/distractor_load_v2/collect_states.py --model qwen2b --seed 42 --conditions p000 d1_p025
"""
import argparse
import csv
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from genloss.distractor_load_v2 import ANSWER_MAX, ANSWER_MIN, CONTRACT, DATA, SPLIT_PATH, adapter_path, model_spec, states_dir  # noqa: E402
from genloss.finetuning import build_prompt_inputs, greedy_responses, load_counting_examples, score_responses, split_examples, summarize_records  # noqa: E402
from genloss.lora import LoRAConfig, inject_lora, load_lora_state_dict  # noqa: E402
from genloss.models import language_model_root, load_model_and_processor, message_builder, model_device  # noqa: E402
from genloss.representation_cache import PromptFinalCapture, save_states  # noqa: E402
from genloss.splits import load_split_file  # noqa: E402

FIELDS = ["id", "true_answer", "predicted_answer", "correct", "abs_error", "model_response", "parse_status",
          "parse_rule", "parser_version", "first_token_id"]


@torch.no_grad()
def collect(model, processor, examples, batch_size, build_messages):
    """Prompt-final states [n_sites, n, w], first greedy token per example, site keys."""
    decoder = language_model_root(model)
    capture = PromptFinalCapture(decoder)
    states, first = [], []
    try:
        for start in range(0, len(examples), batch_size):
            inputs = build_prompt_inputs(processor, examples[start:start + batch_size],
                                         build_messages=build_messages).to(model_device(model))
            capture.begin(inputs["attention_mask"])
            first.append(model(**inputs).logits[:, -1].argmax(-1).cpu())
            states.append(capture.finish())
    finally:
        capture.close()
    return torch.cat(states, 1), torch.cat(first), capture.keys


def pending(model_tag, cond, seed):
    return [d for d in CONTRACT["test_domains"] if not (states_dir(model_tag, cond, seed) / f"{d}_predictions.csv").exists()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, help="training seed of the adapters (not needed for raw)")
    parser.add_argument("--conditions", nargs="+", required=True)
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()
    m = model_spec(args.model)
    todo = [c for c in args.conditions if pending(m["model_tag"], c, args.seed)]
    if not todo:
        print("nothing to do", flush=True)
        return
    if any(c != "raw" for c in todo) and args.seed is None:
        raise SystemExit("--seed is required for adapter conditions")
    split = load_split_file(SPLIT_PATH)
    build_messages = message_builder("image_first")
    model, processor = load_model_and_processor(m["model_id"], m["revision"])
    model.eval()
    lm_head = model.get_output_embeddings()
    injected = False
    for cond in todo:
        if cond != "raw":
            ckpt = torch.load(adapter_path(m["model_tag"], cond, args.seed), map_location="cpu")
            if not injected:
                cfg = ckpt["lora_config"]
                inject_lora(language_model_root(model), LoRAConfig(
                    rank=cfg["rank"], alpha=cfg["alpha"], dropout=cfg["dropout"], target_modules=tuple(cfg["target_modules"])))
                model.to(model_device(model))
                injected = True
            load_lora_state_dict(model, ckpt["state_dict"])
            model.eval()
        elif injected:
            raise ValueError("raw must be collected before any adapter is injected")
        out_dir = states_dir(m["model_tag"], cond, args.seed)
        for domain in pending(m["model_tag"], cond, args.seed):
            examples = split_examples(load_counting_examples(DATA / CONTRACT["test_domains"][domain]), split["test"])
            states, first, keys = collect(model, processor, examples, args.batch_size, build_messages)
            responses = greedy_responses(model, processor, examples, build_messages=build_messages,
                                         device=model_device(model), batch_size=args.batch_size)
            records = score_responses(examples, responses, answer_min=ANSWER_MIN, answer_max=ANSWER_MAX)
            with torch.no_grad():
                head = lm_head(states[-1].to(lm_head.weight.device)).argmax(-1).cpu()
            match = float((head == first).float().mean())
            if match < 0.99:
                raise RuntimeError(f"cached final-norm state does not reproduce the first token ({match:.3f})")
            for r, f in zip(records, first.tolist()):
                r["first_token_id"] = f
            summary = summarize_records(records)
            identity = f"{m['model_tag']}/{cond}/seed_{args.seed if cond != 'raw' else 'none'}/{domain}"
            meta = {"model": m["model_id"], "revision": m["revision"], "condition": cond, "seed": args.seed if cond != "raw" else None,
                    "domain": domain, "order": "image_first", "ids": [e.sample_id for e in examples],
                    "first_token_match": match, "summary": summary, "identity": identity, "site": "prompt-final token"}
            out_dir.mkdir(parents=True, exist_ok=True)
            for stale in (out_dir / f"{domain}.npz", out_dir / f"{domain}.json"):  # left by an interrupted run
                stale.unlink(missing_ok=True)
            save_states(out_dir / f"{domain}.npz", states, keys, meta)
            with open(out_dir / f"{domain}_predictions.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=FIELDS)
                w.writeheader()
                w.writerows(records)
            print(f"{m['key']} {cond} seed {args.seed} {domain}: acc {summary['accuracy']:.3f} mae {summary['mae']} "
                  f"unparsed {summary['n_unparsed']} head-match {match:.3f}", flush=True)


if __name__ == "__main__":
    main()
