#!/usr/bin/env python3
"""Greedy answers and residual states for the raw model and each dose adapter on the three test sets.

Per condition x test domain: <domain>_predictions.csv and a state cache [n_sites, n, width] (decoder input, each
block output, final norm; genloss.representation_cache). The cache is validated on the fly: the frozen lm_head
applied to the cached final-norm state must reproduce the first generated token.

Without --order: the canonical prompt (image -> question); prompt-final states to states/<cond>/<domain>.npz.
--order (prompt-order control, test time only; every adapter was trained image-first) writes to
states_order/<order>/<cond>/ only what is not redundant:
  image_first     <domain>_image.npz      mean over image tokens. These cannot see the question (causal attention),
                                          the question-blind baseline. Prompt-final states are checked bit-identical
                                          to the canonical cache instead of being stored twice.
  question_first  <domain>.npz and <domain>_image.npz        (Q <image> Answer:)
  sandwich        <domain>.npz                               (Q <image> Q Answer:). Its image tokens share the whole
                                          prefix with question_first, equal up to batch-padding noise; not stored.
The predictions file is written last and marks a cell as complete.

Usage: python scripts/distractor_load/collect_states.py --model qwen2b [--conditions raw p000 ...] [--order sandwich]
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from genloss.distractor_load import CONTRACT, ROOT, adapter_path, model_spec, states_dir  # noqa: E402
from genloss.finetuning import build_prompt_inputs, greedy_responses, load_counting_examples, score_responses, split_examples, summarize_records  # noqa: E402
from genloss.lora import LoRAConfig, inject_lora, load_lora_state_dict  # noqa: E402
from genloss.models import PROMPT_ORDERS, language_model_root, load_model_and_processor, message_builder, model_device  # noqa: E402
from genloss.representation_cache import ImageTokenCapture, PromptFinalCapture, load_states, save_states  # noqa: E402
from genloss.splits import load_split_file  # noqa: E402

FIELDS = ["id", "true_answer", "predicted_answer", "correct", "abs_error", "model_response", "parse_status",
          "parse_rule", "parser_version", "first_token_id"]


@torch.no_grad()
def collect(model, processor, examples, batch_size, build_messages, image_tokens=False):
    """Prompt-final states [n_sites, n, w], first greedy token per example, site keys, image-token means or None."""
    decoder = language_model_root(model)
    capture = PromptFinalCapture(decoder)
    images = ImageTokenCapture(decoder) if image_tokens else None
    states, image_states, first = [], [], []
    try:
        for start in range(0, len(examples), batch_size):
            inputs = build_prompt_inputs(processor, examples[start:start + batch_size],
                                         build_messages=build_messages).to(model_device(model))
            capture.begin(inputs["attention_mask"])
            if images:
                images.begin((inputs["input_ids"] == processor.image_token_id) & inputs["attention_mask"].bool())
            first.append(model(**inputs).logits[:, -1].argmax(-1).cpu())
            states.append(capture.finish())
            if images:
                image_states.append(images.finish())
    finally:
        capture.close()
        if images:
            images.close()
    return torch.cat(states, 1), torch.cat(first), capture.keys, torch.cat(image_states, 1) if images else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--conditions", nargs="+", default=["raw", "p000", "p025", "p050", "p100"])
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--order", choices=PROMPT_ORDERS, help="prompt-order control (default: canonical states/)")
    args = parser.parse_args()
    m = model_spec(args.model)
    split = load_split_file(ROOT / CONTRACT["split"]["path"])
    build_messages = message_builder(args.order or "image_first")
    keep_final = args.order in (None, "question_first", "sandwich")
    keep_image = args.order in ("image_first", "question_first")
    model, processor = load_model_and_processor(m["model_id"], m["revision"])
    model.eval()
    lm_head = model.get_output_embeddings()
    injected = False
    for cond in args.conditions:
        if cond != "raw":
            ckpt = torch.load(adapter_path(m["model_tag"], cond), map_location="cpu")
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
        out_dir = states_dir(m["model_tag"], args.order) / cond
        for domain, folder in CONTRACT["test_domains"].items():
            done = out_dir / f"{domain}_predictions.csv"
            if done.exists():
                print("skip", done, flush=True)
                continue
            examples = split_examples(load_counting_examples(ROOT / CONTRACT["data_root"] / folder), split["test"])
            states, first, keys, image_states = collect(model, processor, examples, args.batch_size, build_messages, keep_image)
            responses = greedy_responses(model, processor, examples, build_messages=build_messages,
                                         device=model_device(model), batch_size=args.batch_size)
            records = score_responses(examples, responses)
            with torch.no_grad():
                head = lm_head(states[-1].to(lm_head.weight.device)).argmax(-1).cpu()
            match = float((head == first).float().mean())
            if match < 0.99:
                raise RuntimeError(f"cached final-norm state does not reproduce the first token ({match:.3f})")
            if args.order == "image_first":  # the canonical prompt: must reproduce the canonical cache exactly
                canonical = load_states(states_dir(m["model_tag"]) / cond / f"{domain}.npz")
                if not all(np.array_equal(states[i].float().numpy(), canonical[k]) for i, k in enumerate(keys)):
                    raise RuntimeError(f"image_first prompt-final states differ from the canonical cache ({cond}/{domain})")
            for r, f in zip(records, first.tolist()):
                r["first_token_id"] = f
            summary = summarize_records(records)
            identity = f"{m['model_tag']}/{cond}/{domain}" + (f"/{args.order}" if args.order else "")
            meta = {"model": m["model_id"], "revision": m["revision"], "condition": cond, "domain": domain,
                    "order": args.order or "image_first", "ids": [e.sample_id for e in examples],
                    "first_token_match": match, "summary": summary}
            if keep_final:
                save_states(out_dir / f"{domain}.npz", states, keys, {**meta, "identity": identity, "site": "prompt-final token"})
            if keep_image:
                save_states(out_dir / f"{domain}_image.npz", image_states, keys,
                            {**meta, "identity": identity + "/image_mean", "site": "mean over image tokens"})
            with open(done, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=FIELDS)
                w.writeheader()
                w.writerows(records)
            print(f"{m['key']} {cond} {domain}: acc {summary['accuracy']:.3f} mae {summary['mae']:.2f} "
                  f"head-match {match:.3f}", flush=True)


if __name__ == "__main__":
    main()
