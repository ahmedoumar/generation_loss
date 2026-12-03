#!/usr/bin/env python3
"""SVD truncation of the LoRA update (contract: distractor_load_v1_mechanism.json, "svd_truncation").

Per adapted matrix, Delta W = (alpha / r) B A is replaced by its top-k singular directions (k = 1, 2, 4, 8) or, as a
control, by k randomly chosen ones (seeded per k); k = 16 is the full adapter and the raw model is k = 0. Conditions
p000 and p025; clean and load test sets; answers with the canonical SDPA attention (as in the original evaluation).
Reports accuracy, signed error and S_beh (bootstrap 95% CI), plus the kept share of squared singular values.

Usage: python scripts/distractor_load/truncate_lora.py --model qwen2b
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
from genloss.mechanism import behaviour, lora_svd, predict, s_beh_boot, truncate_lora  # noqa: E402
from genloss.models import language_model_root, load_model_and_processor, model_device  # noqa: E402
from genloss.splits import load_split_file  # noqa: E402

KS = (1, 2, 4, 8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--limit", type=int, help="smoke test: first n test images, output under <out>/smoke")
    args = parser.parse_args()
    m = model_spec(args.model)
    out = RESULTS / m["model_tag"] / "svd_truncation"
    out = out / "smoke" if args.limit else out
    out.mkdir(parents=True, exist_ok=True)
    split = load_split_file(ROOT / CONTRACT["split"]["path"])
    data, lab = {}, {}
    for d in ("load", "clean"):
        data[d] = split_examples(load_counting_examples(ROOT / CONTRACT["data_root"] / d), split["test"])[: args.limit]
        meta = {json.loads(line)["id"]: json.loads(line) for line in open(ROOT / CONTRACT["data_root"] / d / "metadata.jsonl")}
        lab[d] = tuple(np.array([meta[e.sample_id][key] for e in data[d]], float if key != "target_color" else object)
                       for key in ("target_count", "distractor_count", "target_color"))

    model, processor = load_model_and_processor(m["model_id"], m["revision"])
    model.eval()
    ckpts = {c: torch.load(adapter_path(m["model_tag"], c), map_location="cpu") for c in ("p000", "p025")}
    cfg = ckpts["p000"]["lora_config"]
    scaling = cfg["alpha"] / cfg["rank"]
    inject_lora(language_model_root(model), LoRAConfig(rank=cfg["rank"], alpha=cfg["alpha"], dropout=cfg["dropout"],
                                                      target_modules=tuple(cfg["target_modules"])))
    model.to(model_device(model))

    spectra = []
    for cond, ck in ckpts.items():  # singular-value spectra of every adapted matrix
        st = ck["state_dict"]
        for name in [n for n in st if n.endswith(".lora_a")]:
            _, s, _ = lora_svd(st[name], st[name[:-len(".lora_a")] + ".lora_b"], scaling)
            spectra.append(dict(model=args.model, condition=cond, module=name[:-len(".lora_a")],
                                **{f"s{i + 1}": float(v) for i, v in enumerate(s)}))
    write_csv(out / "spectra.csv", spectra)

    rows, preds = [], []
    rng = np.random.default_rng(7)
    plan = [(c, 16, "full") for c in ckpts] + [(c, k, mode) for c in ckpts for mode in ("top", "random") for k in KS]
    plan.append(("raw", 0, "none"))
    for cond, k, mode in plan:
        if cond == "raw":
            state, share = {n: torch.zeros_like(v) for n, v in ckpts["p000"]["state_dict"].items()}, 0.0
        elif mode == "full":
            state, share = ckpts[cond]["state_dict"], 1.0
        else:
            state, share = truncate_lora(ckpts[cond]["state_dict"], scaling, k, mode, np.random.default_rng(100 + k))
        load_lora_state_dict(model, state)
        model.eval()
        for domain in ("load", "clean"):
            t, kk, colour = lab[domain]
            p = predict(model, processor, data[domain], args.batch_size)
            rec = dict(model=args.model, condition=cond, k=k, mode=mode, domain=domain, energy_kept=share,
                       **behaviour(p, t, kk, colour))
            if domain == "load":
                rec["S_beh_lo"], rec["S_beh_hi"] = s_beh_boot(p, t, kk, colour, rng)
            rows.append(rec)
            preds.extend(dict(condition=cond, k=k, mode=mode, domain=domain, id=e.sample_id, predicted=v)
                         for e, v in zip(data[domain], p))
            print({a: (round(b, 3) if isinstance(b, float) else b) for a, b in rec.items()}, flush=True)
            write_csv(out / "truncation.csv", rows)
            write_csv(out / "truncation_predictions.csv", preds)


if __name__ == "__main__":
    main()
