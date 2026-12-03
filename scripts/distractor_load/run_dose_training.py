#!/usr/bin/env python3
"""Train the four training-dose LoRA adapters for one model under the locked distractor-load contract.

Each dose trains on its mixture's train split, selects the epoch on its own mixture's validation split, and is
evaluated once on the clean, load and fixed-total test sets. Runs sequentially; completed runs are skipped.

Usage: python scripts/distractor_load/run_dose_training.py --model qwen2b [--doses p000 p100]
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "configs/finetuning/distractor_load_v1.json"
EXTENSION = ROOT / "configs/finetuning/distractor_load_v1_dose_extension.json"  # post-hoc low doses, same recipe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--doses", nargs="+")
    args = parser.parse_args()
    c = json.loads(CONTRACT.read_text())
    c["training_doses"] = {**c["training_doses"], **json.loads(EXTENSION.read_text())["training_doses"]}
    m = next(x for x in c["models"] if x["key"] == args.model)
    r = c["lora_recipe"]
    data = ROOT / c["data_root"]
    env = dict(os.environ, HF_HOME=str(ROOT / ".hf_cache"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    for dose in args.doses or list(c["training_doses"]):
        mix = c["training_doses"][dose]
        out = ROOT / "results/distractor_load_v1" / m["model_tag"] / "lora" / dose / f"seed_{c['training_seed']}"
        if (out / "summary.json").is_file():
            print(f"skip {out} (complete)", flush=True)
            continue
        cmd = [sys.executable, str(ROOT / "scripts/finetuning/train_lora_counting.py"),
               "--model_id", m["model_id"], "--model_revision", m["revision"],
               "--data_dir", str(data / mix), "--split_file", str(ROOT / c["split"]["path"]),
               "--output_dir", str(out), "--source_domain", mix,
               "--eval_domain", f"{mix}={data / mix}",
               *[x for name, d in c["test_domains"].items() for x in ("--eval_domain", f"{name}={data / d}")],
               "--protocol_file", str(CONTRACT), "--canonical_method", f"full_r{r['rank']}",
               "--seed", str(c["training_seed"]), "--epochs", str(r["epochs"]), "--batch_size", str(r["batch_size"]),
               "--grad_accum_steps", str(r["gradient_accumulation_steps"]),
               "--eval_batch_size", str(r["evaluation_batch_size"]), "--learning_rate", str(r["learning_rate"]),
               "--weight_decay", str(r["weight_decay"]), "--warmup_frac", str(r["warmup_fraction"]),
               "--max_grad_norm", str(r["maximum_gradient_norm"]), "--lora_rank", str(r["rank"]),
               "--lora_alpha", str(r["alpha"]), "--lora_dropout", str(r["dropout"]), "--lora_scope", r["scope"],
               "--overwrite"]
        print("RUN", m["key"], dose, flush=True)
        subprocess.run(cmd, check=True, env=env, cwd=ROOT)
        print("DONE", m["key"], dose, flush=True)


if __name__ == "__main__":
    main()
