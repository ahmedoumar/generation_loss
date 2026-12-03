#!/usr/bin/env python3
"""Train the v2 full-LoRA adapters (contract: configs/finetuning/distractor_load_v2.json) for one model.

Each condition trains on its mixture's 1,080 train images, selects the epoch on the same mixture's 500 val images, and
saves the selected adapter. The trainer's own test pass covers only the mixture's test split; the canonical test
predictions on d0 / d1 / d2 / fixed_total are written by collect_states.py. Runs sequentially; completed runs
(summary.json present) are skipped, so the script can be rerun after an interruption.

Usage: python scripts/distractor_load_v2/run_training.py --model qwen2b [--seeds 42] [--conditions p000 d1_p025]
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from genloss.distractor_load_v2 import ANSWER_MAX, ANSWER_MIN, CONTRACT, CONTRACT_PATH, DATA, DOSES, ROOT, SEEDS, SPLIT_PATH, lora_dir, model_spec  # noqa: E402


def train_one(model_key: str, cond: str, seed: int) -> bool:
    """Train one adapter unless it exists; returns True if a run happened."""
    m = model_spec(model_key)
    r = CONTRACT["lora_recipe"]
    mix = CONTRACT["training_doses"][cond]
    out = lora_dir(m["model_tag"], cond, seed)
    if (out / "summary.json").is_file():
        print(f"skip {out} (complete)", flush=True)
        return False
    env = dict(os.environ, HF_HOME=str(ROOT / ".hf_cache"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTHONUNBUFFERED="1")
    cmd = [sys.executable, str(ROOT / "scripts/finetuning/train_lora_counting.py"),
           "--model_id", m["model_id"], "--model_revision", m["revision"],
           "--data_dir", str(DATA / mix), "--split_file", str(SPLIT_PATH),
           "--output_dir", str(out), "--source_domain", mix,
           "--protocol_file", str(CONTRACT_PATH), "--canonical_method", f"full_r{r['rank']}",
           "--seed", str(seed), "--epochs", str(r["epochs"]), "--batch_size", str(r["batch_size"]),
           "--grad_accum_steps", str(r["gradient_accumulation_steps"]),
           "--eval_batch_size", str(r["evaluation_batch_size"]), "--learning_rate", str(r["learning_rate"]),
           "--weight_decay", str(r["weight_decay"]), "--warmup_frac", str(r["warmup_fraction"]),
           "--max_grad_norm", str(r["maximum_gradient_norm"]), "--lora_rank", str(r["rank"]),
           "--lora_alpha", str(r["alpha"]), "--lora_dropout", str(r["dropout"]), "--lora_scope", r["scope"],
           "--answer_min", str(ANSWER_MIN), "--answer_max", str(ANSWER_MAX),
           "--overwrite"]
    print("RUN", model_key, cond, seed, flush=True)
    subprocess.run(cmd, check=True, env=env, cwd=ROOT)
    print("DONE", model_key, cond, seed, flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--conditions", nargs="+", default=DOSES)
    args = parser.parse_args()
    for seed in args.seeds:
        for cond in args.conditions:
            train_one(args.model, cond, seed)


if __name__ == "__main__":
    main()
