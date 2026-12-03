#!/usr/bin/env python3
"""GPU queue for the v2 study: everything that needs a GPU, in order, resumable.

  phase raw     raw-model states for every model
  phase train   for seed in seeds, for model in models, for condition: train the adapter, then collect its states
                (seed 42 for all models first, so a complete first replicate exists as early as possible)
  phase mech    RQ4 edits, swaps and SVD truncation for every model and seed (needs the adapters)
Finished work is skipped at every step (summary.json / *_predictions.csv / output CSVs), so the queue can be killed
and restarted. Head localisation is run separately (it has frozen-selection steps between its stages).

Usage: python scripts/distractor_load_v2/run_queue.py [--phases raw train mech] [--models ...] [--seeds ...]
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from genloss.distractor_load_v2 import DOSES, MODELS, RESULTS, ROOT, SEEDS, model_spec, states_dir  # noqa: E402

S = ROOT / "scripts/distractor_load_v2"
ENV = dict(os.environ, HF_HOME=str(ROOT / ".hf_cache"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
           PYTHONPATH=f"{ROOT / '.venv/lib/python3.11/site-packages'}:{ROOT / 'src'}:{ROOT}")


def sh(*args, attempts=4):
    """Run one step; retry after a pause if it fails (e.g. a transient CUDA OOM while other workers share the GPU).
    Every step skips or overwrites its own partial output, so a retry is safe."""
    for attempt in range(1, attempts + 1):
        t0 = time.time()
        print(time.strftime("%Y-%m-%d %H:%M:%S"), "RUN", " ".join(map(str, args)), f"(attempt {attempt})", flush=True)
        if subprocess.run([sys.executable, *map(str, args)], env=ENV, cwd=ROOT).returncode == 0:
            print(time.strftime("%Y-%m-%d %H:%M:%S"), f"DONE ({(time.time() - t0) / 60:.1f} min)", flush=True)
            return
        print(time.strftime("%Y-%m-%d %H:%M:%S"), "FAILED; retrying in 3 min", flush=True)
        time.sleep(180)
    raise RuntimeError(f"step failed {attempts} times: {args}")


def states_done(tag, cond, seed):
    return all((states_dir(tag, cond, seed) / f"{d}_predictions.csv").exists() for d in ("d0", "d1", "d2", "fixed_total"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phases", nargs="+", default=["raw", "train", "mech"])
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--conditions", nargs="+", default=DOSES)
    args = ap.parse_args()
    if "raw" in args.phases:
        for m in args.models:
            if not states_done(model_spec(m)["model_tag"], "raw", None):
                sh(S / "collect_states.py", "--model", m, "--conditions", "raw")
    if "train" in args.phases:
        for seed in args.seeds:
            for m in args.models:
                tag = model_spec(m)["model_tag"]
                for cond in args.conditions:
                    sh(S / "run_training.py", "--model", m, "--seeds", seed, "--conditions", cond)
                    if not states_done(tag, cond, seed):
                        sh(S / "collect_states.py", "--model", m, "--seed", seed, "--conditions", cond)
    if "mech" in args.phases:
        for seed in args.seeds:
            for m in args.models:
                tag = model_spec(m)["model_tag"]
                if not (RESULTS / tag / f"interventions/seed_{seed}/complete.json").exists():
                    sh(S / "intervene.py", "--model", m, "--seed", seed)
                if not (RESULTS / tag / f"swaps/seed_{seed}/complete.json").exists():
                    sh(S / "swap_mechanism.py", "--model", m, "--seed", seed)
                if not (RESULTS / tag / f"svd_truncation/seed_{seed}/complete.json").exists():
                    sh(S / "truncate_lora.py", "--model", m, "--seed", seed)


if __name__ == "__main__":
    main()
