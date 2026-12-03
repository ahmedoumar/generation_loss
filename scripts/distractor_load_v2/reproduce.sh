#!/usr/bin/env bash
# Full v2 pipeline (contract: configs/finetuning/distractor_load_v2.json), in order. Every stage skips finished work,
# so the script can be rerun after an interruption. One 46 GB GPU; the three models can run as parallel workers
# (run_queue.py --models <one>), which is how the study was run.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/.venv/lib/python3.11/site-packages:$PWD/src:$PWD" HF_HOME="$PWD/.hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=python3.11
S=scripts/distractor_load_v2
MODELS=(qwen2b internvl1b qwen8b)

# 1. data, once (data seed 2026; confirmation set 7331), then the pixel-level audit
[ -f data/distractor_load_v2/run_manifest.json ] || $PY scripts/generate_distractor_load_v2_data.py
[ -f data/distractor_load_v2_confirm/run_manifest.json ] || $PY scripts/generate_distractor_load_v2_data.py \
  --output_root data/distractor_load_v2_confirm --split_file data/splits/distractor_load_v2_confirm_seed7331.json --seed 7331
$PY scripts/audit_distractor_load_v2.py
$PY scripts/audit_distractor_load_v2.py --root data/distractor_load_v2_confirm --split_file data/splits/distractor_load_v2_confirm_seed7331.json

# 2. GPU: raw states, training + states for every condition and seed, then RQ4 edits, swaps and SVD truncation
for m in "${MODELS[@]}"; do $PY $S/run_queue.py --models "$m" --phases raw train mech; done

# 3. head localisation: A on seed 42 (exploration), then per model B -> freeze -> release confirmation data -> C on
#    fresh images for both seeds (chain_heads.sh; selections are frozen per model, append-only), then the criteria
for m in "${MODELS[@]}"; do $PY $S/localise_swaps.py --model "$m" --stage A; done
$S/chain_heads.sh "${MODELS[@]}"
$PY $S/analyze_head_localisation.py confirm

# 4. CPU analyses, figures and the prediction scorecard
$PY $S/analyze_geometry.py 200 --jobs 6  # 32 workers exceeded the 50 GB container RAM limit (OOM kill)
$PY $S/analyze_lattice.py 200
$PY $S/analyze_fates.py 200
$PY $S/plot_dataset_examples.py
$PY $S/plot_figures.py
$PY $S/plot_mechanism.py
$PY $S/summarize_results.py
