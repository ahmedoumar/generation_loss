#!/usr/bin/env bash
# Full distractor-load pipeline, in order. Every stage skips work whose outputs already exist (data generation and
# training refuse to overwrite), so the script can be rerun after an interruption. GPU stages: training, state
# collection, interventions (one 46 GB GPU holds both models). CPU stages: analyses and figures.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/.venv/lib/python3.11/site-packages:$PWD/src:$PWD" HF_HOME="$PWD/.hf_cache" HF_HUB_OFFLINE=1
PY=python3.11
MODELS=(qwen2b internvl1b)
S=scripts/distractor_load

[ -f data/distractor_load_v1/run_manifest.json ] || $PY scripts/generate_distractor_load_data.py
# post-hoc low doses 2/5/10% (configs/finetuning/distractor_load_v1_dose_extension.json), nested in the 25% mixture
[ -d data/distractor_load_v1/mix_p010 ] || $PY $S/make_low_dose_mixtures.py

for m in "${MODELS[@]}"; do $PY $S/run_dose_training.py --model "$m"; done      # 4 locked + 3 low doses, skips finished runs
for m in "${MODELS[@]}"; do
  $PY $S/collect_states.py --model "$m"                                          # raw must precede the adapters
  $PY $S/collect_states.py --model "$m" --conditions p002 p005 p010              # post-hoc low doses
  for o in image_first question_first sandwich; do $PY $S/collect_states.py --model "$m" --order "$o"; done
done
# interventions rewrite load.csv after every edit, so an interrupted run leaves a partial file: delete it to redo
for m in "${MODELS[@]}"; do
  [ -f "results/distractor_load_v1/$($PY -c "import sys; sys.path.insert(0, 'src'); from genloss.distractor_load import model_spec; print(model_spec('$m')['model_tag'])")/interventions/load.csv" ] \
    || $PY $S/intervene.py --model "$m"
done

$PY $S/analyze_dose_geometry.py 200      # rewrites geometry_layers.csv / behaviour.csv with the locked conditions
$PY $S/analyze_low_dose.py 200           # then appends the low doses (own random stream; raw rows checked identical)
$PY $S/analyze_lattice.py 200
$PY $S/analyze_prompt_order.py 200
$PY $S/plot_figures.py
$PY $S/plot_dataset_examples.py

# Mechanism follow-ups (configs/finetuning/distractor_load_v1_mechanism.json). GPU stages first; an interrupted swap or
# truncation run leaves a partial CSV: delete the model's swaps/ or svd_truncation/ folder to redo it.
tag() { $PY -c "import sys; sys.path.insert(0, 'src'); from genloss.distractor_load import model_spec; print(model_spec('$1')['model_tag'])"; }
for m in "${MODELS[@]}"; do
  R="results/distractor_load_v1/$(tag "$m")"
  [ -f "$R/swaps/swaps.csv" ] || $PY $S/swap_mechanism.py --model "$m"
  [ -f "$R/svd_truncation/truncation.csv" ] || $PY $S/truncate_lora.py --model "$m"
done
$PY $S/analyze_fates.py 200

# Head localisation inside the middle window (configs/finetuning/distractor_load_v1_head_localisation.json). Each stage
# resumes from its saved answers. freeze and confirm-data refuse to overwrite: the confirmation images are generated
# only after selection.json is frozen.
H=results/distractor_load_v1/analysis/head_localisation
for m in "${MODELS[@]}"; do $PY $S/localise_swaps.py --model "$m" --stage A; done
[ -f "$H/blocks.json" ] || $PY $S/analyze_head_localisation.py blocks
for m in "${MODELS[@]}"; do $PY $S/localise_swaps.py --model "$m" --stage B; done
[ -f "$H/selection.json" ] || $PY $S/analyze_head_localisation.py freeze
[ -f "$H/confirm_data.json" ] || $PY $S/analyze_head_localisation.py confirm-data
for m in "${MODELS[@]}"; do $PY $S/localise_swaps.py --model "$m" --stage C; done
$PY $S/analyze_head_localisation.py confirm
$PY $S/plot_mechanism.py
