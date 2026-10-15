#!/usr/bin/env bash
# Run both fine-tuning arms for both model sizes on the 0-distractor dataset.
#
# Usage:
#   scripts/finetuning/run_counting_finetuning.sh
#
# Trainer hyperparameters are the script defaults; override them by invoking the
# individual trainers directly, since the two arms take different flags.
#
# Environment:
#   PYTHON_BIN  interpreter with the pinned requirements.lock stack
#   HF_CACHE_DIR HF_HOME holding both pinned model revisions
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-/workspace/Ahmed/vlm_difficulty_perception/.venv/bin/python}"
HF_CACHE_DIR="${HF_CACHE_DIR:-/workspace/cache/huggingface}"
DATA_DIR="${DATA_DIR:-data/color_count_0distractor_1800}"
SPLIT_FILE="${SPLIT_FILE:-data/splits/matched_counting_seed42.json}"
RESULT_ROOT="${RESULT_ROOT:-results/counting_bias/finetuning}"

export HF_HOME="$HF_CACHE_DIR"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH="src:."

for MODEL_ID in Qwen/Qwen3-VL-2B-Instruct Qwen/Qwen3-VL-8B-Instruct; do
  MODEL_TAG="${MODEL_ID##*/}"

  echo "=== [$(date -u +%H:%M:%S)] output-layer fine-tuning: $MODEL_TAG"
  "$PYTHON_BIN" scripts/finetuning/train_output_layer_counting.py \
    --model_id "$MODEL_ID" \
    --data_dir "$DATA_DIR" \
    --split_file "$SPLIT_FILE" \
    --output_dir "$RESULT_ROOT/output_layer/$MODEL_TAG" \
    --overwrite

  echo "=== [$(date -u +%H:%M:%S)] LoRA fine-tuning: $MODEL_TAG"
  "$PYTHON_BIN" scripts/finetuning/train_lora_counting.py \
    --model_id "$MODEL_ID" \
    --data_dir "$DATA_DIR" \
    --split_file "$SPLIT_FILE" \
    --output_dir "$RESULT_ROOT/lora/$MODEL_TAG" \
    --overwrite
done

echo "=== [$(date -u +%H:%M:%S)] done"
