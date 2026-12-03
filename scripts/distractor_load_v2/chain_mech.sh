#!/usr/bin/env bash
# Per model: wait until its training queue has finished (QUEUE_FINISHED in logs/supervisor.log), then run the mech phase
# (RQ4 edits, swaps, SVD) and head-localisation stage A (seed 42, exploration). Each step is resumable and retried, so a
# crash (e.g. CUDA OOM while other models still train) just reruns it. Log: logs/mech_<model>.log
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/.venv/lib/python3.11/site-packages:$PWD/src:$PWD" HF_HOME="$PWD/.hf_cache" HF_HUB_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=results/distractor_load_v2/logs
retry() { for i in 1 2 3 4 5 6; do "$@" && return 0; echo "$(date '+%F %T') FAILED attempt $i: $*"; sleep 300; done; return 1; }
chain() {
  m=$1
  until grep -q "^QUEUE_FINISHED $m" $L/supervisor.log 2>/dev/null; do sleep 120; done
  echo "$(date '+%F %T') training finished for $m; starting mech"
  retry python3.11 scripts/distractor_load_v2/run_queue.py --phases mech --models $m || return 1
  retry python3.11 scripts/distractor_load_v2/localise_swaps.py --model $m --stage A || return 1
  echo "MECH_CHAIN_FINISHED $m $(date '+%F %T')"
}
for m in ${MODELS:-internvl1b qwen2b qwen8b}; do chain $m >> $L/mech_$m.log 2>&1 & done
wait
