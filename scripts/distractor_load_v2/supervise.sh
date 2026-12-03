#!/usr/bin/env bash
# Keep one run_queue worker alive per model until its queue finishes (exit 0). A worker that dies (e.g. CUDA OOM while
# sharing the GPU) is restarted after 3 minutes; it skips everything already finished. Log: logs/supervisor.log
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/.venv/lib/python3.11/site-packages:$PWD/src:$PWD"
PHASES=${PHASES:-"raw train"}
declare -A finished
while true; do
  all=1
  for m in qwen2b internvl1b qwen8b; do
    [ "${finished[$m]}" = 1 ] && continue
    all=0
    if ! pgrep -f "run_queue.py .*--models $m" >/dev/null; then
      if grep -q "^QUEUE_FINISHED $m" results/distractor_load_v2/logs/supervisor.log 2>/dev/null; then finished[$m]=1; continue; fi
      echo "$(date '+%F %T') restarting $m" >> results/distractor_load_v2/logs/supervisor.log
      ( python3.11 scripts/distractor_load_v2/run_queue.py --phases $PHASES --models $m >> results/distractor_load_v2/logs/queue_$m.log 2>&1 \
        && echo "QUEUE_FINISHED $m $(date '+%F %T')" >> results/distractor_load_v2/logs/supervisor.log ) &
      sleep 5
    fi
  done
  [ $all = 1 ] && break
  sleep 180
done
