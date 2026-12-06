#!/usr/bin/env bash
# Keep the drafter and executor fixed while increasing the target to 14B.
set -euo pipefail
mkdir -p runs logs
nvidia-smi --query-gpu=timestamp,name,memory.used,clocks.sm,temperature.gpu,power.draw,utilization.gpu \
    --format=csv,noheader,nounits -lms 500 > runs/decode_gpu_target14.csv &
telemetry=$!
trap 'kill "$telemetry" 2>/dev/null || true' EXIT

study() {
    python -u code/adaptive_study.py --target models/target14 --draft models/draft --data data "$@"
}
reduce() {
    python code/adaptive_summary.py "$@"
}

study --stage smoke --out runs/smoke-target14 --cap 40 --k 4 --reps 1 --trace
reduce requests --requests runs/smoke-target14/observations.jsonl > runs/smoke-target14/summary.json
study --stage probe --out runs/probe-calibration-target14 --cap 96 --k 4 --horizon 16 --reps 2 \
    --per-task 5 --split calibration --anchors 8 24 48 --lags 0 8
reduce calibrate --probes runs/probe-calibration-target14/observations.jsonl --out runs/thresholds-target14.json
reduce probes --probes runs/probe-calibration-target14/observations.jsonl --thresholds runs/thresholds-target14.json \
    > runs/probe-calibration-target14/summary.json
study --stage full --out runs/test-target14 --cap 128 --k 4 --reps 2 --per-task 10 --split test \
    --thresholds runs/thresholds-target14.json \
    --policies ar sd history margin margin_once layer drift audit ucb random
reduce requests --requests runs/test-target14/observations.jsonl > runs/test-target14/summary.json
study --stage full --out runs/fixed-target14-k8 --cap 128 --k 8 --reps 2 --per-task 10 --split test \
    --policies ar sd
reduce requests --requests runs/fixed-target14-k8/observations.jsonl > runs/fixed-target14-k8/summary.json
printf '%s\n' 'larger target run finished' > runs/SUITE_TARGET14_DONE
