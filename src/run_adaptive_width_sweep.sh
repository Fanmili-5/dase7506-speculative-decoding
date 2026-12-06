#!/usr/bin/env bash
# Repeat fixed-width controls and screen K=8 policies on the original split.
set -euo pipefail
mkdir -p runs logs
nvidia-smi --query-gpu=timestamp,name,memory.used,clocks.sm,temperature.gpu,power.draw,utilization.gpu \
    --format=csv,noheader,nounits -lms 500 > runs/decode_gpu_width.csv &
telemetry=$!
trap 'kill "$telemetry" 2>/dev/null || true' EXIT

study() {
    python -u code/adaptive_study.py --target models/target --draft models/draft --data data "$@"
}
reduce() {
    python code/adaptive_summary.py "$@"
}

if [[ -f code/adaptive_graph_draft.py && ! -f runs/DRAFT_GRAPH_PRECHECK ]]; then
    if study --stage smoke --out runs/smoke-fast-precheck --cap 12 --k 4 --reps 1 \
             --draft-graph 4096 --policies ar sd > logs/gpu-fast-precheck.log 2>&1; then
        printf '%s\n' 'passed' > runs/DRAFT_GRAPH_PRECHECK
    else
        printf '%s\n' 'failed; inspect logs/gpu-fast-precheck.log' > runs/DRAFT_GRAPH_PRECHECK
    fi
fi

for width in 2 8 16; do
    study --stage full --out "runs/fixed-calibration-k$width" --split calibration --per-task 5 \
        --cap 96 --k "$width" --reps 2 --policies ar sd
    reduce requests --requests "runs/fixed-calibration-k$width/observations.jsonl" \
        > "runs/fixed-calibration-k$width/summary.json"
done
study --stage probe --out runs/probe-calibration-k8 --cap 96 --k 8 --horizon 16 --reps 2 \
    --per-task 5 --split calibration --anchors 8 24 48 --lags 0 8
reduce calibrate --probes runs/probe-calibration-k8/observations.jsonl --out runs/thresholds-k8.json
reduce probes --probes runs/probe-calibration-k8/observations.jsonl --thresholds runs/thresholds-k8.json \
    > runs/probe-calibration-k8/summary.json
study --stage full --out runs/test-k8 --cap 128 --k 8 --reps 2 --per-task 10 --split test \
    --thresholds runs/thresholds-k8.json
reduce requests --requests runs/test-k8/observations.jsonl > runs/test-k8/summary.json
study --stage probe --out runs/probe-test-k8 --cap 96 --k 8 --horizon 16 --reps 2 \
    --per-task 8 --split test --anchors 8 24 48 --lags 0 8
reduce probes --probes runs/probe-test-k8/observations.jsonl --thresholds runs/thresholds-k8.json \
    > runs/probe-test-k8/summary.json
printf '%s\n' 'width sweep finished' > runs/SUITE_WIDTH_DONE
