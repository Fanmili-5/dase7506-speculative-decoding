#!/usr/bin/env bash
# Run in a directory with code/, models/{target,draft}/, data/, and a CUDA PyTorch environment.
set -euo pipefail
mkdir -p runs logs
if [[ ! -e runs/decode_gpu.csv ]]; then
    nvidia-smi --query-gpu=timestamp,name,memory.used,clocks.sm,temperature.gpu,power.draw,utilization.gpu \
        --format=csv,noheader,nounits -lms 500 > runs/decode_gpu.csv &
    telemetry=$!
    trap 'kill "$telemetry" 2>/dev/null || true' EXIT
fi
study() {
    python -u code/adaptive_study.py --target models/target --draft models/draft --data data "$@"
}
reduce() {
    python code/adaptive_summary.py "$@"
}
study --stage smoke --out runs/smoke-k4 --cap 40 --k 4 --reps 1 --trace
reduce requests --requests runs/smoke-k4/observations.jsonl > runs/smoke-k4/summary.json
study --stage full --out runs/calibration-k4 --cap 96 --k 4 --reps 2 --per-task 5 --split calibration
reduce requests --requests runs/calibration-k4/observations.jsonl > runs/calibration-k4/summary.json
study --stage probe --out runs/probe-calibration-k4 --cap 96 --k 4 --horizon 16 --reps 2 \
    --per-task 5 --split calibration --anchors 8 24 48 --lags 0 8
reduce calibrate --probes runs/probe-calibration-k4/observations.jsonl --out runs/thresholds-k4.json
reduce probes --probes runs/probe-calibration-k4/observations.jsonl --thresholds runs/thresholds-k4.json \
    > runs/probe-calibration-k4/summary.json
study --stage full --out runs/test-k4 --cap 128 --k 4 --reps 2 --per-task 10 --split test \
    --thresholds runs/thresholds-k4.json
reduce requests --requests runs/test-k4/observations.jsonl > runs/test-k4/summary.json
study --stage probe --out runs/probe-test-k4 --cap 96 --k 4 --horizon 16 --reps 2 \
    --per-task 8 --split test --anchors 8 24 48 --lags 0 8
reduce probes --probes runs/probe-test-k4/observations.jsonl --thresholds runs/thresholds-k4.json \
    > runs/probe-test-k4/summary.json
printf '%s\n' 'k4 suite finished' > runs/SUITE_K4_DONE
if [[ -f code/adaptive_horizon.py ]]; then
    for split in calibration test; do
        python -u code/adaptive_horizon.py collect --target models/target --draft models/draft \
            --data data --out "runs/horizon-$split.jsonl" --split "$split" --k 4 --per-task 3
    done
    python code/adaptive_horizon.py reduce --calibration runs/horizon-calibration.jsonl \
        --test runs/horizon-test.jsonl --out runs/horizon-summary.json --k 4
    printf '%s\n' 'horizon audit finished' > runs/HORIZON_DONE
    if python -c 'import json; d=json.load(open("runs/horizon-summary.json")); s=d["estimates"]["16"]["lookahead_over_greedy"]; raise SystemExit(not (s is not None and s >= 1.02))'; then
        python code/adaptive_horizon.py plan --calibration runs/horizon-calibration.jsonl \
            --out runs/lookup-plan-k4.json --k 4 --horizon 16 --feature layer
        study --stage full --out runs/planned-test-k4 --cap 128 --k 4 --reps 2 --per-task 6 --split test \
            --schedule runs/lookup-plan-k4.json --thresholds runs/thresholds-k4.json \
            --policies ar sd margin state_greedy state_plan
        reduce requests --requests runs/planned-test-k4/observations.jsonl > runs/planned-test-k4/summary.json
    else
        printf '%s\n' 'modeled advantage below 2 percent; live planner not promoted' > runs/PLAN_SCREENED_OUT
    fi
fi
