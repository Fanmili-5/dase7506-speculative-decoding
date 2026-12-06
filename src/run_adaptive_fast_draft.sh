#!/usr/bin/env bash
# Compare routing under a lower-overhead draft backend with the same target engine.
set -euo pipefail
mkdir -p runs logs
nvidia-smi --query-gpu=timestamp,name,memory.used,clocks.sm,temperature.gpu,power.draw,utilization.gpu \
    --format=csv,noheader,nounits -lms 500 > runs/decode_gpu_fast_draft.csv &
telemetry=$!
trap 'kill "$telemetry" 2>/dev/null || true' EXIT

study() {
    python -u code/adaptive_study.py --target models/target --draft models/draft --data data --draft-graph 4096 "$@"
}
reduce() {
    python code/adaptive_summary.py "$@"
}

study --stage smoke --out runs/smoke-fast-draft --cap 40 --k 4 --reps 1 --trace
reduce requests --requests runs/smoke-fast-draft/observations.jsonl > runs/smoke-fast-draft/summary.json
study --stage full --out runs/fast-draft-cross-over --cap 96 --k 4 --reps 2 --per-task 5 --split calibration \
    --policies ar sd sd_eager
reduce requests --requests runs/fast-draft-cross-over/observations.jsonl > runs/fast-draft-cross-over/summary.json
width_runs=(runs/fast-draft-cross-over/observations.jsonl)
for k in 2 8 16; do
    directory="runs/fast-draft-calibration-k$k"
    study --stage full --out "$directory" --cap 96 --k "$k" --reps 2 --per-task 5 --split calibration \
        --policies ar sd
    reduce requests --requests "$directory/observations.jsonl" > "$directory/summary.json"
    width_runs+=("$directory/observations.jsonl")
done
selected_k=$(reduce choose-width --requests "${width_runs[@]}" --out runs/fast-draft-selected-width.json)
policies=(ar sd history margin margin_once layer drift audit ucb ucb_profiled random)
if [[ "$selected_k" != 4 ]]; then
    policies+=(sd_selected)
fi
study --stage full --out runs/calibration-fast-draft --cap 96 --k 4 --reps 2 --per-task 5 --split calibration \
    --policies ar sd history margin layer drift
reduce requests --requests runs/calibration-fast-draft/observations.jsonl > runs/calibration-fast-draft/summary.json
cost_ratio=$(reduce draft-ratio --requests runs/calibration-fast-draft/observations.jsonl)
printf '%s\n' "$cost_ratio" > runs/draft-cost-ratio-fast.txt
study --stage probe --out runs/probe-calibration-fast-draft --cap 96 --k 4 --horizon 16 --reps 2 \
    --per-task 5 --split calibration --anchors 8 24 48 --lags 0 8
reduce calibrate --probes runs/probe-calibration-fast-draft/observations.jsonl --out runs/thresholds-fast-draft.json
reduce probes --probes runs/probe-calibration-fast-draft/observations.jsonl \
    --thresholds runs/thresholds-fast-draft.json > runs/probe-calibration-fast-draft/summary.json
study --stage full --out runs/test-fast-draft --cap 128 --k 4 --reps 2 --per-task 10 --split test \
    --thresholds runs/thresholds-fast-draft.json --draft-cost-ratio "$cost_ratio" --control-k "$selected_k" \
    --policies "${policies[@]}"
reduce requests --requests runs/test-fast-draft/observations.jsonl > runs/test-fast-draft/summary.json
printf '%s\n' 'fast draft run finished' > runs/SUITE_FAST_DRAFT_DONE
