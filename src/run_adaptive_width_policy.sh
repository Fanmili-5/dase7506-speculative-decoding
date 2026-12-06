#!/usr/bin/env bash
# Test target-state width selection against profiled and fixed baselines.
set -euo pipefail
alignment=runs/alignment-qwen3-8b-06b-16384.safetensors
backend=()
short=4
long=8
profile=runs/calibration-fast-draft/observations.jsonl
prefix=runs/width-policy
out=runs/test-width-policy
case "${1:-graph}" in
    graph) backend=(--draft-graph 4096) ;;
    eager)
        short=2
        long=4
        profile=runs/calibration-k4/observations.jsonl
        prefix=runs/width-policy-eager
        out=runs/test-width-policy-eager
        ;;
    *) echo 'Expected a graph or eager drafter backend.' >&2; exit 2 ;;
esac
for width in "$short" "$long"; do
    python -u code/adaptive_horizon.py collect --target models/target --draft models/draft --data data \
        --out "$prefix-calibration-k$width.jsonl" --split calibration --per-task 5 --k "$width" \
        --cap 96 --anchors 8 24 48 --lags -1 0 8 16 "${backend[@]}" --alignment "$alignment"
done
python code/adaptive_width_policy.py --short "$prefix-calibration-k$short.jsonl" \
    --long "$prefix-calibration-k$long.jsonl" --short-k "$short" --long-k "$long" --out "$prefix-schedule.json"
cost_ratio=$(python code/adaptive_summary.py draft-ratio --requests "$profile")
python -u code/adaptive_study.py --target models/target --draft models/draft --data data "${backend[@]}" \
    --out "$out" --stage full --split test --per-task 10 --cap 128 --k "$long" --reps 2 --counterbalanced \
    --control-k "$short" --width-schedule "$prefix-schedule.json" --alignment "$alignment" \
    --draft-cost-ratio "$cost_ratio" --policies ar sd sd_selected width_pooled width_margin width_alignment ucb_profiled
python code/adaptive_summary.py requests --require-complete --requests "$out/observations.jsonl" > "$out/summary.json"
