#!/usr/bin/env bash
# Repeat decoding on fresh prompts at a cap that permits more complete answers.
set -euo pipefail
graph=()
alignment=()
thresholds=runs/thresholds-k4.json
calibration=runs/calibration-k4/observations.jsonl
policies=(ar sd sd_delayed history margin margin_once margin_once_tuned drift ucb_profiled)
selected_k=4
width=4
if [[ -f runs/SUITE_FAST_DRAFT_DONE ]]; then
    graph=(--draft-graph 4096)
    thresholds=runs/thresholds-fast-draft.json
    calibration=runs/calibration-fast-draft/observations.jsonl
    policies+=(sd_eager)
    selected_k=$(python -c 'import json; print(json.load(open("runs/fast-draft-selected-width.json"))["selected"])')
fi
if [[ -s runs/test-alignment-live/summary.json ]]; then
    alignment=(--alignment runs/alignment-qwen3-8b-06b-16384.safetensors)
    thresholds=runs/thresholds-alignment.json
    width=$selected_k
    policies+=(alignment alignment_once)
fi
if [[ "$selected_k" != "$width" ]]; then
    policies+=(sd_selected)
fi
cost_ratio=$(python code/adaptive_summary.py draft-ratio --requests "$calibration")
python -u code/adaptive_horizon.py collect --target models/target --draft models/draft --data data \
    --out runs/long-first-token-calibration.jsonl --split calibration --per-task 5 --cap 2 --k "$width" \
    --anchors 1 --lags 0 "${graph[@]}"
python -u code/adaptive_study.py --target models/target --draft models/draft --data data \
    --out runs/long-route-calibration --stage full --split calibration --per-task 5 --cap 256 --k "$width" \
    --control-k "$width" --reps 2 --counterbalanced "${graph[@]}" --policies ar sd_delayed
python code/adaptive_summary.py fit-latch --features runs/long-first-token-calibration.jsonl \
    --requests runs/long-route-calibration/observations.jsonl --thresholds "$thresholds" \
    --out runs/thresholds-long-calibrated.json
python -u code/adaptive_study.py --target models/target --draft models/draft --data data \
    --out runs/confirmation-long --stage full --split confirmation --per-task 6 --cap 256 --k "$width" \
    --reps 2 --counterbalanced --thresholds runs/thresholds-long-calibrated.json \
    --draft-cost-ratio "$cost_ratio" --control-k "$selected_k" \
    "${graph[@]}" "${alignment[@]}" --policies "${policies[@]}"
python code/adaptive_summary.py requests --require-complete --requests runs/confirmation-long/observations.jsonl \
    > runs/confirmation-long/summary.json
