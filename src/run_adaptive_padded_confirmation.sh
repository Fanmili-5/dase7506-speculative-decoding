#!/usr/bin/env bash
# Compare adaptive policies with both fixed-shape and ordinary greedy references.
set -euo pipefail
alignment=runs/alignment-qwen3-8b-06b-16384.safetensors
for width in 2 4; do
    python -u code/adaptive_horizon.py collect --target models/target --draft models/draft --data data \
        --out "runs/padded-width-calibration-k$width.jsonl" --split calibration --per-task 5 --k "$width" \
        --cap 96 --anchors 8 24 48 --lags -1 0 8 16 --verify-width 7 --alignment "$alignment"
done
profile=runs/padded-width-profile.json
python code/adaptive_width_policy.py --short runs/padded-width-calibration-k2.jsonl \
    --long runs/padded-width-calibration-k4.jsonl --short-k 2 --long-k 4 --out "$profile"
out=runs/confirm-padded-k4
python -u code/adaptive_study.py --target models/target --draft models/draft --data data \
    --out "$out" --stage full --split confirmation --per-task 8 --cap 192 --k 4 --control-k 2 --delayed-k 4 \
    --verify-width 7 --reps 2 --counterbalanced --width-schedule "$profile" --alignment "$alignment" \
    --thresholds runs/thresholds-k4.json --policies ar_unpadded ar sd sd_selected sd_delayed margin layer \
    width_pooled width_margin width_alignment
python code/adaptive_summary.py requests --require-complete --requests "$out/observations.jsonl" > "$out/summary.json"
python code/adaptive_summary.py cohort --require-complete --requests "$out/observations.jsonl" \
    --modes ar sd sd_selected margin layer width_pooled width_margin width_alignment > "$out/joint-padded.json"
python code/adaptive_summary.py cohort --require-complete --requests "$out/observations.jsonl" \
    --modes ar_unpadded ar sd sd_selected margin layer width_pooled width_margin width_alignment > "$out/joint-ordinary.json"
