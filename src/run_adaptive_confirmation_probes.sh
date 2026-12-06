#!/usr/bin/env bash
# Measure one-round decisions at multiple positions on fresh continuations.
set -euo pipefail
alignment=runs/alignment-qwen3-8b-06b-16384.safetensors
graph_width=$(python -c 'import json; print(json.load(open("runs/fast-draft-selected-width.json"))["selected"])')
eager_width=$(python code/adaptive_summary.py choose-width --requests runs/calibration-k4/observations.jsonl \
              runs/fixed-calibration-k{2,8,16}/observations.jsonl --out runs/eager-selected-width.json)

for backend in eager graph; do
    options=()
    width=$eager_width
    if [[ "$backend" == graph ]]; then
        options=(--draft-graph 4096)
        width=$graph_width
    fi
    common=(--target models/target --draft models/draft --data data --stage probe --probe-action single
            --cap 128 --k "$width" --horizon 16 --reps 2 --lags 0 --alignment "$alignment" "${options[@]}")
    calibration="runs/local-confirm-cal-$backend"
    testing="runs/local-confirm-test-$backend"
    cutoffs="runs/local-confirm-thresholds-$backend.json"
    python -u code/adaptive_study.py "${common[@]}" --split calibration --per-task 5 \
        --anchors 8 24 48 --out "$calibration"
    python code/adaptive_summary.py calibrate --probes "$calibration/observations.jsonl" --criterion saving \
        --out "$cutoffs"
    python -u code/adaptive_study.py "${common[@]}" --split confirmation --per-task 10 \
        --anchors 4 12 20 28 36 48 64 88 --out "$testing"
    python code/adaptive_summary.py probes --probes "$testing/observations.jsonl" --thresholds "$cutoffs" \
        > "$testing/summary.json"
done

out=runs/feature-overhead
python -u code/adaptive_study.py --target models/target --draft models/draft --data data \
    --stage full --split calibration --per-task 5 --cap 128 --k "$graph_width" --reps 2 --counterbalanced \
    --draft-graph 4096 --alignment "$alignment" --out "$out" --policies ar ar_features sd sd_features
python code/adaptive_summary.py cohort --require-complete --requests "$out/observations.jsonl" \
    --modes ar ar_features > "$out/target-overhead.json"
python code/adaptive_summary.py cohort --require-complete --requests "$out/observations.jsonl" \
    --modes sd sd_features > "$out/speculation-overhead.json"
