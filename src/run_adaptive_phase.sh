#!/usr/bin/env bash
# Test whether the latest target state adds information to retained draft acceptance history.
set -euo pipefail
out=runs/test-phase-graph
profile=runs/phase-graph-profile.json
python code/adaptive_phase.py --calibration runs/width-policy-calibration-k8.jsonl --width 8 --out "$profile"
cost_ratio=$(python code/adaptive_summary.py draft-ratio --requests runs/calibration-fast-draft/observations.jsonl)
python -u code/adaptive_study.py --target models/target --draft models/draft --data data --draft-graph 4096 \
    --out "$out" --stage full --split confirmation --per-task 10 --cap 128 --k 8 --control-k 4 --delayed-k 8 --reps 2 \
    --counterbalanced --phase-profile "$profile" --thresholds runs/thresholds-alignment.json \
    --width-schedule runs/width-policy-schedule.json --defer-width-first \
    --alignment runs/alignment-qwen3-8b-06b-16384.safetensors \
    --draft-cost-ratio "$cost_ratio" \
    --policies ar sd sd_selected sd_delayed margin ucb_profiled phase_history phase_target phase_state \
    width_pooled width_margin width_alignment
python code/adaptive_summary.py requests --require-complete --requests "$out/observations.jsonl" > "$out/summary.json"
python code/adaptive_summary.py cohort --require-complete --requests "$out/observations.jsonl" \
    --modes ar sd sd_selected phase_history phase_target phase_state > "$out/joint.json"
