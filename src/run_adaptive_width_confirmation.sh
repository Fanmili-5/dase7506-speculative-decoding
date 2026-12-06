#!/usr/bin/env bash
# Promote width policies only after joint-exact and overall elapsed-time checks.
set -euo pipefail
for backend in eager graph; do
    device_options=()
    width=4
    short=2
    fixed=sd_selected
    screen=runs/test-width-policy-eager
    schedule=runs/width-policy-eager-schedule.json
    if [[ "$backend" == graph ]]; then
        device_options=(--draft-graph 4096)
        width=8
        short=4
        fixed=sd
        screen=runs/test-width-policy
        schedule=runs/width-policy-schedule.json
    fi
    selection="runs/width-screen-$backend.json"
    policy=$(PYTHONPATH="code${PYTHONPATH:+:$PYTHONPATH}" python - "$screen" "$fixed" "$selection" <<'PY'
from argparse import Namespace
import json
from pathlib import Path
import sys

from adaptive_summary import summarize_cohort

directory, fixed, output = sys.argv[1:]
observations = Path(directory) / "observations.jsonl"


def cohort(*modes):
    return summarize_cohort(Namespace(modes=modes, requests=observations, require_complete=True))["all"]


scores = {}
for mode in ("width_pooled", "width_margin", "width_alignment"):
    shared = cohort(fixed, "ar", mode)
    result = shared["policies"][mode]
    over_target = cohort("ar", fixed, mode)["policies"][mode]["wall_speedup_joint_exact"]
    over_pooled = None
    if mode != "width_pooled":
        over_pooled = cohort("width_pooled", "ar", mode)["policies"][mode]["wall_speedup_joint_exact"]
    eligible = (shared["joint_exact_runs"] >= 15 and result["wall_speedup_all"] >= 1.02
                and result["wall_speedup_joint_exact"] >= 1.02 and over_target >= 1.01
                and (mode == "width_pooled" or (over_pooled is not None and over_pooled >= 1.01)))
    scores[mode] = {"joint_exact_runs": shared["joint_exact_runs"],
                    "all_vs_tuned_fixed": result["wall_speedup_all"],
                    "joint_exact_vs_tuned_fixed": result["wall_speedup_joint_exact"],
                    "joint_exact_vs_target": over_target, "joint_exact_vs_pooled": over_pooled,
                    "eligible": eligible}
winners = [mode for mode, result in scores.items() if result["eligible"]]
chosen = max(winners, key=lambda mode: scores[mode]["joint_exact_vs_tuned_fixed"]) if winners else None
Path(output).write_text(json.dumps({"tuned_fixed": fixed, "tested": scores, "selected": chosen,
                                    "qualified": winners}, indent=2) + "\n")
print(chosen or "")
PY
)
    if [[ -z "$policy" ]]; then
        continue
    fi
    out="runs/confirm-width-$backend"
    methods=(ar sd sd_selected width_pooled)
    read -r -a candidates <<< "$(python -c 'import json, sys; print(*json.load(open(sys.argv[1]))["qualified"])' "$selection")"
    for candidate in "${candidates[@]}"; do
        if [[ "$candidate" != width_pooled ]]; then
            methods+=("$candidate")
        fi
    done
    python -u code/adaptive_study.py --target models/target --draft models/draft --data data \
        --out "$out" --stage full --split confirmation --per-task 10 --cap 256 --k "$width" --reps 2 \
        --control-k "$short" --width-schedule "$schedule" --counterbalanced "${device_options[@]}" \
        --alignment runs/alignment-qwen3-8b-06b-16384.safetensors --policies "${methods[@]}"
    python code/adaptive_summary.py requests --require-complete --requests "$out/observations.jsonl" > "$out/summary.json"
done
