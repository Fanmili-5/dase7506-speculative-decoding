#!/usr/bin/env bash
# Reproduce the dataset-disjoint held-out timing experiment for one target.
set -euo pipefail

size=${1:?pass 8b or 14b}
cohorts=${2:?pass the directory created by prepare_tree_transfer.py}
root=${3:-runs/tree-transfer}
python_exec=${PYTHON_EXEC:-python}
case "$size" in
    8b) model=models/target ;;
    14b) model=models/target14 ;;
    *) exit 2 ;;
esac

mkdir -p "$root"
nvidia-smi --query-gpu=timestamp,name,memory.used,clocks.sm,temperature.gpu,power.draw,utilization.gpu \
    --format=csv,noheader,nounits -lms 1000 > "$root/telemetry-$size.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT

pilot="$root/calibration-$size"
test="$root/test-$size"
profile=results/adaptive-tree/tree-profile-$size/route.json
study=( "$python_exec" -u src/adaptive_tree_study.py --target "$model" --cap 192 --reps 2 )

if [[ ! -s "$pilot/DONE" ]]; then
    "${study[@]}" --prompts-jsonl "$cohorts/calibration.jsonl" --out "$pilot" \
        --policies fixed2 fixed4 fixed6 fixed8
fi
chosen=$("$python_exec" - "$pilot/observations.jsonl" <<'PY'
from collections import defaultdict
import json
import sys

totals = defaultdict(lambda: [0, 0.0])
with open(sys.argv[1]) as inputs:
    for line in inputs:
        row = json.loads(line)
        aggregate = totals[row["policy"]]
        aggregate[0] += row["n"]
        aggregate[1] += row["wall_s"]
if len(totals) != 4 or any(tokens <= 0 or seconds <= 0 for tokens, seconds in totals.values()):
    raise ValueError("incomplete native width calibration")
print(max(totals, key=lambda policy: totals[policy][0] / totals[policy][1]))
PY
)
printf '%s\n' "$chosen" > "$root/native-width-$size.txt"

if [[ ! -s "$test/DONE" ]]; then
    "${study[@]}" --prompts-jsonl "$cohorts/test.jsonl" --out "$test" --route "$profile" \
        --policies ar "$chosen" chain6 chain6_skip feedback_shape feedback wide target drafter confidence_chain
fi
"$python_exec" src/analyze_tree_transfer.py "$test/observations.jsonl" --native "$chosen" \
    --out "$test/summary.json"
