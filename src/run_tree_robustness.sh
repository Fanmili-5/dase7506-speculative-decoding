#!/usr/bin/env bash
# Time the live cache-only control and test the same selector under sampling.
set -euo pipefail

prompts=${1:?pass the frozen follow-up test.jsonl}
output=${2:-runs/tree-robustness}
python_exec=${PYTHON_EXEC:-python}
mkdir -p "$output"

"$python_exec" - "$prompts" "$output/sampling-prompts.jsonl" <<'PY'
from collections import Counter
import json
from pathlib import Path
import sys

lines = Path(sys.argv[1]).read_text().splitlines(keepends=True)
counts = Counter()
selected = []
for line in lines:
    task = json.loads(line)["task"]
    if counts[task] < 15:
        selected.append(line)
    counts[task] += 1
if counts != dict.fromkeys(("mbpp", "svamp", "dialogsum", "squad"), 30):
    raise ValueError("expected 30 frozen follow-up prompts per task")
Path(sys.argv[2]).write_text("".join(selected))
PY

for condition in greedy sampling; do
    for size in 8b 14b; do
        model=models/target
        if [[ "$size" == 14b ]]; then model=models/target14; fi
        result="$output/$condition-$size"
        route="results/adaptive-tree/tree-profile-$size/route.json"
        if [[ "$condition" == greedy ]]; then
            baseline=(cache_lag_scored cache_lag)
            flags=(--prompts-jsonl "$prompts" --policies drafter "${baseline[@]}")
        else
            baseline=(ar fixed4 wide cache_lag)
            flags=(--prompts-jsonl "$output/sampling-prompts.jsonl" --temperature 0.7 \
                   --policies drafter "${baseline[@]}")
        fi
        printf 'Starting %s %s at %s\n' "$condition" "$size" "$(date -Is)"
        if [[ ! -s "$result/DONE" ]]; then
            "$python_exec" -u src/adaptive_tree_study.py --target "$model" --route "$route" \
                --cap 192 --reps 2 --out "$result" "${flags[@]}"
        fi
        "$python_exec" src/adaptive_tree_summary.py "$result/observations.jsonl" \
            --baselines "${baseline[@]}" --out "$result/summary.json"
        printf 'Completed %s %s at %s\n' "$condition" "$size" "$(date -Is)"
    done
done
