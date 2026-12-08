#!/usr/bin/env bash
# Compare the frozen greedy selector on prompts requesting longer answers.
set -euo pipefail

prompts=${1:?pass the prepared IFEval long-answer prompts}
output=${2:-runs/tree-robustness}
python_exec=${PYTHON_EXEC:-python}
for size in 8b 14b; do
    model=models/target
    if [[ "$size" == 14b ]]; then model=models/target14; fi
    result="$output/long-$size"
    printf 'Starting long %s at %s\n' "$size" "$(date -Is)"
    if [[ ! -s "$result/DONE" ]]; then
        "$python_exec" -u src/adaptive_tree_study.py --target "$model" \
            --route "results/adaptive-tree/tree-profile-$size/route.json" --cap 512 --reps 2 \
            --prompts-jsonl "$prompts" --out "$result" --policies drafter wide cache_lag
    fi
    "$python_exec" src/adaptive_tree_summary.py "$result/observations.jsonl" \
        --baselines wide cache_lag --out "$result/summary.json"
    printf 'Completed long %s at %s\n' "$size" "$(date -Is)"
done
