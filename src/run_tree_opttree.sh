#!/usr/bin/env bash
# Compare the pinned official OPT-Tree search with draft-gap on both Qwen targets.
set -euo pipefail

upstream=${1:?pass the pinned OPT-Tree source checkout}
cohorts=${2:?pass the prepared 120-prompt follow-up directory}
output=${3:-runs/tree-opttree}
python_exec=${PYTHON_EXEC:-python}

for size in 8b 14b; do
    model=models/target
    if [[ "$size" == 14b ]]; then model=models/target14; fi
    flags=(--opttree "$upstream" --route "results/adaptive-tree/tree-profile-$size/route.json"
           --calibration "$cohorts/calibration.jsonl" --prompts "$cohorts/test.jsonl"
           --out "$output/$size" --target "$model")
    printf 'Starting OPT-Tree %s at %s\n' "$size" "$(date -Is)"
    "$python_exec" -u src/run_opttree_comparison.py "${flags[@]}"
    printf 'Completed OPT-Tree %s at %s\n' "$size" "$(date -Is)"
done
