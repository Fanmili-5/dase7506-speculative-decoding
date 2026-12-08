#!/usr/bin/env bash
# Run the SVIP stopping-rule comparison on the frozen follow-up cohort.
set -euo pipefail

cohorts=${1:?pass the prepared 120-prompt follow-up directory}
output=${2:-runs/tree-svip}
python_exec=${PYTHON_EXEC:-python}

for size in 8b 14b; do
    model=models/target
    if [[ "$size" == 14b ]]; then model=models/target14; fi
    run="$output/$size"
    printf 'Starting SVIP %s at %s\n' "$size" "$(date -Is)"
    "$python_exec" -u src/run_svip_comparison.py --target "$model" \
        --route "results/adaptive-tree/tree-profile-$size/route.json" \
        --calibration "$cohorts/calibration.jsonl" --prompts "$cohorts/test.jsonl" --out "$run"
    printf 'Completed SVIP %s at %s\n' "$size" "$(date -Is)"
done

for size in 8b 14b; do
    model=models/target
    if [[ "$size" == 14b ]]; then model=models/target14; fi
    run="$output/$size/test"
    chosen=$("$python_exec" -c 'import json, sys; print(json.load(open(sys.argv[1]))["selected_svip"])' "$run/manifest.json")
    "$python_exec" src/score_tree_transfer.py "$run/observations.jsonl" \
        --prompts "$cohorts/test.jsonl" --tokenizer "$model/tokenizer.json" \
        --reference "$chosen" --native "$chosen" --out "$run/quality.json"
done
