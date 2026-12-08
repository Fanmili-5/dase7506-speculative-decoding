#!/usr/bin/env bash
# Run after prepare_tree_transfer.py --test-offset 50 --test-per-task 30.
set -euo pipefail

size=$1
cohorts=$2
transfer=${3:-results/tree-transfer}
root=${4:-runs/tree-followup}
python_exec=${PYTHON_EXEC:-python}
case "$size" in
    8b) model=models/target ;;
    14b) model=models/target14 ;;
    *) exit 2 ;;
esac

mkdir -p "$root"
profile="$root/mix-$size.json"
study="$root/test-$size"
"$python_exec" src/analyze_tree_followup.py fit "$transfer/test-$size/observations.jsonl" --out "$profile"
"$python_exec" -u src/adaptive_tree_study.py --target "$model" --cap 192 --reps 2 \
    --prompts-jsonl "$cohorts/test.jsonl" --mix-profile "$profile" --out "$study" \
    --policies ar fixed4 wide feedback_shape shape_mix feedback feedback_skip_native
"$python_exec" src/analyze_tree_followup.py test "$study/observations.jsonl" --out "$study/summary.json"
