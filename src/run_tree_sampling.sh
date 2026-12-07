#!/usr/bin/env bash
# Coupled sampling diagnostic on the first 10 frozen prompts per transfer task.
set -euo pipefail

cohorts=${1:?pass the prepared cohort directory}
transfer=${2:-runs/tree-transfer}
output=${3:-runs/tree-sampling}
python_exec=${PYTHON_EXEC:-python}
mkdir -p "$output"
test -s "$transfer/test-8b/DONE"
native=$(cat "$transfer/native-width-8b.txt")

"$python_exec" - "$cohorts/test.jsonl" "$output/prompts.jsonl" <<'PY'
from collections import Counter
import json
from pathlib import Path
import sys

counts = Counter()
selected = []
for line in Path(sys.argv[1]).read_text().splitlines(keepends=True):
    task = json.loads(line)["task"]
    if counts[task] < 10:
        selected.append(line)
        counts[task] += 1
if len(counts) != 4 or any(count != 10 for count in counts.values()):
    raise ValueError("expected ten prompts per transfer task")
Path(sys.argv[2]).write_text("".join(selected))
PY

if [[ ! -s "$output/DONE" ]]; then
    "$python_exec" -u src/adaptive_tree_study.py --temperature 0.7 --cap 192 --reps 2 \
        --prompts-jsonl "$output/prompts.jsonl" --out "$output" --policies ar "$native" chain6 wide feedback
fi
"$python_exec" src/adaptive_tree_summary.py "$output/observations.jsonl" --common ar \
    --baselines ar "$native" chain6 wide --out "$output/summary.json"
