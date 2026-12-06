#!/usr/bin/env bash
# Run the packed-tree controls after fetching the pinned models and datasets.
set -euo pipefail

size=${1:-8b}
case "$size" in
    8b) model=models/target; heldout=20 ;;
    14b) model=models/target14; heldout=12 ;;
    *) printf 'Usage: %s [8b|14b] [source directory]\n' "$0" >&2; exit 2 ;;
esac
source_dir=${2:-src}
root=${TREE_RUN_ROOT:-runs}
mkdir -p "$root" "logs"
nvidia-smi --query-gpu=timestamp,name,memory.used,clocks.sm,temperature.gpu,power.draw,utilization.gpu \
    --format=csv,noheader,nounits -lms 500 > "$root/tree-telemetry-$size.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT

study() {
    python -u "$source_dir/adaptive_tree_study.py" --target "$model" "$@"
}

runtime="$root/tree-runtime-$size"
profile="$root/tree-profile-$size"
pilot="$root/tree-pilot-$size"
confirm="$root/tree-confirm-$size"
mkdir -p "$runtime"
if [[ ! -s "$runtime/observations.jsonl" ]]; then
    python -u "$source_dir/adaptive_tree.py" --target "$model" > "$runtime/observations.jsonl"
fi
if [[ ! -s "$pilot/DONE" ]]; then
    study --out "$pilot" --split calibration --per-task 5 --cap 128 --reps 2 --trace \
        --policies ar fixed2 fixed4 fixed6 fixed8 ar-shaped chain4 chain6 wide wide_top1 feedback
fi
if [[ ! -s "$profile/DONE" ]]; then
    python -u "$source_dir/adaptive_tree_profile.py" --target "$model" --out "$profile" --split calibration \
        --per-task 5 --reps 2 --cap 96
fi

python "$source_dir/adaptive_tree_summary.py" "$pilot/observations.jsonl" --baselines ar \
    --out "$pilot/summary.json"
chosen=$(python - "$pilot/summary.json" <<'PY'
import json
from pathlib import Path
import sys

details = json.loads(Path(sys.argv[1]).read_text())["details"]
print(max((f"fixed{k}" for k in (2, 4, 6, 8)), key=lambda policy: details[policy]["tokens_per_wall_s"]))
PY
)
printf '%s\n' "$chosen" > "$root/tree-native-width-$size.txt"
policies=(ar fixed2 fixed4 fixed6 fixed8 ar-shaped chain4 chain6 wide wide_top1 wide_late feedback feedback_locus target pooled drafter)
if [[ "$size" == 14b ]]; then
    policies+=(eager4)
fi
if [[ ! -s "$confirm/DONE" ]]; then
    study --out "$confirm" --split confirmation --offset 24 --per-task "$heldout" --cap 192 --reps 2 \
        --route "$profile/route.json" --policies "${policies[@]}"
fi
python "$source_dir/adaptive_tree_summary.py" "$confirm/observations.jsonl" --common ar-shaped \
    --baselines ar "$chosen" ar-shaped chain4 chain6 wide wide_top1 wide_late feedback pooled drafter \
    --out "$confirm/summary.json"
