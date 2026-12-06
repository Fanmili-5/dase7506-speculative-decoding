#!/usr/bin/env bash
# Evaluate a gate that reads draft weights while only the target produces a state.
set -euo pipefail
mkdir -p runs logs
alignment=runs/alignment-qwen3-8b-06b-16384.safetensors
if [[ ! -f "$alignment" ]]; then
    python code/adaptive_alignment.py --target models/target --draft models/draft --out "$alignment" \
        --anchors 16384 --ridge-scale 0.1 --diagnostics runs/alignment-weight-diagnostics-selected.json
fi
graph=()
width=4
if [[ -f runs/SUITE_FAST_DRAFT_DONE ]]; then
    graph=(--draft-graph 4096)
    width=$(python -c 'import json; print(json.load(open("runs/fast-draft-selected-width.json"))["selected"])')
fi
study() {
    python -u code/adaptive_study.py --target models/target --draft models/draft --data data \
        --alignment "$alignment" "${graph[@]}" "$@"
}
reduce() {
    python code/adaptive_summary.py "$@"
}

study --stage smoke --out runs/smoke-alignment --cap 40 --k "$width" --reps 1 --trace \
    --policies ar sd margin alignment
reduce requests --requests runs/smoke-alignment/observations.jsonl > runs/smoke-alignment/summary.json
for split in calibration test; do
    count=5
    [[ "$split" == test ]] && count=8
    study --stage probe --probe-action single --out "runs/probe-alignment-$split" --cap 96 --k "$width" \
        --horizon 16 --reps 2 --per-task "$count" --split "$split" --anchors 8 24 48 --lags 0 8
done
reduce calibrate --criterion saving --probes runs/probe-alignment-calibration/observations.jsonl \
    --out runs/thresholds-alignment.json
for split in calibration test; do
    reduce probes --probes "runs/probe-alignment-$split/observations.jsonl" \
        --thresholds runs/thresholds-alignment.json > "runs/probe-alignment-$split/summary.json"
done
printf '%s\n' 'weight-only alignment screening complete' > runs/SUITE_ALIGNMENT_DONE

# Require useful action coverage before spending time on complete live requests.
if python - <<'PY'
import json

with open("runs/probe-alignment-test/summary.json") as handle:
    test = json.load(handle)["by_lag"].get("0", {})
signals = test.get("signals", {})
alignment, margin = signals.get("alignment", {}), signals.get("margin", {})
speedup = alignment.get("offline_speedup", 0.0)
activation = alignment.get("activation", 0.0)
raise SystemExit(not (test.get("n", 0) >= 15 and 0.05 <= activation <= 0.95
                      and speedup >= 1.01 and speedup >= 1.02 * margin.get("offline_speedup", 1.0)
                      and speedup >= test.get("draft_action_speedup", float("inf"))))
PY
then
    study --stage full --out runs/test-alignment-live --cap 128 --k "$width" --reps 2 --per-task 10 --split test \
        --thresholds runs/thresholds-alignment.json \
        --policies ar sd margin margin_once alignment alignment_once history ucb
    reduce requests --requests runs/test-alignment-live/observations.jsonl > runs/test-alignment-live/summary.json
else
    printf '%s\n' 'The paired screening result did not trigger the full live comparison.' > runs/ALIGNMENT_SCREENED_OUT
fi
