# Score-cost, sampling and longer-answer follow-ups

The [protocol](../../paper/adaptive-tree-followup-protocol.md) fixes the input
selection, runtime policies and primary contrasts. The earlier [transfer](../tree-transfer)
and [routing controls](../tree-followup) provide the original comparisons.

- `greedy-*` interleaves the full selector and two cache-only rules on all 120
  follow-up prompts. Both cache-only policies use the same table, with and
  without extracting the confidence score.
- `sampling-*` uses the first 15 follow-up prompts per task, two shared
  random tapes per prompt, and temperature 0.7. The full selector competes
  with target-only sampling, a four-token chain, a static early fork and the
  unscored cache-only rule. Each paired cell records its common sampling seed.
  `quality.json` contains the four task metrics and canonical MBPP controls.
- `long-*` uses every IFEval prompt in the specified revision with a minimum
  requirement of 200 words or 15 sentences. The full selector, static early
  fork and unscored cache-only rule use greedy decoding and a 512-token cap.
  `length-check.json` reports token agreement and a descriptive same-budget
  analysis on pairs where both responses reach the cap.
- `cutoff-sensitivity.json` replays the original prefix interventions after
  scaling the two confidence thresholds, keeping the selected action table
  fixed. It reports one-round cost per emitted token against cache-only.
- `reachable-lag.json` drops the artificially seeded four-row cache lag from
  the fixed-prefix controls while retaining cold and zero-lag states.

Each directory records the frozen policy table and input hash, raw timed
requests with generated token IDs, and the CPU summary. The main speed
ratios in each summary are total reference wall time divided by total full
selector wall time. The exact-output subset uses token sequence agreement.
Bootstrap intervals resample prompts within task with the paired repeats or
seeds kept together. The IFEval prompts can be reconstructed using the
instructions in the [repository README](../../README.md).

Recompute the archived summaries from the repository root.

```bash
(cd results/tree-robustness && shasum -a 256 -c SHA256SUMS)
work=$(mktemp -d)
python src/analyze_matched_route.py results/adaptive-tree --cutoff-sensitivity \
  --out "$work/cutoff-sensitivity.json"
cmp results/tree-robustness/cutoff-sensitivity.json "$work/cutoff-sensitivity.json"
python src/analyze_matched_route.py results/adaptive-tree --omit-seeded-long-lag \
  --out "$work/reachable-lag.json"
cmp results/tree-robustness/reachable-lag.json "$work/reachable-lag.json"
for size in 8b 14b; do
  for kind in greedy sampling long; do
    case "$kind" in
      greedy) bases=(cache_lag_scored cache_lag) ;;
      sampling) bases=(ar fixed4 wide cache_lag) ;;
      long) bases=(wide cache_lag) ;;
    esac
    run="results/tree-robustness/$kind-$size"
    python src/adaptive_tree_summary.py "$run/observations.jsonl" \
      --baselines "${bases[@]}" --out "$work/$kind-$size.json"
    cmp "$run/summary.json" "$work/$kind-$size.json"
  done
  python src/analyze_tree_long.py "results/tree-robustness/long-$size" \
    --out "$work/long-$size-length.json"
  cmp "results/tree-robustness/long-$size/length-check.json" "$work/long-$size-length.json"
done
```
