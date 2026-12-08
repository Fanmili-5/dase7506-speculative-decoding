# OPT-Tree on the shared Qwen3 backend

The [protocol](../../paper/adaptive-tree-opttree-protocol.md) pins the official
OPT-Tree search source and timing settings. Upstream source is obtained
separately as described in the [repository README](../../README.md).

- `calibration/` contains 16 independent examples per target and two repeats
  for all four OPT-Tree node budgets. The selected budget minimizes total
  calibration wall time per emitted token.
- `test/` contains timed requests on the same 120 prompts as the other
  follow-up routing controls. The selector competes with the chosen budget
  and the six-node shape control, which share one arm when they coincide.
  The analysis reports all-request timing and timing on identical outputs.
  `quality.json` scores saved outputs with the original four task metrics.

The manifests record the official search checksum, Qwen adapter source
hashes, GPU ID and exact cohorts. `draft_forwards` counts OPT-Tree draft
forwards including the stable-prefix forward. The branch-two counter is
defined for the chain/fork selector and is unused by OPT-Tree.

Recompute the test summaries on CPU from the repository root.

```bash
(cd results/tree-opttree && shasum -a 256 -c SHA256SUMS)
work=$(mktemp -d)
for size in 8b 14b; do
  run="results/tree-opttree/$size/test"
  chosen=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["selected_opt_tree"])' "$run/manifest.json")
  bases=("$chosen")
  if [[ "$chosen" != opttree6 ]]; then bases+=(opttree6); fi
  python src/adaptive_tree_summary.py "$run/observations.jsonl" \
    --baselines "${bases[@]}" --out "$work/$size.json"
  cmp "$run/summary.json" "$work/$size.json"
done
```
