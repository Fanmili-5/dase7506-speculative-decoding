# SVIP on the shared Qwen3 executor

The [protocol](../../paper/adaptive-tree-svip-protocol.md) describes the
published entropy stopping criterion and its calibration. Each target's
`calibration/` archives two repeats of 16 prompts under each of four
thresholds. Its `test/` holds the chosen SVIP configuration and the frozen
selector on the same 120 independent prompts, with complete timing pairs
and paired task scores.

Recompute the timing summaries on CPU from the repository root.

```bash
(cd results/tree-svip && shasum -a 256 -c SHA256SUMS)
work=$(mktemp -d)
for size in 8b 14b; do
  run="results/tree-svip/$size/test"
  chosen=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["selected_svip"])' "$run/manifest.json")
  python src/adaptive_tree_summary.py "$run/observations.jsonl" \
    --baselines "$chosen" --out "$work/$size.json"
  cmp "$run/summary.json" "$work/$size.json"
done
```
