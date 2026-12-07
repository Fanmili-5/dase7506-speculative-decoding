# Packed-tree speculative decoding measurements

The confirmation runs use one RTX 4080 SUPER with 32,760 MiB and frozen Qwen3 BF16 checkpoints. The main result is target-side feedback against the validation-selected native chain, with individual requests paired by task, question, and timing repetition. Quick start and evaluation procedures are documented in the [protocol](../../paper/adaptive-tree-protocol.md).

| Files | Content |
|---|---|
| `tree-runtime-{8b,14b}/observations.jsonl` | Nine warmed forward-time conditions per target, with individual samples. |
| `tree-pilot-{8b,14b}` | Native width selection and development comparisons. |
| `tree-profile-{8b,14b}` | Calibration-only one-round interventions and the frozen routing tables. |
| `tree-confirm-{8b,14b}` | Independent full-request timings, environment and code hashes, output IDs and all paired summaries. |
| `tree-telemetry-{8b,14b}.csv` | Device-wide memory, GPU clock, temperature, power and utilization samples. |
| `tree-quality-{8b,14b}.json` | Per-request task scores and aggregate counts for the full confirmation sets. |
| `tree-draft-cache-check.json` | Real BF16 agreement of packed draft calls and cache-compaction continuation. |
| `tree-frozen-probe-{8b,14b}` | Independent one-round measurements with the previously selected rules. |
| `decision-tradeoff.json` | Direct paired controller comparisons and proposal-time/verification-round counts. |

The 8B and 14B confirmation runs contain 1,920 and 1,224 complete timing rows. The paired bootstrap resamples distinct prompts within task and keeps timing repeats together. Use all-request timings for the operational outcome and the exact-output subset for speed on identical continuations.

```bash
python src/adaptive_tree_summary.py results/adaptive-tree/tree-confirm-8b/observations.jsonl \
  --baselines ar fixed4 ar-shaped chain6 wide wide_late feedback pooled drafter \
  --common ar-shaped --quality results/adaptive-tree/tree-quality-8b.json \
  --out /tmp/dase7506-tree-8b-summary.json
```

The matching 14B command uses `tree-confirm-14b`, `tree-quality-14b.json`, and `fixed6`. The manifests record the selected prompts and fixed rules. The aggregate series in the report can be regenerated without downloading checkpoints by using the stored per-request observations.

```bash
python src/adaptive_tree_tradeoff.py results/adaptive-tree > /tmp/dase7506-routing-tradeoff.json
```
