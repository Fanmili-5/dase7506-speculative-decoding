# Dataset-transfer measurements

See the [transfer protocol](../../paper/adaptive-tree-transfer-protocol.md)
and [reproduction steps](../../README.md#reproduce-the-dataset-transfer-experiment).
`cohorts.json` records the original source hashes, selection order, and hashes
of the two evaluation inputs reconstructed by `src/prepare_tree_transfer.py`.
The original three-benchmark confirmation remains under
[`results/adaptive-tree`](../adaptive-tree).

For each target, `calibration-*` contains the observations used to select the
native chain length. `test-*` holds the frozen configuration, one timing and
token record per request, the paired estimates, and task-quality scores. Counts
and intervals are clustered by distinct prompt. Use `native-width-*.txt` to
identify the baseline chosen without test requests. `sampling-8b` records the
separate coupled stochastic diagnostic.

To replay the primary timing analysis on the archived observations without a
GPU, run from the repository root:

```bash
for size in 8b 14b; do
  result="results/tree-transfer/test-$size"
  python src/analyze_tree_transfer.py "$result/observations.jsonl" \
    --native "$(cat "results/tree-transfer/native-width-$size.txt")" \
    --out "/tmp/dase7506-transfer-$size.json"
done
python src/adaptive_tree_summary.py results/tree-transfer/sampling-8b/observations.jsonl \
  --common ar --baselines ar fixed4 chain6 wide --out /tmp/dase7506-sampling-8b.json
cd results/tree-transfer && sha256sum --check SHA256SUMS
```
