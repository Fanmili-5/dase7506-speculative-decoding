# Adaptive decoding measurements on the RTX 4080 SUPER

The adaptive report uses this archive. Each request directory contains its arguments, prompt IDs, per-run timings and generated token IDs. Probe directories contain the two timing repetitions of both actions at each fixed prefix. `environment.json` identifies the device and software version. The model provenance records the pinned revisions and verified file digests. Source datasets and model checkpoints are available through the commands in the [protocol](../../paper/adaptive-protocol.md).

The three analyses below use only archived results and the Python standard library. The exact-token cohort lists its timing baseline first.

```bash
root=results/adaptive-4080
python src/adaptive_summary.py requests --require-complete --requests "$root/test-k4/observations.jsonl"
python src/adaptive_summary.py cohort --require-complete \
  --requests "$root/test-k4/observations.jsonl" --modes ar sd layer drift
python src/adaptive_summary.py probes --probes "$root/probe-test-k4/observations.jsonl" \
  --thresholds "$root/thresholds-k4.json"
python src/adaptive_summary.py compare-probes --first "$root/probe-calibration-k4/observations.jsonl" \
  --second "$root/probe-calibration-fast-draft/observations.jsonl"
```

All-request timing includes every policy output. Exact-token timing includes only paired outputs with identical tokens. Joint exact comparisons use the same outputs and requests for every policy in the comparison. Both repetitions of each prompt stay together during bootstrap resampling.

The response token IDs allow task scoring after downloading the original data and tokenizer. `adaptive-quality-short-summary-math.json` records stemmed ROUGE-L F1 and exact final-number outcomes for the 128-token tests. Task scores and exact agreement with the unassisted target are separate measurements.

## Common inputs across target sizes

The following comparison requires identical inputs and output caps. Within each setting it compares a fixed drafter with its own unassisted target and keeps only exact output pairs. It uses the same prompt and repetition keys in all three settings.

```bash
root=results/adaptive-4080
python src/adaptive_summary.py compare-common-run-pairs --policy sd \
  --observations "$root"/{test-k4,test-fast-draft,test-target14}/observations.jsonl
```
