# Target-controlled branch placement in speculative decoding

Drafting only a chain fixes where the proposal budget can explore alternatives. We test whether the target can move that point during generation and reduce end-to-end latency. The drafters and target stay frozen. The experiment uses one external Qwen3-0.6B drafter and Qwen3-8B or Qwen3-14B BF16 on one RTX 4080 SUPER.

## Decode actions

The target verifier receives a fixed seven-row input: the last committed token and six proposal slots. The long chain spends six slots on one path. The early fork spends them on two paths of depth three. The delayed fork spends two on a shared prefix and two per branch. The alternative starts with the draft model's second choice at the fork. Its continuation and the primary continuation run together in a two-row CUDA Graph. Remaining slots near the generation cap are padded. The ordinary autoregressive and fixed-chain baselines retain their native verification widths. The shaped target-only control reads the same seven-row target call as the packed methods.

The verifier assigns logical positions by depth and masks each node to the committed prefix, its ancestors and itself. Its greedy choice traverses one branch when the proposed child agrees. It emits the target's own token when there is no matching child. Cache compaction preserves accepted KV at each logical position. After rejecting padding, rejected siblings and invalid suffixes, the next input is the final committed token. The check script verifies node logits and cache compaction against independent FP64 Qwen3 replay. On BF16, different masks, widths and kernels may produce numerical differences. Report agreement with both the original target and the shaped target.

The feedback policy picks the early fork after partial acceptance and the long chain after full acceptance. After two consecutive zero-acceptance rounds it makes one target-only step. The branch-position policy also uses the delayed fork when the verifier accepts at least two draft tokens before a rejection. The acceptance-location decision is made before any work by the drafter in the next round. The packed top-one control executes the same early fork and disables the alternative only in the acceptance search. It isolates candidate coverage at the same proposal and verification cost per round. A live run can still visit different subsequent prefixes.

A separate cost-calibrated controller uses the latest target logit gap and draft-cache lag. It estimates the measured ratio of one-round time to emitted tokens in three score bins. The pooled control removes the target score. The draft-score control reads the external model's gap at the root and chooses from positive actions after paying the initial draft cost. The control uses the same action set to isolate the effect of changing the observed model.

## Calibration and decision rules

The forward microbenchmark uses three smoke prompts expanded to 128, 512 and 1024 input tokens. The warm median for the seven-row tree must be within 12% of a five-row target chain, and the warm two-row draft must be within 25% of the one-row draft. These are screening thresholds. Calibration uses the first five hashed prompts per task. One-round probes compare candidate actions from the same committed prefix at generated positions 0, 6, 14, 28, 48 and 76, when the reference is long enough. At nonzero anchors we test a synchronized drafter and one four tokens behind. The timer includes draft catch-up, verification and compaction. Only blocks in which all actions preserve the corresponding shaped target continuation enter the fit. A score-and-lag cell with fewer than eight distinct prefixes falls back to the corresponding pooled lag estimate.

Select the native fixed width from 2, 4, 6 and 8 on calibration by lowest total wall time per emitted token. Run the ordinary target, tuned native width and alternate fixed widths in the same held-out process when practical. A branch-position advantage requires an improvement over the tuned native width and fixed tree actions on identical output pairs. The point estimate must reach 1.03 times the tuned width and its paired 95% lower bound must exceed parity. We also inspect the comparison on all requests, task metrics, and at least 24 jointly exact pairs when there are 120 timed pairs per policy. Analyze the feedback policy and the calibrated target-margin policy separately. Report their estimated effects and intervals under the tested design regardless of the outcome.

The 8B confirmation uses 20 prompts per task starting at index 24 in the prior repository's confirmation pool. It uses a 192-token cap, two passes, a fixed method rotation, and exact method-order reversal per prompt. The 14B check uses the first 12 of these same prompts per task, a 192-token cap, and the same number of passes. Fit or select each model's costs on its calibration prompts. Store a manifest of all selected question IDs before timing. Do not use outcomes from the confirmation prompts to choose the router or width.

A second held-out intervention uses eight further prompts per task starting at index 44. Replay the five individual actions from identical prefixes with the described lag conditions. Apply the frozen score bins and cost table from the earlier calibration. Its results describe composite choices over timed local actions. The full-request experiment measures costs along each policy's own path.

Wall time includes prefill, proposal, cache handling and verification. It excludes model loading, graph capture and tokenization. We report grouped prompt-bootstrap intervals and keep both timing repetitions together. Report the number of rounds that follow the alternative branch, check the actually selected actions, and score HumanEvalFix, GSM8K and summarization outputs separately when available. The ordinary-target comparisons should keep generation caps and BF16 checkpoints fixed.

## Related work

[OPT-Tree](https://arxiv.org/abs/2406.17276) selects a tree under predicted acceptance. [TALON](https://arxiv.org/abs/2601.07353) grows an adaptive tree under a fixed token budget using proposal confidence. [AdaptiveSpec](https://arxiv.org/abs/2609.02897) combines topology selection with a lossy verification rule and reports variants. [SpecRouter](https://arxiv.org/html/2612.00644v1) can choose from multiple trained drafter actions, including tree shapes. [Woo and Kim](https://arxiv.org/abs/2611.35587) pack tree nodes and KV repair into one static NPU verifier call. The experiment here isolates feedback-based fork placement for a single frozen external model, equal candidate slots, explicit branch compaction, and same-device CUDA timings. Exact mathematical verification and observed bitwise greedy fidelity are distinct measurements.

## Reproduction

Follow the [adaptive setup](adaptive-protocol.md#reproduction) for software and pinned datasets. Include the 14B target snapshot when running that study. Use one idle CUDA GPU with enough memory for both BF16 models and the graphs. Execute each model's experiment separately on the same device.

```bash
python src/fetch_adaptive_models.py models --include-14b
python src/check_adaptive_tree.py
bash src/run_adaptive_tree.sh 8b
bash src/run_adaptive_tree.sh 14b
python src/check_adaptive_tree.py --gpu-draft models/draft
python src/adaptive_tree_frozen_probe.py \
  --route runs/tree-profile-8b/route.json --out runs/tree-frozen-probe-8b
python src/adaptive_tree_frozen_probe.py --target models/target14 \
  --route runs/tree-profile-14b/route.json --out runs/tree-frozen-probe-14b
```

The commands bootstrap timing ratios from `observations.jsonl`. To score quality, install `rouge-score==0.1.2` and use the scorer below. Functional Python tests require Linux and `libseccomp.so.2`. Switch the rows and tokenizer to the 14B directory for the second model.

```bash
python src/adaptive_quality.py --rows runs/tree-confirm-8b/observations.jsonl \
  --tokenizer models/target --data data --score-summaries --score-code \
  --out runs/tree-quality-8b.json
```

The paper figures can be rebuilt directly from the archived summaries. This requires Matplotlib 3.9.4 and a LaTeX engine such as Tectonic. The recorded calibration selected fixed K=4 for 8B and fixed K=6 for 14B.

```bash
python -m pip install matplotlib==3.9.4
python src/plot_adaptive_tree_shapes.py --out paper/adaptive-tree-shapes.pdf
python src/plot_adaptive_tree_results.py \
  --block 8B fixed4 results/adaptive-tree/tree-confirm-8b/summary.json \
  --block 14B fixed6 results/adaptive-tree/tree-confirm-14b/summary.json \
  --out paper/adaptive-tree-speed.pdf
(cd paper && tectonic adaptive-main.tex)
```
