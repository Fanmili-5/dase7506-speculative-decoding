# Dataset transfer and factorial ablation

This protocol was fixed before timing any transfer test request. The previous
three benchmarks and their results remain available under git tag-equivalent
commit `842692e94285066c6fe4c777e338f6b703367f65`.

- Use 50 distinct test prompts per dataset: sanitized MBPP test, SVAMP,
  DialogSum public test and SQuAD 1.1 development. Use one question per SQuAD
  paragraph. Select by a fixed hash of dataset and ID, with four calibration
  prompts per dataset excluded from the 200 test prompts. The script verifies
  all source bytes. Both target sizes receive exactly the same selected prompts.
- Use the same pinned Qwen3 BF16 checkpoints, batch size 1 and greedy decoding on
  the replacement RTX 4080 SUPER. Set a 192-token cap for all prompts. Interleave
  policies with rotated orders and reverse the order in the second repetition.
  Analyze this instance separately from the original measurement.
- Compare against the ordinary target, the width selected among native graph
  chains K=2/4/6/8 on the 16 separate calibration prompts, and the static
  same-shape early fork. The target-gap and draft-gap tables are frozen from the
  original study and transfer without fitting on the 200 evaluation prompts.
- Add a native variable-length chain with up to six nodes and unpadded
  verification. It keeps the current proposal and ends the draft round if its
  top-token probability is below 0.4. This is a fixed-threshold version of the
  confidence-stopping rule documented in Hugging Face Transformers.
- The factorial holds the executor, seven-row verifier and maximum six-proposal
  budget fixed. Its cells are fixed six-token chain, chain plus skip, adaptive
  chain/fork without skip, and adaptive chain/fork with skip. A skip is a
  draft-free round after two consecutive zero-acceptance drafts. Count
  controller-requested skips separately from the forced target step at the cap.
- The primary estimate is all-request wall-time speedup of adaptive feedback
  over the tuned native chain. Report exact-output speedup and the count of
  matching prompts as a sensitivity analysis. For mechanism contrasts, report
  all requests and the common token-identical cohort across all four factorial
  cells. For every comparison cluster by question and stratify by task. The
  run repeats timings twice and does not treat repetitions as extra prompts.
- In the factorial, report shape gain with skip held off and on, and skip gain
  with shape fixed and adaptive. Report their multiplicative interaction using
  the same resampled prompts for all four cells. The per-task and controller
  comparisons are diagnostic. Report lengths, end-to-end throughput, first
  round latency, verifier calls and deliberate skips. Also count prompts
  for which each policy is faster after summing the two repetitions.
- Score the paired outputs with the supplied MBPP unit tests, exact SVAMP final
  number, mean stemmed ROUGE-L against three DialogSum references, and SQuAD
  normalized F1 and exact match. These task scores characterize quality under
  the report's zero-shot prompts, not leaderboard scores. Exact tokens are an
  independent fidelity measure. This primary study uses greedy decoding.

## Coupled sampling diagnostic

Run a separate 8B diagnostic at temperature 0.7 on the first ten transfer test
prompts in each task's frozen selection order. Use two draws per prompt,
shared across policies by output position and base seed. Compare ordinary
target sampling, the unpadded native chain with its greedily selected width
frozen, and the packed fixed chain, fixed fork and feedback controller. Use
target-distribution draws at visited tree nodes and retain a draft token only
if the target actually drew it. This preserves autoregressive sampling in exact
arithmetic, and the same uniforms provide a BF16 coupling diagnostic. Report
wall speed on all requests, then on identical trajectories. This test holds
the sampler and GPU fixed and does not retune for stochastic decoding.
