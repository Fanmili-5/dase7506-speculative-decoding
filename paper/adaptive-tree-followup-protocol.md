# Follow-up routing controls

The experiment was specified before measuring these prompts. Use ranks 54–83
(zero-based) of each of MBPP, SVAMP, DialogSum and SQuAD under the published
transfer hash. These 120 prompts are separate from the prior 16 calibration
prompts and 200 transfer prompts. Both target sizes receive the same inputs,
greedy BF16 decoding, a cap of 192 and two interleaved timing repeats.

- State-alignment control. Use the prior 200-prompt transfer cohort to estimate
  the chain fraction of the shape-only feedback policy separately for each task
  and target, excluding the initial fork and cap-forced target-only rounds.
  Start the static mixture with the same fork, then independently draw chain or
  fork from those frozen proportions before inspecting any decoding feedback.
  Compare live shape feedback against this mixture and the fixed early fork.
  Report realized action fractions, since the counts can diverge with output
  length and changed routing.
- Physical skip control. Preserve the original two-rejection rule, including
  its one-round cooldown and draft cache handling. In the native variant, a
  deliberate skip uses the target's usual one-row forward instead of the
  seven-row padded verifier. Draft rounds and the forced final step keep their
  original geometry. Compare native against padded skip and against shape-only
  feedback. Compare all requests and token-identical pairs. Measure task
  quality separately because changing GPU kernels can change BF16 continuations.
- For both comparisons, freeze the baseline K=4 from the transfer study. Keep
  timing analysis and first-token definition unchanged. Resample by prompt
  within task, keeping repeats together. Treat other contrasts as secondary.
- At six prompts selected by input-length quantiles, microbenchmark one-row
  and padded seven-row target-only calls on the same prefix with both models
  resident. Time 24 pairs per prefix in alternating order after four warm
  pairs. Both paths include greedy selection and cache rollback.
- For an exact action-count control of the live feedback signal, use the first
  six held-out prompts per task. Generate feedback-only traces and choose up
  to six evenly spaced post-initial drafting rounds in each. Restore the
  committed prefix and cache lag, warm both shapes, then interleave two
  repeats per action. Retain states agreeing with the feedback continuation
  under both shapes in both repeats. Permute the actual selected actions
  within task, generation phase (under 16, 16–47, or 48 and over committed
  tokens), and cache lag. Evaluate expected cost per token. These are
  one-step interventions on states reachable under the feedback policy.

As a separate retrospective diagnostic, match the frozen target-gap and
draft-gap policies' exact action counts within task, prefix anchor and simulated
draft-cache lag on the original paired-prefix interventions. Keep prefixes
whose paired repetitions all match the reference. Compare each frozen rule
with the expected cost and tokens of a uniform assignment of its action
multiset within each stratum. The action timing excludes score extraction.
This compares one-step selection and does not replay subsequent requests.

Run a two-policy full-request draft-gap diagnostic on the same 120 follow-up
prompts. Estimate the rates of draft-gap's actions from the earlier 200 transfer
prompts separately by task and target, after removing the common first fork and
cap-only steps. The blind policy pays for the same initial draft forward and
computes the same score on every draft round. It keeps the common cold-cache
fork and otherwise uses a frozen randomized assignment. Interleave this with the unmodified draft-gap
rule on two repeats per prompt. Report the action frequencies actually used,
all-request speed and agreement-conditioned speed. This tests whether the
usefulness of the draft signal extends from a fixed prefix to a live request.

For an end-to-end cache-only ablation, use the same 120 prompts, cap, and
paired two-repeat order. Both policies execute the first draft forward and
calculate the confidence score in every draft round. The cache-only policy uses the
pooled actions calibrated within each cache bucket, with the same action
menu and cold-cache fork as draft-gap. This follow-up was specified after
the single-round cache-only results and before these request-level timings.
Use all-request timing as the main estimate and report the exact-token
subset separately. Bootstrap over prompts within task with repeats paired.
