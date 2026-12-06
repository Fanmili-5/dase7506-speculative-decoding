# Single-GPU adaptive decoding pilot

The research question is whether information the target model already computed can identify when to call an external drafter. The estimand is elapsed time with matched greedy outputs under a fixed single-stream setup. The experimental GPU is an RTX 4080 SUPER reporting 32,760 MiB. Earlier A100 measurements used a separate environment and timing protocol.

## Candidate mechanisms and controls

- **Layer ranking** uses the target’s final top four candidates and three intermediate-layer readouts on the last committed prediction. At each layer we check whether the final winner scores highest among those four. We add its scaled agreement score to the final top-two margin and use it before the next draft pass. We do not assign a vocabulary-wide rank to intermediate layers.
- **Token-to-token hidden-state change** uses the cosine change between the final two adjacent target states on the committed path. Rapid changes may signal a transition where recent draft agreement transfers poorly. The comparison uses two adjacent positions even when the verifier accepts more than one token per round.
- **Catch-up audit** allows the drafter to predict several already committed tokens in the same batched pass it needs to resume. It proceeds to a new draft only when enough audit tokens match. The decision consumes one drafter forward pass.
- **Output-head alignment** fits a ridge projection from shared token rows of the two frozen output heads. The resulting low-dimensional readout projects the target's latest hidden state into the small model's output space, and scores the target winner against its three closest competitors using the draft weights. The extra score augments the ordinary target-margin gate before any small-model forward pass. It probes whether target decisions expressible in the drafter's output geometry are followed by more profitable drafts. The eventual small-model proposal still uses its full vocabulary.
- The controls are target-only greedy decoding, always-on fixed-width speculation, a final-margin gate, a recent-acceptance gate with re-probing, and a small sliding-window UCB controller over 0 and positive widths. The UCB implementation adapts BanditSpec's general approach to this single-stream executor.
- The fast-draft and target-14B follow-ups include a route-once margin ablation. It reads the first committed token's target signal and applies that one decision to all later rounds. The threshold is shared with the repeatedly evaluated margin gate to isolate the value of updating the decision during generation.
- The longer-cap comparison includes a fixed-width control that generates its first token with the target alone and drafts every subsequent round. This checks how much of a change in first-round latency comes from delaying drafter startup by one token.
- The fast-draft and longer-cap follow-ups include a bandit with a fixed cost profile. Following the shared-cost comparison in [CurveK](https://arxiv.org/abs/2612.05252), the realized reward is committed tokens divided by \(1+k c_r\), where \(c_r\) is the median ratio of draft token time to target step time measured on calibration requests. This comparison removes live timer readings from arm selection.

All model variants hold the same Qwen3-8B and Qwen3-0.6B BF16 checkpoint weights and token IDs. When enabled, the drafter proposes at most four tokens in the first grid. The full target score decides which tokens are retained. Speculative states past the accepted prefix are discarded. When a policy skips drafting, it leaves the drafter cache idle until the next call. Scope is one active request, one GPU, no language-model training, and no unverified output to the client.

## Sources consulted before running

| Work | Relevant mechanism |
| --- | --- |
| [HeadStart](https://arxiv.org/abs/2612.06227) | Learns from verifier intermediate states to prepare probable next drafts while verification is in progress. |
| [CurveK](https://arxiv.org/abs/2612.05252) | Estimates the throughput curve over draft lengths from verifier-reported acceptance depths. |
| [Cadence](https://arxiv.org/abs/2612.04294) | Accounts for batch-wide step costs, including drafter catch-up, and limits slowdown. |
| [BanditSpec](https://proceedings.mlr.press/v267/hou25h.html) and [TurboSpec](https://arxiv.org/abs/2406.14066) | Adaptive draft control based on observed rewards or estimated batch goodput. |
| [MetaSD](https://aclanthology.org/2026.findings-acl.1629/) | Switches among heterogeneous drafters using alignment feedback and analyzes the associated cache-recalculation cost. |
| [SpecRouter](https://arxiv.org/abs/2612.00644) | Learns target-state payoff predictions for several actions, prices cache catch-up separately, and chooses the lowest current expected cost per token. This is the closest prior to routing before any draft computation. Our target-only candidates use explicit layer rankings and temporal displacement, and the extra horizon diagnostic tests whether planning across subsequent positions changes the best decision. |
| [Dancing Tokens on the Vocabulary Network](https://arxiv.org/abs/2611.18248) | Measures where predictions settle across layers. This pilot asks whether a partial version of that signal predicts the value of an external draft on the next round. |
| [Vega-Fafnir](https://arxiv.org/abs/2611.27554) | Measures finite-precision greedy divergences under different target forward shapes. Motivates checking exact token agreement and separately running a fixed verification width as a numerical control. |
| [Runtime-Controlled Evaluation of Speculative Decoding Methods](https://www.mdpi.com/2079-9292/15/14/3179) | Isolates CUDA Graph capture for the same Qwen3-0.6B and Qwen3-8B pairing. We use graph capture as a controlled runtime change when testing adaptive policies. |

## Measurements and split

We reuse the pinned public HumanEvalFix, GSM8K, and Spec-Bench sources from the main repository. Prompt hashing fixes each task’s order. The first five prompts per task form calibration, and subsequent prompts form the held-out slice. The main pilot starts with a cap of 128 emitted tokens for tests. Calibration thresholds are medians of their respective scores and chosen without the held-out observations. The measured activation frequencies can still differ, because decisions change subsequent round boundaries. Report those frequencies with the timing results.

1. Run full generations with interleaved policy order and reversed order on the second pass. Count actually committed tokens. Measure elapsed request time, time after target prefill, time to first committed token, draft invocations, accepted tokens, catch-up rows, and exact agreement with the paired target-only sequence. Report timing on all pairs and again on token-identical pairs. Bootstrap whole questions to keep timing repetitions together.
2. At fixed ages 8, 24, and 48 in a target-only reference continuation, time both actions for the next 16 generated tokens from the same token prefix. The target’s prefilling of that prefix is outside measured decode time. In the draft branch, preseed the cache with zero or eight committed tokens left to catch up. The catch-up is inside measured time. Use two orders and report how many windows preserved the reference output. The local reference comparison applies to those 16-token windows.
3. Check whether each score predicts the sign of the measured saving or the first draft acceptance. For the two new signals, also report ordering among paired windows from different prompts of the same task and cache lag with target margins within 0.75 logit units. Use a 2 ms exploratory noise band in that diagnostic.

With `--probe-action single` the paired intervention calls the drafter only on the first round, then uses target-only decoding through the same output limit. This estimates the gain of the current decision. Use a separate output directory and keep the choice fixed in the analysis manifest.

Prefer a mechanism for follow-up only when it retains output fidelity and shows a net elapsed-time advantage on held-out questions after all of its overhead. If the live run fails, use the paired windows to distinguish weak ranking from insufficient local speedup opportunity. Evaluate the audit independently from the purely target-side gates.

The separate horizon audit prices one-step speculation from measured cache-lag groups, checks teacher-forced acceptance estimates against actual one-round proposals and uses a dynamic program to estimate the potential benefit of anticipating future positions. The hindsight calculation starts with a synchronized draft and caps lag charges at the largest profiled group. Its results are model-based, with a constant AR cost per request to avoid optimizing timing jitter. A calibration-only lookup policy additionally includes a cold drafter state, and compares a finite-horizon decision to a one-step rule with the same costs and features. Its prospective test is queued only if the hindsight estimate offers at least two percent relative headroom. Report modeled and prospective results separately.

A simple model shows how the decisions can differ. Suppose the target emits one token per millisecond and a speculative round costs 2.1 ms while the draft cache is synchronized, or 5 ms after a skip. A currently available round that emits two tokens loses the immediate comparison. Taking it can keep the cache synchronized for a subsequent round that emits three tokens. The two rounds then take 4.2 ms to emit five tokens, compared with 5 ms for five target-only steps. This is an example of the decision rule, with hypothetical costs.

The width sensitivity uses K of 2, 4, 8 and 16 for target-only and always-on controls on the same calibration questions. The adaptive K=8 policies use thresholds from their own calibration windows and repeat the K=4 screening split. The fresh confirmation pool excludes the original HumanEvalFix, GSM8K, and Spec-Bench pools and the two later HumanEvalFix cohorts in the repository. Target verification in the main timings starts with one real frontier token and uses variable width. The fixed-width numerical control adds causally masked dummy rows and compares drafted and target-only generation at that same padded width. Its agreement estimates apply to the tested padded configuration.

## Reproduction

The measured configuration uses PyTorch 2.8.0 with CUDA 12.8 and `transformers==4.57.1`. Fetch pinned safetensors snapshots and tokenizers for `Qwen/Qwen3-8B` and `Qwen/Qwen3-0.6B` using the script below. The suite requires the pinned public question files and an idle CUDA GPU able to hold both models in BF16. This study used about 17 GiB of device memory.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install transformers==4.57.1
python src/fetch_adaptive_models.py models
python src/fetch_extension.py data
curl -fL https://raw.githubusercontent.com/hemingkx/Spec-Bench/fd2c1cd7d2201ef71db4c5f4e455008f017967bf/data/spec_bench/question.jsonl -o data/questions.jsonl
mkdir -p code
cp src/{adaptive_alignment,adaptive_decode,adaptive_study,adaptive_summary,adaptive_horizon,adaptive_graph_draft,adaptive_width_policy,adaptive_phase,benchmark,extension}.py code/
python src/adaptive_sanity.py
bash src/run_adaptive_suite.sh
bash src/run_adaptive_width_sweep.sh
```

Run directories contain immutable argument manifests, raw observations, completion markers, and JSON summaries. Keep separate directories for interrupted reconfigurations or different timing regimes. Existing completed rows in a run are skipped on restart.

To regenerate the complete K=4 request summary from saved measurements, run `python src/adaptive_summary.py requests --require-complete --requests runs/test-k4/observations.jsonl`. This checks the recorded prompt, repetition, and policy matrix against its manifest.

To estimate timing on a single shared output cohort, run `python src/adaptive_summary.py cohort --require-complete --requests runs/test-k4/observations.jsonl --modes ar sd layer drift`. The first method is the timing reference. Every included sequence must match under each listed policy.

`bash src/run_adaptive_fast_draft.sh` repeats the target-8B screen with the draft's one-token forwards captured in a CUDA graph. Draft cache maintenance uses a fixed allocation and an explicit causal mask over positions before and after a rollback. The target uses the original dynamic cache, and target-only decoding runs through the same target forward path. Profile this configuration independently because draft prediction and elapsed costs can change with the backend. To compare target sizes, run `python src/fetch_adaptive_models.py models --include-14b` followed by `bash src/run_adaptive_larger_target.sh` on a GPU with enough free memory for both BF16 checkpoints.

The fast-draft cross-over interleaves eager drafting, graph drafting, and target-only decoding for the same prompts in one process with both models loaded once. The graph allocation remains resident for all three methods. This controls for session-level differences such as GPU clocks and host activity. We report the measured draft contribution and exact output agreement.

Regenerate the timing figure with `python src/plot_adaptive_crossover.py --observations runs/fast-draft-cross-over/observations.jsonl --out paper/adaptive-runtime.pdf`. The vector panel and its PNG preview require Matplotlib.

The fast-draft suite also selects one fixed width from 2, 4, 8, and 16 using the calibration questions that return identical token sequences at all four widths. The width with the highest paired wall speedup enters the held-out crossover with the adaptive policies. If fewer than six comparable runs remain, the suite uses the original width of four and records the sample count.

The smoke prompts can also be replayed with `--target models/draft --draft models/draft` at a cap of 64. Use `--verify-width 7` for the fixed-width numerical control at K=4. `src/adaptive_numerics.py` replays a recorded smoke divergence from its real target forward calls and inspects the logits at the first position that differs. The same-model runs are numerical checks.

`bash src/run_adaptive_padded_confirmation.sh` tests the real model pair at a fixed verification width of seven on fresh prompts. The ordinary target reference and padded target reference run in the same process. The width controller profiles the padded target and chooses among 0, 2 and 4 draft tokens. Comparisons include both fixed draft widths, delayed fixed speculation, target-margin and layer gates, and cost-only and target-state versions of the width controller. Report exact agreement separately for the two target references.

`bash src/run_adaptive_alignment.sh` builds the output-head projection and screens its single-round payoff on the calibration and test prompts. The selected fit uses 16,384 seeded shared token rows and a ridge scale of 0.1. It had the lowest reconstruction error among four configurations compared on 1,024 separate token rows. This selection used checkpoint weights alone. Timing includes the extra target-side matrix-vector products. The script reuses the recorded fast-draft backend and its validation-selected fixed width if that suite has completed.

The alignment gate triggers a full request comparison if the synchronized held-out probes include at least 15 token-identical windows, activate drafting in 5–95% of those windows, and estimate speedup of at least 1.01× over target-only and 1.02× over the margin gate. The gate must also match the benefit of taking the first-round speculative action in every window. These criteria prioritize candidates for more expensive timing. An independent confirmation set is needed for a subsequent performance claim.

The width controller chooses among 0, 4, and 8 draft tokens before invoking the graph drafter. It divides the profiled round cost for each width and cache state by the expected number of committed tokens. Expected counts come from consecutive target–draft agreement on calibration continuations. We compare a pooled acceptance estimate with three-bin estimates indexed by target margin or by the output-head score. All three controllers share the same costs and action set. The fixed-width and profiled-bandit baselines run in the same held-out request block. Run `bash src/run_adaptive_width_policy.sh` after building the alignment projection and completing the fast-draft calibration. Run `bash src/run_adaptive_width_policy.sh eager` to repeat with 0, 2, and 4 draft tokens, separately profiled eager costs, and fixed-width controls at 2 and 4.

`bash src/run_adaptive_width_confirmation.sh` implements a follow-up screen. Require at least 15 jointly exact timing pairs with both the target and the validation-selected fixed width. A candidate must reach 1.02× over that fixed width on all paired runs and on the exact subset. It must also reach 1.01× over the target alone on the same exact outputs. A state-conditioned variant must reach 1.01× over the pooled controller in its separate joint exact comparison. These are screening criteria. The independent results determine what gain can be reported.

`bash src/run_adaptive_confirmation_probes.sh` profiles a single drafted round at multiple positions in a fresh prompt pool. It uses the validation-selected width for each backend and sets its thresholds on separate calibration windows. It also times a feature-computation ablation. The target-only and fixed-width policies each repeat their original action with every routing feature enabled. This measures the joint overhead of the extra readouts on unchanged actions.

`bash src/run_adaptive_phase.sh` tests a two-state filter on the fresh prompt pool at a 128-token cap. The states represent draft acceptance above or below the break-even count from the graph cost profile. Each completed target call supplies a current layer score. A speculative round also reveals acceptance. The transition estimate depends on how many tokens the previous round committed. All variants generate the first token alone and make one draft call immediately after it. Subsequent rounds start drafting only when the expected latency per committed token falls below the profiled target-only latency. The target-only-evidence and acceptance-only-evidence variants use the same costs, initial treatment, and transitions. This isolates the contribution of observing the target while the draft cache is idle. The filter reads the same frozen language models and keeps ordinary greedy verification.

`bash src/run_adaptive_long_cap.sh` uses the independent confirmation pool with a 256-token cap to measure sensitivity to the generation limit. In the K=4 128-token screen, all 14 target-only GSM8K runs that omitted the required final line reached the token cap. `src/adaptive_quality.py` evaluates that exact final-number format. It can also run the pinned HumanEvalFix tests with the repository's Linux seccomp worker. Install `rouge-score==0.1.2` and pass `--score-summaries` to compare against the pinned Spec-Bench references with stemmed ROUGE-L F1.

```bash
python -m pip install tokenizers==0.22.2 rouge-score==0.1.2
python src/adaptive_quality.py --rows runs/confirmation-long/observations.jsonl \
  --tokenizer models/target --data data --score-summaries --out runs/summary-math-quality.json
```

For official HumanEvalFix execution scoring, add `--score-code` on Linux with `libseccomp.so.2` available. The task metrics measure quality separately from token-sequence agreement.

### Build the adaptive report

Rebuild the timing figure from the saved crossover observations and compile the two-column manuscript with Tectonic.

```bash
python -m pip install matplotlib
python src/plot_adaptive_crossover.py --observations results/adaptive-4080/fast-draft-cross-over/observations.jsonl \
  --out paper/adaptive-runtime.pdf
(cd paper && tectonic adaptive-main.tex)
```

The optional `paper/team.tex` and `paper/contributions.tex` files supply the report authors and individual contribution statements.

### Inspect which draft widths can run

The graph width profile has an eight-token action in the high-score cold-cache bin. The initial pooled decision starts with four tokens, so the high-score cold bin is unavailable after that first draft call. The fresh phase block includes the same width schedules with a single target-only token first. This supplies a target score before the cache is initialized and exposes the cold-bin decision. Inspect the realized width counts before attributing an effect to draft-length selection.
