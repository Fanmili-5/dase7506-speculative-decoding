# SVIP on the shared Qwen3 executor

Compare the frozen selector with the entropy stopping rule in Algorithm 1
and Eq. 7 of Zhang et al. (EMNLP 2025). SVIP proposes an ordinary greedy chain.
After proposing a token, it stops drafting if the square root of the Shannon
entropy of that token's draft distribution exceeds the threshold. Keep the
stopping token in the proposal. Use FP32 entropy on the unscaled draft logits
and native causal verification. The same pretrained Qwen3-0.6B drafter,
existing output head, CUDA Graphs for single-row draft forwards, and BF16
Qwen3-8B and Qwen3-14B targets serve both methods. The maximum draft length
is 40, following the paper, subject to the shared 192-token output cap.

Use the paper's threshold grid of 0.2, 0.3, 0.4 and 0.5. On the existing
disjoint 16-prompt calibration set, choose the threshold that minimizes total
wall time per emitted token for each target. Interleave the selected SVIP
variant and the unchanged shape selector on the same 120 held-out prompts,
with two repetitions per prompt on the same RTX 4080 SUPER. Report all-request
speed and agreement-conditioned speed with within-task prompt bootstraps.
Record the realized draft lengths, per-task timings and output quality. This
experiment evaluates the published stopping rule in the existing greedy,
short-answer protocol. SVIP's long-context setting is evaluated separately in
the source paper.
