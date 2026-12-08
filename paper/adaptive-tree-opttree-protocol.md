# OPT-Tree comparison on the same Qwen3 runtime

Compare the frozen draft-shape selector with the independent-drafter OPT-Tree
search from official commit `8102cb247990811298e3fe40b8dc21509b811fe6`.
Use the authors' `opt_classic/tree.py` directly from that checkout, including
its search, stopping rule, selected nodes and attention masks. The original
generation wrapper hard-codes a modified Llama implementation. The adapter
uses the existing Qwen3 tokenizer, BF16 model loader, draft cache and packed
target verification backend. It captures fixed-width draft frontier forwards
in CUDA Graphs as the two-branch selector does. Like the upstream generation
loop, it retains the stable prefix of the draft cache between rounds. Target
cache compaction, EOS handling and the strict response cap follow this
project's greedy executor. This is a Qwen3 port of the official search code.

Use the original Qwen3-0.6B, Qwen3-8B and Qwen3-14B checkpoints and the same
RTX 4080 SUPER instance. Use the original four-task, 120-prompt follow-up
cohort and a 192-token cap. Tune the OPT-Tree node count separately per target
over 6, 12, 24 and 60, with the upstream threshold 0.5 and maximum depth 10.
Select the count with the lowest total wall time per emitted token on the
existing disjoint 16-prompt calibration cohort. The 60-node point comes from
the authors' independent-drafter example. The six-node point matches our
seven-row target interface, which includes the root and six proposal slots.

Compare the frozen selector with the calibrated OPT-Tree budget and with the
six-node configuration. If calibration selects six, run that arm once.
Interleave two repeats per prompt with balanced rotations and reversed arm
order. Measure complete request time after warming, keeping model load,
tokenization and CUDA Graph capture outside timing. Report the paired wall
speed ratio and 95% prompt-bootstrap intervals, and the count and timing of
token-identical outputs. Report each task estimate and preserve all timings,
regardless of the direction of the result.

Score the saved continuations with the original MBPP, SVAMP, DialogSum and
SQuAD metrics after timing. Report paired differences descriptively, since
token disagreement and task-level quality shifts answer different questions.
