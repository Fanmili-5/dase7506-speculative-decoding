# Chain or Fork? Adaptive Speculative Decoding with DraftGap

DASE7506 project on speculative decoding during single-GPU inference. DraftGap starts with an early fork. In later rounds, it uses the confidence from the first draft forward to choose a chain or a fork. A separate experiment tests whether skipping a draft before that forward saves time. [Report PDF](paper/adaptive-main.pdf) · [Report source](paper/adaptive-main.tex) · [Overview figure](paper/draftgap-overview.pdf) · [Original tree study](paper/adaptive-tree-protocol.md) · [Original measurements](results/adaptive-tree) · [Dataset-transfer protocol](paper/adaptive-tree-transfer-protocol.md) · [Dataset-transfer measurements](results/tree-transfer) · [Follow-up measurements](results/tree-followup)

To reproduce the timing tables on CPU, follow the reduction commands in the [transfer archive](results/tree-transfer/README.md) and the [follow-up archive](results/tree-followup/README.md). The report uses the [IEEEtran](https://ctan.org/pkg/ieeetran) conference class. From the repository root, rebuild it with `(cd paper && tectonic adaptive-main.tex)`. Tectonic uses Times New Roman or TeX Gyre Termes, which is available as `fonts-texgyre` on Debian and Ubuntu. TeX Live users can also build with `latexmk -pdf adaptive-main.tex` inside `paper/`.

To rebuild the main-text figures and the absolute throughput and latency table from the archived runs, install `matplotlib==3.9.4` and run the following commands from the repository root. The policy key in the results archive is `drafter`.

```bash
python src/plot_draftgap_overview.py --out paper/draftgap-overview.pdf
python src/plot_draftgap_evidence.py --out-dir paper
```

The formal transfer test and follow-up controls contain 18,872 per-request timing records across the two targets, covering 366 distinct evaluation prompts. The records preserve generated token IDs, wall time and draft action counts for each request. Detailed `steps` sequences are archived for 702 pilot and smoke-test requests under [original measurements](results/adaptive-tree). The [8B](results/adaptive-tree/tree-frozen-probe-8b) and [14B](results/adaptive-tree/tree-frozen-probe-14b) fixed-prefix experiments record each tested action and its one-round timing. For a fresh diagnostic run, `src/adaptive_tree_study.py --trace` also saves the complete draft-round sequence.

## Reproduce the dataset-transfer experiment

The transfer study uses Qwen3-0.6B with Qwen3-8B and Qwen3-14B on one RTX 4080 SUPER with 32,760 MiB. Run the commands from the repository root on Linux with a CUDA 12.8-compatible NVIDIA driver and at least 50 GiB free for the downloaded checkpoints and outputs. The measured setup used Python 3.12, PyTorch 2.8.0+cu128 and Transformers 4.57.1. Both models stay in BF16. The MBPP unit tests use a subprocess with Linux `libseccomp.so.2`, delivered by the `libseccomp2` package on Debian and Ubuntu.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cu128
python -m pip install 'transformers==4.57.1' 'huggingface-hub==0.36.0' \
  'tokenizers==0.22.1' 'safetensors==0.6.2' 'rouge-score==0.1.2'
python src/fetch_adaptive_models.py models --include-14b
python src/prepare_tree_transfer.py --sources runs/transfer-sources --out runs/transfer-cohorts
python src/check_adaptive_tree.py
bash src/run_tree_transfer.sh 8b runs/transfer-cohorts
bash src/run_tree_transfer.sh 14b runs/transfer-cohorts
bash src/run_tree_sampling.sh runs/transfer-cohorts
```

The cohort script downloads MBPP, SVAMP, DialogSum and SQuAD and checks the source content hashes. It reconstructs the 16 calibration and 200 evaluation examples. Run the two target sizes sequentially. The analysis reads complete matched timing matrices from `runs/tree-transfer` and resamples whole prompts within dataset. Each output directory contains the selected questions, code hashes, observations and aggregate estimates. Score the outputs after the timing passes have finished.

```bash
for size in 8b 14b; do
  model=models/target
  if [[ "$size" == 14b ]]; then model=models/target14; fi
  result="runs/tree-transfer/test-$size"
  python src/score_tree_transfer.py "$result/observations.jsonl" \
    --prompts runs/transfer-cohorts/test.jsonl --tokenizer "$model/tokenizer.json" \
    --native "$(cat "runs/tree-transfer/native-width-$size.txt")" --out "$result/quality.json"
done
python src/adaptive_tree_tradeoff.py results/adaptive-tree > /tmp/dase7506-routing-tradeoff.json
```

The original confirmation manifests pin their historical source. To use the same source that generated the original runs, check out commit `842692e94285066c6fe4c777e338f6b703367f65`. The original observations also work with the current analysis scripts.

The direct comparisons of DraftGap with the ordinary target, tuned native chain, static early fork and native confidence stopping use the archived 200-prompt transfer data. Read `comparisons.<baseline>.drafter.all` for the all-request ratios and intervals.

```bash
for size in 8b 14b; do
  python src/adaptive_tree_summary.py "results/tree-transfer/test-$size/observations.jsonl" \
    --baselines ar fixed4 wide confidence_chain --out "/tmp/dase7506-static-controls-$size.json"
done
```

## Reproduce the routing controls

The [follow-up protocol](paper/adaptive-tree-followup-protocol.md) uses 120 new
prompts and reuses the original four-task transfer observations solely for
mixture calibration. Commit `588e5077060a87abc7fa288db1a108abbb9b9a47` records
the source hashes of the prior transfer runs. Run the controls on the same GPU
with the setup above. The study expects the earlier timings in
`results/tree-transfer` and writes new timings under `runs/tree-followup`.

```bash
python src/prepare_tree_transfer.py --sources runs/transfer-sources \
  --out runs/followup-cohorts --test-offset 50 --test-per-task 30
for size in 8b 14b; do
  bash src/run_tree_followup.sh "$size" runs/followup-cohorts
done
for size in 8b 14b; do
  model=models/target
  if [[ "$size" == 14b ]]; then model=models/target14; fi
  result="runs/tree-followup/test-$size"
  python src/profile_native_skip.py --target "$model" --prompts runs/followup-cohorts/test.jsonl \
    --out "runs/tree-followup/native-$size.json"
  python src/profile_feedback_assignment.py --target "$model" --prompts runs/followup-cohorts/test.jsonl \
    --out "runs/tree-followup/feedback-assignment-$size.json"
  python src/score_tree_transfer.py "$result/observations.jsonl" \
    --prompts runs/followup-cohorts/test.jsonl --tokenizer "$model/tokenizer.json" \
    --native fixed4 --out "$result/quality.json"
  python src/run_draft_mix_control.py --target "$model" --prompts runs/followup-cohorts/test.jsonl \
    --route "results/adaptive-tree/tree-profile-$size/route.json" \
    --calibration "results/tree-transfer/test-$size/observations.jsonl" \
    --out "runs/tree-followup/draft-mix-$size"
  python src/run_draft_mix_control.py --control cache_only --target "$model" \
    --prompts runs/followup-cohorts/test.jsonl \
    --route "results/adaptive-tree/tree-profile-$size/route.json" \
    --out "runs/tree-followup/cache-control-$size"
done
python src/analyze_matched_route.py results/adaptive-tree --out /tmp/dase7506-prefix-matched.json
```

## Reproduce the score-cost, sampling and longer-answer tests

The [robustness archive](results/tree-robustness) records the extra three-policy
greedy control, coupled sampling tests and the longer-output IFEval workload.
Use the same model checkpoints and runtime as the transfer tests. These
experiments keep the draft selector and its calibration frozen.

```bash
bash src/run_tree_robustness.sh runs/followup-cohorts/test.jsonl
mkdir -p runs/ifeval
curl -fL 'https://huggingface.co/datasets/google/IFEval/resolve/966cd89545d6b6acfd7638bc708b98261ca58e84/ifeval_input_data.jsonl' \
  -o runs/ifeval/input.jsonl
python src/prepare_tree_long.py runs/ifeval/input.jsonl --out runs/ifeval/long.jsonl
bash src/run_tree_long.sh runs/ifeval/long.jsonl
for size in 8b 14b; do
  model=models/target
  if [[ "$size" == 14b ]]; then model=models/target14; fi
  run="runs/tree-robustness/sampling-$size"
  python src/score_tree_transfer.py "$run/observations.jsonl" \
    --prompts runs/tree-robustness/sampling-prompts.jsonl \
    --tokenizer "$model/tokenizer.json" --native fixed4 --out "$run/quality.json"
done
```

The long-answer test uses the original instructions and checks timing and
token agreement. Its output length cap can truncate a response.

## Reproduce the OPT-Tree comparison

The [OPT-Tree protocol](paper/adaptive-tree-opttree-protocol.md) uses the
authors' independent-drafter search with the same Qwen3 checkpoints, prompts,
GPU and request timing as the draft-shape selector. The adapter uses the
authors' source checkout for tree search and this project's Qwen3 execution
backend. The [OPT-Tree archive](results/tree-opttree) includes all calibration
budgets, selected settings, timed requests and token agreement.

```bash
git clone https://github.com/Jikai0Wang/OPT-Tree.git runs/OPT-Tree
git -C runs/OPT-Tree checkout --detach 8102cb247990811298e3fe40b8dc21509b811fe6
bash src/run_tree_opttree.sh runs/OPT-Tree runs/followup-cohorts
for size in 8b 14b; do
  model=models/target
  if [[ "$size" == 14b ]]; then model=models/target14; fi
  run="runs/tree-opttree/$size/test"
  chosen=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["selected_opt_tree"])' "$run/manifest.json")
  python src/score_tree_transfer.py "$run/observations.jsonl" \
    --prompts runs/followup-cohorts/test.jsonl --tokenizer "$model/tokenizer.json" \
    --reference "$chosen" --native opttree6 --out "$run/quality.json"
done
```

## Reproduce the SVIP comparison

The [SVIP protocol](paper/adaptive-tree-svip-protocol.md) implements the
published entropy stopping rule from Zhang et al. (EMNLP 2025) using the
same pretrained models and CUDA Graph draft backend. The comparison uses
the shared follow-up calibration and test cohorts. The [SVIP archive](results/tree-svip)
includes calibration timings, held-out timings, token agreement and quality.

```bash
bash src/run_tree_svip.sh runs/followup-cohorts
```

The earlier RTX 4080 SUPER study measures when a small drafter repays its runtime cost. It includes fixed widths, target-side logit and hidden-state controls, a warmed CUDA Graph crossover, and the fixed-verifier-shape experiment. [Earlier setup and protocol](paper/adaptive-protocol.md) · [Earlier adaptive measurements](results/adaptive-4080)

The earlier A100 study compares ordinary generation with an external small-model drafter across translation, summarization, arithmetic and Python repair. It varies draft length, output cap and target checkpoint, and compares three model pairs across all four tasks at a common draft length and output cap.

[Report](paper/main.pdf) · [Cross-workload overview](paper/workload-table.tex) · [Qwen 4B/9B comparison](results/target-comparison.json) · [Cross-family comparison](results/transfer-replication.json) · [Functional scores](results/code-quality/summary.json)

## Earlier A100 experiments against target-only decoding

At the common K=8 and 256-token output cap, seven of 12 model-task comparisons were slower and three were faster by pointwise 95% paired prompt-bootstrap intervals. The other two intervals included parity. The three clear speedups were Qwen 9B on Python repair and Llama 8B on Python repair and summarization. [All 12 comparisons](paper/workload-table.tex)

The study covers **three public benchmarks and 144 distinct natural prompts**: 32 translation/summarization prompts from Spec-Bench, 32 GSM8K arithmetic questions, and 80 Python repairs from HumanEvalFix (32 initial and two disjoint groups of 24). We recorded **2,032 timed natural requests**, including 1,040 with Qwen3.5-4B, 496 with Qwen3.5-9B and 496 with Llama 3.1 8B. We recorded 24 additional copy requests, 80 fixed-length standalone timings and 11 pilot requests.

The official Python tests give the same pass/fail outcome for ordinary and assisted decoding on every paired request in this sample. On the shared 24 repairs, Qwen 9B passes 14 and Llama 8B passes 17 at the 256-token limit. With a 512-token limit, both Llama modes pass 21/24. Across those 24 questions the longer-cap speedup is **1.651×** (95% prompt-bootstrap interval **1.574–1.736**), or **1.639×** on pairs where both programs pass. The audit covers 816 timed responses and 157 distinct problem/answer combinations. [Functional test scores](results/code-quality/summary.json) · [Raw longer-output timings](results/llama-code-long).

On the 24 Python repairs, the same 16-token draft reached **1.307×** pooled speedup for 9B (95% prompt-bootstrap interval **1.202–1.416**), versus **0.966×** for 4B (0.876–1.063). The 9B workload fell from 143.81 to 110.02 seconds. Twenty of 24 questions finished faster with exact outputs in both passes, versus 12/24 for 4B. The 9B result on the 44/48 token-identical pairs was 1.315×. [Target comparison](results/target-comparison.json) · [Paired code requests](results/9b-code-analysis/paired.csv).

In a further 24 Python repairs selected before timing, the 16-token 9B configuration reached **1.350×** (95% interval **1.247–1.452**). Total time fell from 136.88 to 101.38 seconds. All 48 paired outputs were identical and 22/24 questions won in both timing passes. [Independent 9B requests](results/9b-code-confirmation-analysis/paired.csv).

On the same 32 GSM8K arithmetic questions, the eight-token draft yielded 0.717× (95% interval 0.581–0.855) for 9B and 0.616× for 4B. Both 9B modes scored 26/32 in both passes. The separate fixed-length control measured 4.32, 9.50 and 14.47 ms per generated token with 0.8B, 4B and 9B running alone. At a 16-token draft limit, code acceptance was 75.9% for 4B and 74.8% for 9B.

With Llama 1B drafting, the 8B target reached **1.749×** on the same code cohort with an eight-token draft (95% interval **1.641–1.866**). The exact-output subset reached 1.764×. On the math sample the point estimate was 1.269×, with a 95% interval of 0.874–1.775. Both Llama configurations scored 28/32 in both passes. [Cross-family results](results/transfer-replication.json).

With the 4B target on the 32 translation and summarization prompts, all 384 assisted requests took longer than their matched target-only baseline. The wall-time ratio below is baseline time divided by assisted time. The baseline took 108.86 seconds over 128 timed requests.

| Maximum draft tokens | End-to-end speedup (95% prompt bootstrap) | Draft acceptance | Exact token matches | Post-first-token throughput |
|---:|---:|---:|---:|---:|
| Target only | 1.000× | — | 128/128 | 103.7 tokens/s |
| 2 | 0.432× (0.422–0.443) | 63.5% | 114/128 | 42.0 tokens/s |
| 4 | 0.437× (0.424–0.450) | 47.7% | 112/128 | 42.4 tokens/s |
| 8 | 0.404× (0.388–0.421) | 31.6% | 106/128 | 39.0 tokens/s |

A separate diagnostic used four highly repetitive copying prompts, each run twice per configuration. All proposals were accepted. At a draft length of eight, the time fell from 10.521 to 10.249 seconds (1.026×). At a length of four, the same control slowed to 0.806×. The copying results are excluded from the primary estimates.

[Paper (PDF)](paper/main.pdf) · [Per-request observations](results/analysis/paired.csv) · [Numerical summary](results/analysis/summary.json) · [Token fidelity audit](results/prefix-audit.csv) · [Hardware and software](results/environment.json)

## Calibrate the draft switch

The selector uses the application task and model pair before generation. It enables K=8 when the one-sided bootstrap bound on savings clears a five-point margin. It defaults to K=0 for unfamiliar cells. In retrospective four-fold replay, the primary eight-prompt rule used 935.0 s compared with 1,049.8 s for ordinary decoding and 949.0 s for the calibrated per-model fixed mode. Requests slowing by over 10% fell from 18 to six relative to the per-model policy. The advantage in total wall time against that policy varied with calibration splits. [Replay protocol](paper/routing-protocol.md) · [Summary](results/routing/summary.json) · [Every paired decision](results/routing/decisions.csv)

The commands below reproduce the replay and the paper table from archived timings, then build a profile and query the rule.

```bash
python3 src/route_draft.py replay results results/routing --table paper/routing-table.tex
python3 src/route_draft.py fit results /tmp/draft-profile.json
python3 src/route_draft.py decide /tmp/draft-profile.json llama8 humanevalfix
```

For the inference client, supply a prompt text file and two already-warmed local llama.cpp servers using the same target and template. One server runs ordinary decoding. The other uses the corresponding external draft at K=8. Use the original precision and serving settings when reusing the profile.

```bash
python3 src/route_draft.py infer /tmp/draft-profile.json qwen9 humanevalfix prompt.txt \
  --ordinary-port 18742 --draft-port 18743
```

Each call returns the chosen draft limit, generated text and request timings. The two-endpoint client is a reference for integration. The released measurements replay the two modes from their isolated runs. A live latency measurement must charge dispatch, worker co-residency and switching if applicable.

## Route during generation

The adaptive-decoding implementation lets the target decide at each generation round whether to call its external draft model. It includes final-margin, intermediate-layer, hidden-state and output-head signals, a catch-up audit, fixed speculative decoding, acceptance history, a sliding-window bandit and a finite-horizon controller. The [adaptive protocol](paper/adaptive-protocol.md) gives the pinned checkpoint and data setup, calibration and held-out splits, timing controls, and exact-token checks. The [workshop report source](paper/adaptive-main.tex) describes the separate RTX 4080 SUPER measurements from the PyTorch executor.

## Reproduce the measurements

The reference machine has Ubuntu 22.04, CUDA Toolkit 12.8, driver 595.71.05 and Python 3.12.3. Install Git, curl, CMake, a C++ compiler, the CUDA toolkit with nvcc, and Python 3. The benchmark uses only the Python standard library. Reserve about 20 GB of disk space plus temporary build space. From the repository root run:

```bash
export PATH=/usr/local/cuda/bin:$PATH
bash src/setup.sh
python3 src/benchmark.py --server build/bin/llama-server \
  --target models/Qwen3.5-4B-BF16.gguf --draft models/Qwen3.5-0.8B-BF16.gguf \
  --data data/questions.jsonl --out runs/main
```

For the eight-request compatibility check, add `--pilot` and change the output directory to `runs/pilot`. An interrupted block must be archived before that block is rerun. Completed blocks are skipped on restart. Use an idle GPU and keep its device configuration constant throughout.

The setup script downloads the pinned [llama.cpp source](https://github.com/ggml-org/llama.cpp/tree/7d58ebd90fb169f49ef5c55c953ef8c8e1413096), the [Spec-Bench questions](https://github.com/hemingkx/Spec-Bench/blob/fd2c1cd7d2201ef71db4c5f4e455008f017967bf/data/spec_bench/question.jsonl), and the [0.8B](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF) and [4B](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) text GGUFs from the Unsloth ModelScope mirrors. SHA-256 values in `data/checksums.txt` identify the exact files. For restricted networks, transfer those same files from an accessible mirror and verify their hashes. Reuse of upstream data and models is governed by their original licenses.

## What is timed

Within each of the translation and summarization tasks, take the 20 shortest and 20 longest first-turn prompts by Unicode string length. A deterministic hash picks eight per pool, giving 32 unique prompts. Token counts are measured at runtime. Each prompt is timed with output caps of 64 and 256, natural end-of-generation stopping, no-thinking chat formatting, greedy decoding, a fixed context capacity of 4096, and no prompt cache. Each method processes the same token IDs. The two repetitions reverse the order of the four server configurations. Prompt order is shuffled within each repetition and held constant across configurations.

The client times a streamed, pretokenized request over loopback to the final completion event. Tokenization, model loading and health checks occur outside this interval. Time to first token ends at the first token-ID event. Post-first-token throughput counts streamed IDs after the first, divided by the elapsed time between the first and last token events. Speculative acceptance is the sum of accepted draft tokens divided by the sum proposed. Per-request SHA-256 of generated token IDs permits exact output comparison without copying benchmark texts into the repository. GPU-level memory is sampled every 500 ms with nvidia-smi. It measures device memory usage, including resident models, workspaces and KV/recurrent state. A pretokenized prompt runs through the target each time; `prompt_n` and `input_tokens` in the raw rows can be compared to check this.

## Reproduce the analysis and the paper

The released JSONL files contain one row per timed request and the accompanying CSV traces contain device-wide memory, clocks, power and utilization samples. To regenerate the aggregate tables from the published observations:

```bash
python3 src/analyze.py results/raw results/analysis
python3 -m pip install reportlab
python3 src/analyze.py results/diagnostic results/diagnostic-analysis
python3 src/analyze.py results/extension results/extension-analysis
python3 src/analyze.py results/code-holdout results/holdout-analysis
python3 src/summarize_transfer.py results/extension-analysis paper/transfer-table.tex results/transfer-summary.json
python3 src/holdout_summary.py results/holdout-analysis results/holdout-summary.json paper/holdout-table.tex
python3 src/make_figures.py results/analysis/summary.json paper/speedup.pdf --diagnostic results/diagnostic-analysis/summary.json --extension results/extension-analysis/summary.json
python3 src/make_tables.py results/analysis/summary.json paper/measurements.tex
python3 src/summarize_workloads.py results results/matched-workloads > results/matched-workloads/summary.json
python3 src/make_tables.py --workload-overview results paper/workload-table.tex
python3 src/make_tables.py --text-metrics results/matched-workloads/summary.json paper/text-metrics.tex
tectonic paper/main.tex
```

Replace `results/raw` with `runs/main` to analyze a new execution. Confidence intervals resample the 32 distinct prompts within the four task/prompt-length strata and keep both caps and timing repetitions together. The exact-match comparison pairs outputs with the ordinary decoder for the same prompt, cap and repetition. Timing repetitions measure stability on this instance; they are not independent model or device samples.

The paper source accepts optional `paper/team.tex` (redefine `\teamname`) and `paper/contributions.tex` (add a contribution statement with each member's actual work).

The secondary copy diagnostic uses four generated prompts consisting of repeated words, numbers or delimiters. Its entire text generator is in `src/benchmark.py`. It was added after the pilot to test the high-agreement case, and is analyzed separately from the 32 benchmark prompts. To rerun it, pass `--diagnostic` and set `--out runs/diagnostic`. It measures 24 requests at a 128-token cap (four prompts, three policies and two timing passes). Use `python3 src/prefix_audit.py runs/main audit.csv` after a fresh execution to recover the first divergence from private local token dumps. The released prefix audit contains sequence lengths, common-prefix lengths and edit distances. Token edit similarity equals one minus Levenshtein distance divided by the longer sequence length. This measures fidelity to the target decoder rather than correctness against a human reference.

The GGUF vocabulary audit can be regenerated after installing the pinned engine's gguf-py dependencies (including NumPy). Use:

```bash
PYTHONPATH=external/llama.cpp/gguf-py python3 src/tokenizer_audit.py \
  models/Qwen3.5-4B-BF16.gguf models/Qwen3.5-0.8B-BF16.gguf tokenizer-audit.json
```

## Matched translation and summarization

At K=8 and a 256-token cap, Qwen 9B reached 0.674× on translation and 0.511× on summarization. Llama 8B reached **1.189×** on summarization (95% interval 1.150–1.236), or 1.193× on the 24 token-identical pairs. Its translation interval included parity (1.036×, 0.946–1.125). Qwen 9B used exactly the same input token sequences as the archived Qwen 4B controls.

Use the same 16 translation and 16 summarization prompts with the Qwen 9B and Llama 8B checkpoints, each paired with its earlier external draft model. Keep the 256-token cap and compare the target alone to K=8 in two reversed-order timing passes. The reducer checks prompt IDs, request order, length strata, full prefill and within-target prompt token hashes against the original 4B archive. The same source prompts are templated separately for Qwen and Llama. Bootstraps resample questions within each length stratum and retain both timing passes. [Frozen protocol](paper/matched-workload-protocol.md) · [Results and metrics](results/matched-workloads/summary.json)

After downloading the models described below, repeat inference on a single idle A100:

```bash
for family in qwen llama; do
    python3 src/matched_workloads.py --family "$family" --server build/bin/llama-server \
      --models models --data data/questions.jsonl --out "runs/matched-workloads/$family"
done
python3 src/summarize_workloads.py results runs/matched-workloads
```

This analysis reuses the 256-token Qwen 4B slice already in `results/raw`. To use all fresh observations, run `src/benchmark.py` with the 4B target, then place those results in a `raw` subdirectory of the first directory passed to the reducer. Each raw record archives timing and output hashes. UTF-8 token reconstruction is verified against the same streamed text outside the timed interval.

## Independent test sets

The follow-up uses 32 problems from [HumanEvalFix (Python), OctoPack](https://github.com/bigcode-project/octopack/tree/e17a8f6470264286bc6a52eb8263582083bf3bf6) and 32 from the [GSM8K official test split](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c). Questions are selected by the smallest SHA-256 values of a fixed salt and the public task ID (or original zero-based GSM8K question index). Every selected question is used, without filtering by output agreement or speed. The model sees the buggy Python function and docstring for repair, or the math question with a brief-answer instruction. Tests, solutions and reference numbers are never passed to generation.

Across the 32 independent Python repairs, the best pooled speedup in the extension was 0.768× at K = 8 (95% interval 0.622–0.893). Three of 32 prompts were faster in both timing repetitions with identical output. On GSM8K, K = 8 reached 0.616× (0.579–0.654) and did not win any paired request. Every configuration returned the correct number on 27/32 questions in each pass. [Extended results](results/transfer-summary.json) · [Per-request extension measurements](results/extension-analysis/paired.csv).

The extended benchmark retains the same server, models, precision, measurement endpoints, warm-ups and device. Each example runs with an output cap of 256 at K = 0, 4, and 8 twice in reversed configuration order (384 requests). K = 4 had the lowest latency in the primary natural workloads; K = 8 was the only configuration with a positive aggregate speedup in the copying diagnostic. K = 0 is the unassisted baseline. For GSM8K we additionally compare a numeric answer on the instructed final line with the official answer; a missing or truncated final line counts as incorrect. Numerical scores are descriptive of these prompts and output caps. The functional audit below grades the returned repairs with the official unit tests.

```bash
python3 src/fetch_extension.py data
python3 src/extension.py --server build/bin/llama-server \
  --target models/Qwen3.5-4B-BF16.gguf --draft models/Qwen3.5-0.8B-BF16.gguf \
  --data-dir data --out runs/extension
python3 src/analyze.py runs/extension runs/extension-analysis
python3 src/prefix_audit.py runs/extension runs/extension-prefix.csv
```

On the independent tests the runner also hashes the delivered UTF-8 text. If the number of streamed token IDs differs from the engine count, a non-streaming replay after the timing interval retrieves the full IDs. Its text must match the original request byte for byte and its token count must agree; otherwise the block fails. The raw field `audited_replay` identifies these cases. The 512 primary observations all had matching streamed and engine counts.

A prespecified follow-up after the first code-repair pass uses the next 24 Python task IDs in the same hash order (ranks 33–56), with no overlap with the first 32. It asks whether doubling the draft length to 16 improves on 8 and on unassisted generation. Run the same extension command with `--code-holdout --out runs/code-holdout`. The 256-token cap, A100, BF16 engines, prompt template, warm-up and reversed-order timing scheme remain identical. This adds 144 measured requests. It is a separate holdout, not part of the original Spec-Bench estimate.

## Compare 4B and 9B targets with the same 0.8B draft

Keep the original GPU, BF16 weights, engine binary, context length, prompt template, sampler and 256-token output cap. Use the original 24 held-out code repairs at draft limits 8 and 16 and the original 32 arithmetic problems at limit 8. Each target has its own unassisted baseline. Each setting runs twice, with the server order reversed in the second pass. This adds 272 timed requests on the same 56 prompts. Target sizes are measured in separate sessions. A different target can generate a different continuation even on the same prompt. Output equality is therefore evaluated within each target. The comparison script also checks prompt-token hashes across targets.

Run the original setup and fetch the independent test data, then download the extra [text-only BF16 GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/blob/main/Qwen3.5-9B-BF16.gguf). Allow an additional 18 GB of disk space. From the repository root, run these commands in Bash.

```bash
curl -fL --retry 3 https://www.modelscope.cn/models/unsloth/Qwen3.5-9B-GGUF/resolve/master/Qwen3.5-9B-BF16.gguf -o models/Qwen3.5-9B-BF16.gguf
sha256sum --check data/9b-checksum.txt
args=(--server build/bin/llama-server --target models/Qwen3.5-9B-BF16.gguf --draft models/Qwen3.5-0.8B-BF16.gguf --data-dir data)
python3 src/extension.py "${args[@]}" --code-holdout --out runs/9b-code
python3 src/extension.py "${args[@]}" --math-only --out runs/9b-math
python3 src/standalone.py --server build/bin/llama-server --models models --data-dir data --out runs/standalone
```

The separate standalone control measures the engine decode time of each model on the first four questions in each selected cohort. It forces 64 generated tokens per request and reverses model order on the second pass. The 48 control requests are excluded from the workload results. The control estimates the single-model cost of a generation step. It does not measure target verification inside an assisted request.

To regenerate the comparison from the published raw rows, run:

```bash
python3 src/analyze.py results/9b-code results/9b-code-analysis
python3 src/analyze.py results/9b-math results/9b-math-analysis
python3 src/compare_targets.py results results/target-comparison.json paper/targets-table.tex
```

For a new run, substitute `runs` for the input root after generating all four paired cohorts in `runs/code-holdout`, `runs/extension`, `runs/9b-code` and `runs/9b-math`, plus the standalone control. The cross-target interval resamples the same question IDs jointly and keeps both repetitions. It quantifies prompt variation under these two sessions on this machine.

## Independent Qwen confirmation and cross-family Llama replication

The Qwen confirmation runs Qwen3.5-9B with no draft and with a 16-token limit, on HumanEvalFix Python hash ranks 57–80. These 24 questions are disjoint from both earlier Python cohorts. The Llama replication keeps the original 24 code prompts and 32 math prompts and repeats exactly the same configuration grid as the 9B run. It uses Llama 3.2 1B Instruct to draft for Llama 3.1 8B Instruct. Both use their published BF16 GGUF files. Source questions are shared across families. Prompts are formatted with each family's own instruction delimiters. Each assisted request has a paired baseline of the same target model and the same input token sequence.

```bash
qwen=(--server build/bin/llama-server --target models/Qwen3.5-9B-BF16.gguf --draft models/Qwen3.5-0.8B-BF16.gguf --data-dir data)
python3 src/extension.py "${qwen[@]}" --code-confirmation --out runs/9b-code-confirmation
for model in Llama-3.2-1B-Instruct Llama-3.1-8B-Instruct; do
    file="$model-BF16.gguf"
    curl -fL --retry 3 "https://huggingface.co/unsloth/$model-GGUF/resolve/main/$file" -o "models/$file"
done
sha256sum --check data/llama-checksums.txt
llama=(--server build/bin/llama-server --target models/Llama-3.1-8B-Instruct-BF16.gguf --draft models/Llama-3.2-1B-Instruct-BF16.gguf --data-dir data --chat-template llama)
python3 src/extension.py "${llama[@]}" --code-holdout --out runs/llama-code
python3 src/extension.py "${llama[@]}" --math-only --out runs/llama-math
python3 src/standalone.py --llama --server build/bin/llama-server --models models --data-dir data --out runs/llama-standalone
python3 src/check_transfer.py results results/transfer-replication.json paper/llama-table.tex
```

Use the published [Llama 3.1 and 3.2 instruction format](https://dev.meta.ai/llama/docs/model-cards-and-prompt-formats/llama3_1). Reserve about 19 GB of additional disk space for the two Llama files. The optional `--smoke-test` schedules one code prompt in each setting and needs a separate output directory. The two Llama checkpoints also use the same fixed-64-token standalone workload as Qwen, with 32 timing requests. To regenerate per-request comparisons from complete runs, pass each run directory to `src/analyze.py` as described above.

## Do the faster repairs pass the tests?

The accuracy audit uses the `test` field from the pinned [HumanEvalPack Python split](https://huggingface.co/datasets/bigcode/humanevalpack). For each response it runs the first Python-tagged or untagged fenced block, or the whole response if no such fence appears. An open fence extends to the end of the response. The submitted code must define the requested function. The harness supplies any original question helpers needed by the official tests in a separate namespace. Syntax errors, exceptions, failed assertions and timeouts count as failures. Both timing passes are scored and displayed separately in the JSON. The table also reports latency on the subset where both modes pass.

Rebuild the paper table and verify score-to-timing hashes on any machine using the published per-response scores and timing rows. This step requires only Python's standard library.

```bash
python3 src/summarize_repairs.py results --table paper/repair-quality-table.tex > results/code-quality/summary.json
```

On Linux with Python 3.10+ and the system library `libseccomp.so.2`, the following two commands independently execute the official tests on the archived answers. They need no GPU, model weights or third-party Python packages. The [answer archive](results/code-quality/answers.jsonl) contains one delivered response per unique problem/text pair. The [HumanEval](results/code-quality/LICENSE-HumanEval.txt) and [OctoPack](results/code-quality/LICENSE-OctoPack.txt) notices cover portions originating in the public problems.

```bash
python3 src/fetch_extension.py data
python3 src/score_repairs.py --data data --verify-archive results/code-quality
```

The longer-cap analysis files can be regenerated with `python3 src/analyze.py results/llama-code-long results/llama-code-long-analysis`. To repeat the longer-output experiment, use the same `llama` shell array as above. This holds all 24 inputs fixed, raises the cap from 256 to 512 and repeats ordinary generation and K = 8 in reversed order after warm-up.

```bash
python3 src/extension.py "${llama[@]}" --code-length-check --out runs/llama-code-long
```

To rerun the official tests on fresh generations, keep the `*.tokens.private` files from the six Python runs (`extension`, `code-holdout`, `9b-code`, `9b-code-confirmation`, `llama-code` and `llama-code-long`). The scorer on Linux uses Python 3.10+, `libseccomp.so.2` (Ubuntu package `libseccomp2`), and the pinned engine's `gguf-py` package. The scoring pass uses CPU. Every token sequence and detokenized UTF-8 response must match the original timing record's SHA-256 before scoring. A fresh isolated worker executes each distinct question/response with fixed seed 7506, a two-second CPU allowance and a five-second wall limit. Canonical and buggy reference functions serve as positive and negative controls.

```bash
python3 -m pip install ./external/llama.cpp/gguf-py
python3 src/score_repairs.py --runs runs --data data --models models --out runs/code-quality
python3 src/summarize_repairs.py runs --table paper/repair-quality-table.tex > runs/code-quality/summary.json
```

## Appendix experiments on Python repair

On the separate code follow-up, Qwen3.5-9B with lookup alone finished in 86.0 s versus 117.7 s with lookup and its 0.8B drafter. All 64 paired outputs were token-identical. Llama's initial estimate was uncertain; the short-block replication gave 1.265× (1.208–1.327). In a second test on 24 new repairs, a source marker with client restoration sped up Qwen delivery by 1.742× while passes fell from 21 to 19. Llama slowed to 0.897×. [Lookup results](results/factorial/summary.json) · [Marker results](results/marker/summary.json)

The 32 HumanEvalFix Python IDs are ranks 81–112 in the same salted hash order as the earlier work. Each family ran four policies (target only, independent neural draft, n-gram lookup, lookup plus neural), with and without docstring restoration, on the same prompts in two reversed timing passes. The neural draft limits are K=8 for Llama 1B/8B and K=16 for Qwen 0.8B/9B. Both use a 512-token generation budget. The original and normalized code-answer notices are in [the archive](results/code-quality/LICENSE-OctoPack.txt) and the [HumanEval license](results/code-quality/LICENSE-HumanEval.txt).

**Rebuild the evidence from the release.** Python 3.10+ is sufficient for numerical reduction. Install ReportLab for the vector figure and Tectonic for the PDF. No GPU is needed for these steps.

```bash
python3 src/analyze_factorial.py results/factorial --tables paper > results/factorial/summary.json
python3 -m pip install reportlab
python3 src/plot_factorial.py results/factorial/summary.json paper/factorial-speed.pdf
tectonic paper/main.tex
```

To re-execute the official tests on the exact archived responses, use Linux, Python 3.10+ and the system library `libseccomp.so.2` (Ubuntu package `libseccomp2`). The first command fetches the public data and verifies its published checksum.

```bash
python3 src/fetch_extension.py data
python3 src/factorial_score.py --archive results/factorial --data data
```

**Run the supplementary HumanEval+ check.** The official OriginFmt release contains expanded inputs and expected outputs for the same functions. The archived expanded checks ran under CPython 3.12.3 with NumPy 2.3.2 on Linux. Each source ID, entry-point name, artifact hash and canonical repair are checked before interpreting scores. The test worker allows 12 CPU seconds per program on the larger case lists. Python/39 (prime Fibonacci) uses 60 CPU seconds for every model output and both references. The original 12-second limit changed a verdict for identical code on repeat; both 12-second checks are retained in the [timing-limit audit](results/marker/prime-fib-budget.json). `--verify` checks the rerun against released verdicts.

```bash
python3 -m pip install numpy==2.3.2
curl -fL https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus-OriginFmt.jsonl.gz -o /tmp/HumanEvalPlus-OriginFmt.jsonl.gz
python3 src/evalplus_factorial.py --data data --archive results/factorial --bundle /tmp/HumanEvalPlus-OriginFmt.jsonl.gz --verify
```

**Rerun inference.** Follow the pinned CUDA build and model download instructions below for the two Qwen and two Llama GGUF files, checking their hashes. Use one otherwise idle A100 PCIe 40 GB for comparable timings. Each block warms the server, interleaves the full and restored prompts, then saves the streamed response, token hash, timing and GPU telemetry. A separate directory avoids confusing partial runs with the release. On Linux, the last command archives the timings, deduplicates answers and scores the delivered code plus both offline reconstruction ablations.

```bash
for family in llama qwen; do
    python3 src/factorial.py --server build/bin/llama-server --models models --data data \
        --family "$family" --out "runs/factorial/$family"
done
python3 src/factorial_score.py --data data --runs runs/factorial --archive runs/factorial-release
python3 src/analyze_factorial.py runs/factorial-release
```

To verify the motivating docstring character share on the earlier passing outputs, run `python3 src/repair_overlap.py data results/code-quality`. The short-block sensitivity check is triggered once for a family if its two original full-output lookup / hybrid timing ratios lie on opposite sides of one. The planned follow-up and trigger are in [the timing-order protocol](paper/order-check-protocol.md). Recompute the replication from released blocks with `python3 src/analyze_order.py results/factorial-order results/factorial`. To rerun it after the four-decoder experiment, use `python3 src/order_check.py --server build/bin/llama-server --models models --data data --runs runs/factorial --out runs/factorial-order`.

The full-format controls use the stock engine. Our output intervention keeps the buggy function and specification in the request, asks for the implementation with its entry-point docstring omitted, and restores that value from the input. Timing includes extraction and restoration and excludes offline grading. `before_*` fields score the same raw answer before restoration. `normalized_*` fields apply the same restorer to both full and compact answers as a secondary quality check. Exact docstring matching compares the value of the entry-point literal in the syntax tree, including whitespace; normalized matching is also reported. The main-text results above use different cohorts.

## Independent source-marker test

The first held-out study found that the omit instruction often left the source docstring in the model's reply. The [follow-up protocol](paper/marker-protocol.md) fixes 24 further unmeasured Python problems, hash ranks 113–136. An explicit marker replaces the docstring in the displayed buggy function; the original specification is supplied separately in the same input. Full-function generation, the original omit instruction and the marker all use the **same** final restorer. The decoder is fixed per family from the previous full-format grid. All three arms are interleaved in a single server block per pass. Prompt construction and restoration are charged to delivery time.

```bash
python3 src/analyze_marker.py results/marker --table paper/marker-table.tex > results/marker/summary.json
python3 src/marker_score.py --data data --archive results/marker
python3 src/evalplus_factorial.py --data data --archive results/marker --bundle /tmp/HumanEvalPlus-OriginFmt.jsonl.gz --verify
```

To collect fresh observations run `python3 src/source_marker.py --server build/bin/llama-server --models models --data data --out runs/marker`, then `python3 src/marker_score.py --data data --runs runs/marker --archive runs/marker-release`. Run the expanded scorer on that directory without `--verify` to create its expanded verdicts before reducing the new observations. Both archives retain expanded-suite results even when the two published reference implementations disagree. The `reference_compatible` flag supports separate analyses on programs whose original benchmark canonical solution passes the expanded tests. Each expanded-suite canonical implementation is checked as a positive control. The released OriginFmt test for Python/32 incorrectly unpacks a scalar root. It fails its own reference, so all model outputs on that item are explicitly unscored on Plus. Original HumanEvalFix tests still cover the item. On the 23 scorable new tasks, Qwen changed from 19 expanded passes (full) to 18 (marker) and Llama from 15 to 16. On the 20 tasks where both reference implementations passed the expanded fixture, the same changes were 18 to 17 and 14 to 15. Two independent full rescoring runs using the final limits were byte-identical on per-request scores and reference controls.
