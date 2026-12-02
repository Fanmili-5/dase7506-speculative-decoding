# Can a small draft model speed up a larger language model?

DASE7506 course project on whether a smaller language model can help a larger one finish the same response sooner. The experiments reported here use Qwen3.5-0.8B to propose tokens for Qwen3.5-4B and compare request times and outputs with Qwen3.5-4B generating alone. Both models run on the same NVIDIA A100 PCIe 40 GB. The experiment uses text-only BF16 GGUF weights, one active request and native NVIDIA CUDA kernels in llama.cpp.

## Results

The completed study covers **three public benchmarks and 120 distinct natural prompts**: 32 translation/summarization prompts from Spec-Bench, 32 GSM8K arithmetic questions, and 56 Python repairs from HumanEvalFix (32 initial and 24 disjoint follow-up prompts). These produced **1,040 timed natural requests**. A further 24 copying-control requests and eight pilot requests are reported separately.

The clearest genuine gain occurred on the disjoint code repairs. With a 16-token draft, **12/24 questions finished sooner in both timing passes with exactly the same output**; the largest such speedup was 1.346×. Across all 24, pooled speedup was 0.966× (95% prompt-bootstrap interval 0.876–1.063). The result supports prompt-specific acceleration; it does not establish a reliable aggregate speedup. [Held-out measurements](results/holdout-summary.json) · [Full per-request data](results/holdout-analysis/paired.csv).

On the 32 translation and summarization prompts, all 384 assisted requests took longer than their matched target-only baseline. The wall-time ratio below is baseline time divided by assisted time. The baseline took 108.86 seconds over 128 timed requests.

| Maximum draft tokens | End-to-end speedup (95% prompt bootstrap) | Draft acceptance | Exact token matches | Post-first-token throughput |
|---:|---:|---:|---:|---:|
| Target only | 1.000× | — | 128/128 | 103.7 tokens/s |
| 2 | 0.432× (0.422–0.443) | 63.5% | 114/128 | 42.0 tokens/s |
| 4 | 0.437× (0.424–0.450) | 47.7% | 112/128 | 42.4 tokens/s |
| 8 | 0.404× (0.388–0.421) | 31.6% | 106/128 | 39.0 tokens/s |

A separate diagnostic used four highly repetitive copying prompts, each run twice per configuration. All proposals were accepted. At a draft length of eight, the time fell from 10.521 to 10.249 seconds (1.026×). At a length of four, the same control slowed to 0.806×. The copying results are excluded from the primary estimates.

[Paper (PDF)](paper/main.pdf) · [Per-request observations](results/analysis/paired.csv) · [Numerical summary](results/analysis/summary.json) · [Token fidelity audit](results/prefix-audit.csv) · [Hardware and software](results/environment.json)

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
cd paper
tectonic main.tex
```

Replace `results/raw` with `runs/main` to analyze a new execution. Confidence intervals resample the 32 distinct prompts within the four task/prompt-length strata and keep both caps and timing repetitions together. The exact-match comparison pairs outputs with the ordinary decoder for the same prompt, cap and repetition. Timing repetitions measure stability on this instance; they are not independent model or device samples.

The paper source accepts optional `paper/team.tex` (redefine `\teamname`) and `paper/contributions.tex` (add a contribution statement with each member's actual work).

The secondary copy diagnostic uses four generated prompts consisting of repeated words, numbers or delimiters. Its entire text generator is in `src/benchmark.py`. It was added after the pilot to test the high-agreement case, and is analyzed separately from the 32 benchmark prompts. To rerun it, pass `--diagnostic` and set `--out runs/diagnostic`. It measures 24 requests at a 128-token cap (four prompts, three policies and two timing passes). Use `python3 src/prefix_audit.py runs/main audit.csv` after a fresh execution to recover the first divergence from private local token dumps. The released prefix audit contains sequence lengths, common-prefix lengths and edit distances. Token edit similarity equals one minus Levenshtein distance divided by the longer sequence length. This measures fidelity to the target decoder rather than correctness against a human reference.

The GGUF vocabulary audit can be regenerated after installing the pinned engine's gguf-py dependencies (including NumPy). Use:

```bash
PYTHONPATH=external/llama.cpp/gguf-py python3 src/tokenizer_audit.py \
  models/Qwen3.5-4B-BF16.gguf models/Qwen3.5-0.8B-BF16.gguf tokenizer-audit.json
```

## Independent test sets

The follow-up uses 32 problems from [HumanEvalFix (Python), OctoPack](https://github.com/bigcode-project/octopack/tree/e17a8f6470264286bc6a52eb8263582083bf3bf6) and 32 from the [GSM8K official test split](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c). Questions are selected by the smallest SHA-256 values of a fixed salt and the public task ID (or original zero-based GSM8K question index). Every selected question is used, without filtering by output agreement or speed. The model sees the buggy Python function and docstring for repair, or the math question with a brief-answer instruction. Tests, solutions and reference numbers are never passed to generation.

Across the 32 independent Python repairs, the best pooled speedup in the extension was 0.768× at K = 8 (95% interval 0.622–0.893). Three of 32 prompts were faster in both timing repetitions with identical output. On GSM8K, K = 8 reached 0.616× (0.579–0.654) and did not win any paired request. Every configuration returned the correct number on 27/32 questions in each pass. [Extended results](results/transfer-summary.json) · [Per-request extension measurements](results/extension-analysis/paired.csv).

The extended benchmark retains the same server, models, precision, measurement endpoints, warm-ups and device. Each example runs with an output cap of 256 at K = 0, 4, and 8 twice in reversed configuration order (384 requests). K = 4 had the lowest latency in the primary natural workloads; K = 8 was the only configuration with a positive aggregate speedup in the copying diagnostic. K = 0 is the unassisted baseline. For GSM8K we additionally compare a numeric answer on the instructed final line with the official answer; a missing or truncated final line counts as incorrect. Numerical scores are descriptive of these prompts and output caps. HumanEvalFix is used as a code-repair workload; program test pass rates are outside these measurements.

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
