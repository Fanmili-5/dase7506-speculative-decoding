# Can a small draft model speed up a larger language model?

DASE7506 course project on whether a smaller language model can help a larger one finish the same response sooner. Qwen3.5-0.8B proposes tokens for two targets, Qwen3.5-4B and Qwen3.5-9B. We compare each assisted configuration with the same target generating alone. The cross-family check uses Llama 3.2 1B Instruct to draft for Llama 3.1 8B Instruct. All checkpoints run on the same NVIDIA A100 PCIe 40 GB. The experiment uses text-only BF16 GGUF weights, one active request and native NVIDIA CUDA kernels in llama.cpp.

## Results

The completed study covers **three public benchmarks and 144 distinct natural prompts**: 32 translation/summarization prompts from Spec-Bench, 32 GSM8K arithmetic questions, and 80 Python repairs from HumanEvalFix (32 initial and two disjoint groups of 24). We recorded **1,776 timed natural requests**: 1,040 with Qwen3.5-4B, 368 with Qwen3.5-9B, and 368 with Llama 3.1 8B. We recorded 24 additional copy requests, 80 fixed-length standalone timings and 11 pilot requests.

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
