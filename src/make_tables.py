"""Build the workload overview or Spec-Bench table from archived analyses."""
import argparse
import json
from pathlib import Path


def build(summary):
    lines = [r'\begin{table}[t]\centering\small\setlength{\tabcolsep}{4pt}',
             r'\caption{Spec-Bench performance pooled over prompts, output caps and timing repetitions. Speed is the paired end-to-end speedup. Decode is streamed tokens per second after the first token. Memory is peak sampled device usage in GiB.}',
             r'\label{tab:main}',
             r'\begin{tabular}{lrrrr}\toprule',
             r'Mode & Speed & Decode & TTFT (ms) & Memory \\ \midrule']
    for k,row in summary['overall'].items():
        label='Target only' if k=='0' else '$K='+k+'$'
        mem=max(summary['peak_mib'][k])/1024
        lines.append(f"{label} & {row['speed']:.2f} & {row['decode_tps']:.1f} & "
                     f"{row['median_ttft_ms']:.1f} & {mem:.2f} " + r'\\')
    lines += [r'\bottomrule\end{tabular}\end{table}']
    return '\n'.join(lines)+'\n'


def workload_table(results):
    def load(name):
        return json.loads((results / name).read_text())

    text_results = load("matched-workloads/summary.json")
    qwen = {(row["task"], row["k"]): row
            for row in load("target-comparison.json")["conditions"]}
    llama = {(row["task"], row["k"]): row["llama"]
             for row in load("transfer-replication.json")["transfer"]}

    def speed(row):
        lo, hi = row["ci"]
        return f"{row['speed']:.3f} ({lo:.3f}--{hi:.3f})"

    lines = [r"\begin{table*}[t]\centering\small",
             r"\caption{End-to-end speedup from adding an external draft model relative to each target decoding alone. "
             r"All rows share a 256-token output cap. Parentheses give 95\% paired prompt-bootstrap intervals. "
             r"Both code rows use the same 24 prompts.}",
             r"\label{tab:workloads}",
             r"\begin{tabular}{lrrlll}\toprule",
             r"Task & Prompts & $K$ & Qwen 0.8B $\to$ 4B & Qwen 0.8B $\to$ 9B & Llama 1B $\to$ 8B \\ \midrule"]
    for label, key in (("Translation", "translation"), ("Summarization", "summarization")):
        cells = [speed(text_results[model]["tasks"][key]["assisted"])
                 for model in ("qwen4", "qwen9", "llama8")]
        lines.append(" & ".join((label, "16", "8", *cells)) + r" \\")
    for label, task, count, k in (("Arithmetic", "gsm8k", 32, 8),
                                  ("Code repair", "humanevalfix", 24, 8),
                                  ("Code repair", "humanevalfix", 24, 16)):
        key = (task, k)
        q = qwen[key]
        lines.append(f"{label} & {count} & {k} & {speed(q['four'])} & {speed(q['nine'])} & "
                     f"{speed(llama[key])} " + r"\\")
    lines.append(r"\bottomrule\end{tabular}\end{table*}")
    return "\n".join(lines) + "\n"


def text_table(summary):
    lines = [r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{3pt}",
             r"\caption{Matched text generation, $K=8$, capped at 256 tokens. Rates count tokens after the first. "
             r"Exact matches compare the 32 assisted outputs with their own target-only counterparts.}",
             r"\label{tab:text-metrics}\begin{tabular}{llrrr}\toprule",
             r"Target & Task & Tok/s (off/on) & Exact & Accepted \\ \midrule"]
    for target, model in (("Qwen 4B", "qwen4"), ("Qwen 9B", "qwen9"), ("Llama 8B", "llama8")):
        for task, label in (("translation", "Trans."), ("summarization", "Summ.")):
            scores = summary[model]["tasks"][task]
            plain, draft = scores["ordinary"], scores["assisted"]
            accepted = f"{draft['acceptance']:.1%}".replace("%", r"\%")
            lines.append(f"{target} & {label} & {plain['decode_tps']:.1f}/{draft['decode_tps']:.1f} & "
                         f"{draft['exact']}/{draft['n']} & {accepted} " + r"\\")
    lines.append(r"\bottomrule\end{tabular}\end{table}")
    return "\n".join(lines) + "\n"


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Analysis JSON, or the results directory for the overview")
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--workload-overview", action="store_true")
    mode.add_argument("--text-metrics", action="store_true")
    args = parser.parse_args()
    if args.workload_overview:
        table = workload_table(args.input)
    else:
        summary = json.loads(args.input.read_text())
        table = text_table(summary) if args.text_metrics else build(summary)
    args.output.write_text(table)
