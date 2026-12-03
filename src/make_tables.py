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

    spec = load("analysis/summary.json")["groups"]["task"]
    qwen = {(row["task"], row["k"]): row
            for row in load("target-comparison.json")["conditions"]}
    llama = {(row["task"], row["k"]): row["llama"]
             for row in load("transfer-replication.json")["transfer"]}

    def speed(row):
        if row is None:
            return "--"
        lo, hi = row["ci"]
        return f"{row['speed']:.3f} ({lo:.3f}--{hi:.3f})"

    lines = [r"\begin{table*}[t]\centering\small",
             r"\caption{End-to-end speedup from adding an external draft model relative to each target decoding alone. "
             r"Parentheses give 95\% paired prompt-bootstrap intervals. Dashes mark unmeasured combinations. "
             r"Table~\ref{tab:main} and the later sections report the other configurations and replications.}",
             r"\label{tab:workloads}",
             r"\begin{tabular}{lrrlll}\toprule",
             r"Task & Prompts & $K$ & Qwen 0.8B $\to$ 4B & Qwen 0.8B $\to$ 9B & Llama 1B $\to$ 8B \\ \midrule"]
    for label, key in (("Translation", "translation"), ("Summarization", "summarization")):
        lines.append(f"{label} & 16 & 4 & {speed(spec[key]['4'])} & -- & -- " + r"\\")
    for label, task, count, k in (("Arithmetic", "gsm8k", 32, 8),
                                  ("Code repair", "humanevalfix", 24, 8),
                                  ("Code repair", "humanevalfix", 24, 16)):
        key = (task, k)
        q = qwen[key]
        lines.append(f"{label} & {count} & {k} & {speed(q['four'])} & {speed(q['nine'])} & "
                     f"{speed(llama[key])} " + r"\\")
    lines.append(r"\bottomrule\end{tabular}\end{table*}")
    return "\n".join(lines) + "\n"


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Analysis JSON, or the results directory for the overview")
    parser.add_argument("output", type=Path)
    parser.add_argument("--workload-overview", action="store_true")
    args = parser.parse_args()
    table = workload_table(args.input) if args.workload_overview else build(json.loads(args.input.read_text()))
    args.output.write_text(table)
