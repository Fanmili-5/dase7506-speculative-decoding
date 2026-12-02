"""Summarize the new Qwen cohort and the same-question Llama replication."""
import argparse
import json
from pathlib import Path

from analyze import read_rows
from compare_targets import CONDITIONS, calibrate, target_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("table", type=Path)
    args = parser.parse_args()

    rows = read_rows(args.results / "9b-code-confirmation")
    confirm, _, hashes = target_result(rows, "humanevalfix", 16, 24)
    previous = read_rows(args.results / "code-holdout") + read_rows(args.results / "extension")
    if {q for q, _ in hashes} & {row["qid"] for row in previous}:
        raise ValueError("Confirmation prompts overlap an earlier cohort")
    table = [
        r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Cross-family test on the original matched cohorts. The 95\% intervals resample prompts. Identical counts use each target's own ordinary output.}",
        r"\label{tab:llama}",
        r"\begin{tabular}{lrrrr}\toprule",
        r"Llama 8B & $K$ & Speed & 95\% CI & Identical \\ \midrule",
    ]
    transfer = []
    for task, k, _, qwen_dir, count in CONDITIONS:
        llama_dir = "llama-code" if task == "humanevalfix" else "llama-math"
        llama, _, llama_hashes = target_result(read_rows(args.results / llama_dir), task, k, count)
        _, _, qwen_hashes = target_result(read_rows(args.results / qwen_dir), task, k, count)
        if set(llama_hashes) != set(qwen_hashes):
            raise ValueError("The two families did not receive the same set of source prompts")
        transfer.append(dict(task=task, k=k, llama=llama))
        label = "Code repair" if task == "humanevalfix" else "Math"
        lo, hi = llama["ci"]
        exact = f'{llama["exact"]}/{llama["n"]}'
        table.append(f'{label} & {k} & {llama["speed"]:.3f} & {lo:.3f}--{hi:.3f} & {exact} ' + r"\\")
    table.append(r"\bottomrule\end{tabular}\end{table}")
    standalone = calibrate(args.results / "llama-standalone", ("1B", "8B"))
    args.output.write_text(json.dumps(dict(qwen_confirmation=confirm, transfer=transfer,
                                           llama_standalone_ms_per_token=standalone), indent=2) + "\n")
    args.table.write_text("\n".join(table) + "\n")


if __name__ == "__main__":
    main()
