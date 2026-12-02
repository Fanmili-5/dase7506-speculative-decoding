"""Match the two targets on prompt identity and summarize speed relative to each target alone."""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from analyze import read_rows, summarize


CONDITIONS = [
    ("humanevalfix", 8, "code-holdout", "9b-code", 24),
    ("humanevalfix", 16, "code-holdout", "9b-code", 24),
    ("gsm8k", 8, "extension", "9b-math", 32),
]


def select(rows, task, k):
    selected = [r for r in rows if r["task"] == task and r["k"] == k and r["cap"] == 256]
    index = {(r["qid"], r["rep"]): r for r in selected}
    if len(selected) != len(index):
        raise ValueError("Duplicate prompt and pass")
    return index


def target_result(rows, task, k, count):
    base = select(rows, task, 0)
    assisted = select(rows, task, k)
    ids = sorted({q for q, _ in base})
    expected = {(q, rep) for q in ids for rep in (0, 1)}
    if len(ids) != count or set(base) != expected or set(assisted) != expected:
        raise ValueError("Missing prompt, pass or baseline")
    paired_by_key = {}
    totals = {}
    repeat_wins = []
    for q in ids:
        group = []
        for rep in (0, 1):
            a, b = assisted[q, rep], base[q, rep]
            if a["prompt_sha256"] != b["prompt_sha256"] or any(
                r["prompt_n"] != r["input_tokens"] for r in (a, b)
            ):
                raise ValueError("Input tokens changed or predicted prompt was cached")
            if not (0 <= a["accepted"] <= a["proposed"] and b["proposed"] == 0
                    and a["n_engine"] >= a["n_stream"]):
                raise ValueError("Invalid draft or output token count")
            group.append(dict(a, base=b, equal=b["output_sha256"] == a["output_sha256"]))
        if all(r["equal"] and r["wall_s"] < r["base"]["wall_s"] for r in group):
            repeat_wins.append(q)
        paired_by_key.update({(q, r["rep"]): r for r in group})
        totals[q] = tuple(sum(r["base"]["wall_s"] if baseline else r["wall_s"] for r in group)
                          for baseline in (True, False))
    # Use the original acquisition order for the marginal bootstrap, as in analyze.py.
    paired = [paired_by_key[key] for key in assisted]
    if not any(r["proposed"] for r in paired):
        raise ValueError("Speculative mode did not propose any tokens in the cohort")
    summary = summarize(paired)
    summary.update(repeat_exact_wins=repeat_wins, engine_tokens=sum(r["n_engine"] for r in paired),
                   baseline_engine_tokens=sum(b["n_engine"] for b in base.values()),
                   baseline_wall_s=sum(b["wall_s"] for b in base.values()))
    summary["speed_by_pass"] = [
        sum(base[q, rep]["wall_s"] for q in ids) / sum(assisted[q, rep]["wall_s"] for q in ids)
        for rep in (0, 1)
    ]
    if task == "gsm8k":
        for name, data in [("baseline_correct", base), ("assisted_correct", assisted)]:
            summary[name] = [sum(data[q, rep]["correct_number"] for q in ids) for rep in (0, 1)]
    return summary, totals, {key: r["prompt_sha256"] for key, r in base.items()}


def relative_interval(left, right):
    # Resample prompt identities jointly across target sizes, retaining both repetitions.
    ids = sorted(left)
    rng = random.Random(7506)
    draws = []
    for _ in range(3000):
        sample = rng.choices(ids, k=len(ids))
        lb, la = map(sum, zip(*(left[q] for q in sample)))
        rb, ra = map(sum, zip(*(right[q] for q in sample)))
        draws.append((rb / ra) / (lb / la))
    draws.sort()
    return [draws[75], draws[2925]]


def calibrate(folder, models=("0.8B", "4B", "9B")):
    rows = [json.loads(line) for f in sorted(folder.glob("standalone-*.jsonl"))
            for line in f.read_text().splitlines()]
    groups = defaultdict(list)
    for r in rows:
        groups[r["model"]].append(r)
    if set(groups) != set(models):
        raise ValueError("Missing standalone model")
    reference = {(r["qid"], r["rep"], r["input_tokens"]) for r in groups[models[-1]]}
    if len(reference) != 16:
        raise ValueError("Incomplete fixed-length control")
    result = {}
    for size, group in groups.items():
        keys = {(r["qid"], r["rep"], r["input_tokens"]) for r in group}
        if len(group) != 16 or keys != reference or any(r["output_tokens"] != 64 for r in group):
            raise ValueError("Fixed-length control has unequal work")
        result[size] = sum(r["engine_decode_ms"] for r in group) / sum(r["output_tokens"] for r in group)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("results", "output", "table"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    comparison = []
    table = [r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{4pt}",
             r"\caption{Paired speedup relative to each target decoding alone. Both targets receive the same prompts. Intervals resample questions.}",
             r"\label{tab:targets}", r"\begin{tabular}{lrrrr}\toprule",
             r"Task & $K$ & 4B & 9B & 9B 95\% CI \\ \midrule"]
    for task, k, old, new, count in CONDITIONS:
        four, ftime, fhash = target_result(read_rows(args.results / old), task, k, count)
        nine, ntime, nhash = target_result(read_rows(args.results / new), task, k, count)
        if fhash != nhash:
            raise ValueError("Target sizes received different prompt tokens")
        comparison.append(dict(task=task, k=k, four=four, nine=nine,
                               relative=nine["speed"] / four["speed"],
                               relative_ci=relative_interval(ftime, ntime)))
        lo, hi = nine["ci"]
        label = "Code repair" if task == "humanevalfix" else "Math"
        table.append(f'{label} & {k} & {four["speed"]:.3f} & {nine["speed"]:.3f} & {lo:.3f}--{hi:.3f} ' + r'\\')
    table.append(r"\bottomrule\end{tabular}\end{table}")
    report = dict(conditions=comparison, standalone_ms_per_token=calibrate(args.results / "standalone"))
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    args.table.write_text("\n".join(table) + "\n")


if __name__ == "__main__":
    main()
