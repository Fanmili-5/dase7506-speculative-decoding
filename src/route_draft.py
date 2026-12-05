"""Calibrate a request-level draft switch and replay it on held-out prompts."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import csv
import json
from pathlib import Path
from statistics import mean
import random

from analyze import read_rows
from benchmark import Client, chat, digest
from compare_targets import select
from extension import llama_chat


TASKS = ("translation", "summarization", "gsm8k", "humanevalfix")
RUNS = {
    "qwen4": ("raw", "raw", "extension", "code-holdout"),
    "qwen9": ("matched-workloads/qwen", "matched-workloads/qwen", "9b-math", "9b-code"),
    "llama8": ("matched-workloads/llama", "matched-workloads/llama", "llama-math", "llama-code"),
}
SETTINGS = ("off", "draft", "model", "task", "mean", "margin", "lower_bound", "oracle")
MARGIN = 0.05


@dataclass(frozen=True)
class Pair:
    ordinary: float
    draft: float
    exact: bool


def load(results):
    cells = {}
    for model, runs in RUNS.items():
        for task, run, count in zip(TASKS, runs, (16, 16, 32, 24)):
            rows = read_rows(results / run)
            off, on = select(rows, task, 0), select(rows, task, 8)
            ids = {q for q, _ in off}
            expected = {(q, rep) for q in ids for rep in (0, 1)}
            if len(ids) != count or off.keys() != expected or on.keys() != expected:
                raise ValueError(f"Incomplete pairings for {model}/{task}")
            pairs = {}
            for q, rep in sorted(expected):
                a, b = off[q, rep], on[q, rep]
                if (a["prompt_sha256"] != b["prompt_sha256"]
                        or min(a["wall_s"], b["wall_s"]) <= 0):
                    raise ValueError(f"Unmatched timings for {model}/{task}/{q}")
                pairs[str(q), rep] = Pair(a["wall_s"], b["wall_s"], a["output_sha256"] == b["output_sha256"])
            cells[model, task] = pairs
    for task in TASKS:
        if any(cells[m, task].keys() != cells["qwen4", task].keys() for m in RUNS):
            raise ValueError(f"Inconsistent source prompts for {task}")
    return cells


def question_ids(cells, task):
    return sorted(q for q, rep in cells["qwen4", task] if rep == 0)


def savings(totals):
    return 1 - sum(on for _, on in totals) / sum(off for off, _ in totals)


def calibration_points(pairs, ids):
    return [(sum(pairs[q, i].ordinary for i in (0, 1)),
             sum(pairs[q, i].draft for i in (0, 1))) for q in ids]


def lower_bound(totals):
    rng = random.Random(2412)
    samples = sorted(savings(rng.choices(totals, k=len(totals))) for _ in range(2000))
    return samples[100]


def select_draft(profile, model, task):
    """Return the maximum draft length in an environment calibrated for this profile."""
    cell = profile["cells"].get(f"{model}/{task}")
    return profile["draft_limit"] if cell is not None and cell["lower_bound"] > profile["margin"] else 0


def infer(profile, model, task, prompt, ordinary_port, draft_port):
    """Send one request to the selected, already-warmed local server."""
    k = select_draft(profile, model, task)
    port = draft_port if k else ordinary_port
    template = llama_chat if model == "llama8" else chat
    client = Client(port)
    try:
        input_ids = client.tokenize(prompt, template)
        text = []
        stats, _ = client.complete(input_ids, profile["output_cap"], text)
    finally:
        client.http.close()
    return {"draft_limit": k, "text": "".join(text), "timing": stats}


def fit(cells, sampled):
    points = {(m, t): calibration_points(cells[m, t], sampled[t]) for m, t in cells}
    groups = {f"{m}/{t}": {"estimate": savings(v), "lower_bound": lower_bound(v)}
              for (m, t), v in points.items()}
    profile = {"margin": MARGIN, "output_cap": 256, "draft_limit": 8, "cells": groups}
    models = {m: savings([pair for t in TASKS for pair in points[m, t]]) > 0 for m in RUNS}
    tasks = {t: savings([pair for m in RUNS for pair in points[m, t]]) > 0 for t in TASKS}
    cost = sum(off + on for v in points.values() for off, on in v)
    return profile, models, tasks, cost


def ranked(ids, salt, stage):
    return sorted(ids, key=lambda q: digest([salt, stage, q]))


def replay(cells, budget, salt):
    folds = {t: ranked(question_ids(cells, t), salt, "fold") for t in TASKS}
    out, costs = [], []
    for fold in range(4):
        test = {t: set(order[fold::4]) for t, order in folds.items()}
        sampled = {t: ranked([q for q in order if q not in test[t]], salt, f"fit-{fold}")[:budget]
                   for t, order in folds.items()}
        profile, models, tasks, cost = fit(cells, sampled)
        costs.append(cost)
        for (model, task), pairs in cells.items():
            cell = profile["cells"][f"{model}/{task}"]
            methods = {
                "off": False, "draft": True, "model": models[model], "task": tasks[task],
                "mean": cell["estimate"] > 0, "margin": cell["estimate"] > MARGIN,
                "lower_bound": bool(select_draft(profile, model, task)),
            }
            for q in sorted(test[task]):
                for rep in (0, 1):
                    pair = pairs[q, rep]
                    decision = dict(methods, oracle=pair.draft < pair.ordinary)
                    out.append((model, task, q, rep, fold, pair, decision))
    if len(out) != 528 or len({(m, t, q, r) for m, t, q, r, *_ in out}) != len(out):
        raise ValueError("The replay must cover each paired request exactly once")
    return out, costs


def metric(rows, policy):
    reported = [(pair, decision[policy]) for *_, pair, decision in rows]
    original = sum(pair.ordinary for pair, _ in reported)
    elapsed = sum(pair.draft if use else pair.ordinary for pair, use in reported)
    exact = [(pair, use) for pair, use in reported if pair.exact or not use]
    exact_original = sum(pair.ordinary for pair, _ in exact)
    exact_elapsed = sum(pair.draft if use else pair.ordinary for pair, use in exact)
    return {
        "seconds": elapsed, "speedup": original / elapsed,
        "draft_requests": sum(use for _, use in reported),
        "regressions_over_10pct": sum(use and pair.draft > 1.1 * pair.ordinary for pair, use in reported),
        "exact": len(exact), "n": len(reported),
        "exact_subset_speedup": exact_original / exact_elapsed if exact_elapsed else None,
    }


def total(row, policy):
    pair, choice = row[-2:]
    return pair.draft if choice[policy] else pair.ordinary


def intervals(rows):
    by_prompt = defaultdict(list)
    for row in rows:
        _, task, q, *_ = row
        by_prompt[task, q].append(row)
    blocks = defaultdict(list)
    for (task, _), group in by_prompt.items():
        blocks[task].append(tuple(sum(total(r, p) for r in group) for p in ("off", "model", "lower_bound")))
    draws = [[], []]
    rng = random.Random(7506)
    for _ in range(3000):
        sample = [row for group in blocks.values() for row in rng.choices(group, k=len(group))]
        off, model, routed = map(sum, zip(*sample))
        draws[0].append(off / routed)
        draws[1].append(model / routed)
    return {name: [sorted(values)[75], sorted(values)[2925]]
            for name, values in zip(("vs_off", "vs_model"), draws)}


def mixes(rows):
    results = {}
    scenario = {
        "balanced": (0.25, 0.25, 0.25, 0.25),
        "text_heavy": (0.35, 0.35, 0.15, 0.15),
        "repair_heavy": (0.1, 0.1, 0.1, 0.7),
    }
    per_cell = {(m, t, p): mean(total(r, p) for r in rows if r[:2] == (m, t))
                for m in RUNS for t in TASKS for p in SETTINGS}
    for mix, shares in scenario.items():
        seconds = {p: sum(share * per_cell[m, t, p] for m in RUNS for t, share in zip(TASKS, shares)) / len(RUNS)
                   for p in SETTINGS}
        results[mix] = {p: seconds["off"] / value for p, value in seconds.items()}
    return results


def summarize(rows, costs):
    overall = {p: metric(rows, p) for p in SETTINGS}
    saving = (overall["off"]["seconds"] - overall["lower_bound"]["seconds"]) / len(rows)
    choices = Counter(f"{model}/{task}" for model, task, *_, decision in rows if decision["lower_bound"])
    return {
        "overall": overall, "intervals": intervals(rows), "draft_requests_by_cell": dict(choices),
        "by_model": {m: {p: metric([r for r in rows if r[0] == m], p) for p in SETTINGS} for m in RUNS},
        "traffic_mixes": mixes(rows),
        "mean_calibration_paired_seconds": mean(costs),
        "payback_requests_vs_off": mean(costs) / saving if saving > 0 else None,
    }


def write_table(report, path):
    names = {"off": "Target only", "draft": "Always draft", "model": "Best fixed per model",
             "task": "Task only", "mean": "Model + task, mean", "margin": "Model + task, margin",
             "lower_bound": "Model + task, bound", "oracle": "Hindsight oracle"}
    lines = [
        r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{3pt}",
        r"\caption{Out-of-fold replay on 528 paired requests. Slow counts cases above 110\% of ordinary latency. "
        r"Exact counts agreement with ordinary output tokens.}",
        r"\label{tab:route}\begin{tabular}{lrrrr}\toprule",
        r"Policy & Wall (s) & Draft & Slow & Exact \\ \midrule",
    ]
    for p, name in names.items():
        value = report["overall"][p]
        lines.append(f"{name} & {value['seconds']:.1f} & {value['draft_requests']} & "
                     f"{value['regressions_over_10pct']} & {value['exact']} " + r"\\")
    lines.extend((r"\bottomrule\end{tabular}\end{table}", ""))
    path.write_text("\n".join(lines))


def evaluation(cells, out, table):
    out.mkdir(parents=True, exist_ok=True)
    rows, costs = replay(cells, 8, "dase7506-routing-1")
    report = summarize(rows, costs)
    report["sensitivity"] = {}
    for budget in (2, 4, 8):
        trials = []
        for seed in range(1, 6):
            other, costs = replay(cells, budget, f"dase7506-routing-{seed}")
            route, fixed, margin = (metric(other, p) for p in ("lower_bound", "model", "margin"))
            trials.append({"seed": seed, "route": route, "model": fixed, "margin": margin,
                           "calibration_seconds": mean(costs)})
        report["sensitivity"][budget] = trials
    with (out / "decisions.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("model", "task", "qid", "pass", "fold", "off_s", "draft_s", "on_exact",
                         *(f"policy_{p}" for p in SETTINGS)))
        for model, task, q, rep, fold, pair, choices in rows:
            writer.writerow((model, task, q, rep, fold, pair.ordinary, pair.draft, int(pair.exact),
                             *(8 if choices[p] else 0 for p in SETTINGS)))
    (out / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    if table:
        write_table(report, table)
    print(json.dumps(report["overall"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    for mode in ("replay", "fit"):
        command = modes.add_parser(mode)
        command.add_argument("results", type=Path)
        command.add_argument("output", type=Path)
        if mode == "replay":
            command.add_argument("--table", type=Path)
    decide = modes.add_parser("decide")
    decide.add_argument("profile", type=Path)
    decide.add_argument("model")
    decide.add_argument("task")
    request = modes.add_parser("infer")
    request.add_argument("profile", type=Path)
    request.add_argument("model", choices=RUNS)
    request.add_argument("task")
    request.add_argument("prompt", type=Path)
    request.add_argument("--ordinary-port", type=int, required=True)
    request.add_argument("--draft-port", type=int, required=True)
    args = parser.parse_args()
    if args.command == "decide":
        print(select_draft(json.loads(args.profile.read_text()), args.model, args.task))
        return
    if args.command == "infer":
        profile = json.loads(args.profile.read_text())
        response = infer(profile, args.model, args.task, args.prompt.read_text(),
                         args.ordinary_port, args.draft_port)
        print(json.dumps(response, ensure_ascii=False))
        return
    cells = load(args.results)
    if args.command == "replay":
        evaluation(cells, args.output, args.table)
    else:
        sampled = {t: ranked(question_ids(cells, t), "dase7506-routing-fit", "fit")[:8] for t in TASKS}
        profile, _, _, cost = fit(cells, sampled)
        profile.update(calibration_questions=sampled, paired_calibration_seconds=cost)
        args.output.write_text(json.dumps(profile, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
