"""Calibrate a target-state controller that chooses no draft, a short draft, or a long draft."""

import argparse
from bisect import bisect_right
from collections import defaultdict
import json
from pathlib import Path
import statistics

from adaptive_decode import decision_score
from adaptive_horizon import load, longest_match


def profiled_cost(rows, max_lag):
    costs = defaultdict(list)
    for row in rows:
        for action in row["measured_actions"]:
            if action["equal_reference"]:
                costs[action["lag"]].append(action["step_ms"])
    if not costs[-1] or not any(lag >= 0 for lag in costs):
        raise ValueError("each width needs token-identical cold and warm cost measurements")
    warm = {lag: statistics.median(values) for lag, values in costs.items() if lag >= 0 and values}
    return [warm[min(warm, key=lambda known: abs(known - lag))] for lag in range(max_lag + 1)] + [
        statistics.median(costs[-1])]


def expected_committed(acceptance, choices):
    return {width: statistics.mean(min(length, width) + 1 for length in acceptance) for width in choices}


def choose_actions(expected, choices, costs, max_lag):
    return [min(choices, key=lambda k: costs[k][i] / expected[k]) for i in range(max_lag + 2)]


def new_table(samples, feature, choices, costs, max_lag, pooled):
    if feature is None:
        bins, cutoffs = [samples], []
    else:
        ranked = sorted(decision_score(feature, signals, None) for signals, _ in samples)
        cutoffs = sorted({ranked[len(ranked) // 3], ranked[2 * len(ranked) // 3]})
        bins = [[] for _ in range(len(cutoffs) + 1)]
        for signals, accepted in samples:
            bins[bisect_right(cutoffs, decision_score(feature, signals, None))].append((signals, accepted))
    expectation = [expected_committed([accepted for _, accepted in (bucket or samples)], choices) for bucket in bins]
    return {"feature": feature, "max_lag": max_lag, "choices": choices, "cutoffs": cutoffs,
            "pooled": pooled, "actions": [choose_actions(e, choices, costs, max_lag) for e in expectation],
            "sample_counts": [len(bucket) for bucket in bins], "expected_committed": expectation}


def fit(short, long, short_k, long_k, max_lag):
    if not 0 < short_k < long_k:
        raise ValueError("need positive, increasing draft widths")
    short_paths = {(r["task"], r["qid"]): r["reference_hash"] for r in short}
    long_paths = {(r["task"], r["qid"]): r["reference_hash"] for r in long}
    if not short_paths or short_paths != long_paths:
        raise ValueError("cost profiles must use the same target prompt and continuation")
    samples = []
    for row in long:
        if row["ar_matches_trace"]:
            history = row["teacher_forced_matches"]
            for position in range(row["n"] - long_k):
                signals = row["signals"][position]
                if signals:
                    samples.append((signals, longest_match(history, position, long_k)))
    if not samples:
        raise ValueError("no reference-aligned calibration prefixes")
    choices = [0, short_k, long_k]
    ar_ms = statistics.median(statistics.median(r["ar_step_ms"]) for r in long if r["ar_matches_trace"])
    costs = {0: [ar_ms] * (max_lag + 2), short_k: profiled_cost(short, max_lag),
             long_k: profiled_cost(long, max_lag)}
    pooled = choose_actions(expected_committed([accepted for _, accepted in samples], choices), choices, costs, max_lag)
    features = {"width_pooled": None, "width_margin": "margin"}
    if all("alignment_score" in signals for signals, _ in samples):
        features["width_alignment"] = "alignment"
    diagnostics = {}
    for width, rows in ((short_k, short), (long_k, long)):
        observed = [action for row in rows for action in row["measured_actions"]]
        matching = [action for action in observed if action["equal_reference"]]
        diagnostics[width] = {"actions": len(observed), "exact": len(matching),
                              "acceptance_agrees": sum(a["accepted"] == a["teacher_forced_accepted"] for a in matching)}
    return {"max_k": long_k, "calibration_requests": len(long), "calibration_prefixes": len(samples),
            "cost_ms_by_lag_and_cold": costs, "acceptance_checks": diagnostics,
            "policies": {name: new_table(samples, feature, choices, costs, max_lag, pooled)
                         for name, feature in features.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("short", "long", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--short-k", type=int, default=4)
    parser.add_argument("--long-k", type=int, default=8)
    parser.add_argument("--max-lag", type=int, default=16)
    args = parser.parse_args()
    if args.max_lag < 0:
        parser.error("maximum cache lag must be nonnegative")
    result = fit(load(args.short), load(args.long), args.short_k, args.long_k, args.max_lag)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
