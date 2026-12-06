"""Profile how cache lag and decision horizon affect greedy speculative routing."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import statistics

from adaptive_study import load_decoder, prompts, tokenized
from benchmark import append, digest


def longest_match(matches, position, width):
    result = 0
    for flag in matches[position:position + width]:
        if not flag:
            break
        result += 1
    return result


def collect(args):
    from adaptive_decode import Policy

    args.stage = "full"
    rows = prompts(args)
    output = args.out
    output.parent.mkdir(parents=True, exist_ok=True)
    known = {(r["task"], str(r["qid"])) for r in load(output)} if output.exists() else set()
    decoder, tokenizer = load_decoder(args)
    for item in rows:
        key = item["task"], str(item["qid"])
        if key in known:
            continue
        prefix = tokenized(tokenizer, item["text"])
        ref = decoder.run(prefix, cap=args.cap, k=args.k, policy=Policy("ar"), trace=True)
        reference = ref["tokens"]
        matches = decoder.draft_matches_on_path(prefix, reference)
        actual = []
        for position in args.anchors:
            if position + args.k + 1 > len(reference):
                continue
            frozen = prefix + reference[:position]
            for lag in args.lags:
                measured = decoder.run(frozen, cap=args.k + 1, k=args.k, policy=Policy("sd"),
                                       seeded_draft_lag=lag if lag >= 0 else None, max_rounds=1)
                step = measured["steps"][0]
                actual.append({"position": position, "lag": lag, "step_ms": step["step_ms"],
                               "draft_ms": step["draft_ms"], "accepted": step["accepted"],
                               "count": step["count"], "equal_reference":
                               measured["tokens"] == reference[position:position + step["count"]],
                               "teacher_forced_accepted": longest_match(matches, position, args.k)})
        ar = decoder.run(prefix, cap=args.cap, k=args.k, policy=Policy("ar"))
        append(output, {"qid": item["qid"], "task": item["task"], "n": len(reference),
                        "reference_hash": digest(reference), "ar_matches_trace": ar["tokens"] == reference,
                        "ar_step_ms": [s["step_ms"] for s in ar["steps"]],
                        "teacher_forced_matches": matches, "measured_actions": actual,
                        "signals": [s["signals"] for s in ref["steps"]]})
        print(f"horizon {key[0]} {key[1]} {len(reference)} tokens {len(actual)} measured actions", flush=True)


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def costs(calibration):
    values = defaultdict(list)
    for row in calibration:
        for step in row["measured_actions"]:
            if step["equal_reference"] and step["lag"] >= 0:
                values[step["lag"]].append(step["step_ms"])
    if not values:
        raise ValueError("no token-identical profiling actions")
    times = sorted((lag, statistics.median(vals)) for lag, vals in values.items())
    # Only price cache lags with measured support; long lags use the largest observed group.
    cap = times[-1][0]
    by_lag = tuple(min(times, key=lambda pair: abs(pair[0] - lag))[1] for lag in range(cap + 1))
    return times, by_lag


def replay(matches, ar_costs, sd_costs, k, horizon=None, cold_ms=None):
    end = len(matches)
    max_lag = len(sd_costs) - 1
    cold = max_lag + 1
    accepted = [longest_match(matches, pos, k) for pos in range(end)]

    def edges(pos, lag, stop):
        next_lag = cold if lag == cold else min(max_lag, lag + 1)
        alternatives = [(ar_costs[pos], pos + 1, next_lag, "ar")]
        # Do not change the profiled width to use an unprofiled remainder.
        if pos + k + 1 <= stop:
            a = accepted[pos]
            draft_ms = cold_ms if lag == cold else sd_costs[lag]
            alternatives.append((draft_ms, pos + a + 1, min(max_lag, int(a == k)), "sd"))
        return alternatives

    @lru_cache(maxsize=None)
    def best(pos, lag, stop):
        if pos == stop:
            return 0.0
        return min(time + best(nxt, next_lag, stop) for time, nxt, next_lag, _ in edges(pos, lag, stop))

    measured = {}
    for policy in ("all_ar", "always_sd", "greedy", "lookahead"):
        pos = spec_rounds = 0
        lag = cold if cold_ms is not None else 0
        cost = 0.0
        while pos < end:
            stop = min(end, pos + horizon) if horizon is not None and policy == "lookahead" else end
            alternatives = edges(pos, lag, stop)
            if policy == "all_ar":
                chosen = alternatives[0]
            elif policy == "always_sd":
                chosen = alternatives[-1]
            elif policy == "greedy":
                chosen = min(alternatives, key=lambda edge: edge[0] / (edge[1] - pos))
            else:
                chosen = min(alternatives, key=lambda edge: edge[0] + best(edge[1], edge[2], stop))
            cost += chosen[0]
            spec_rounds += chosen[3] == "sd"
            pos, lag = chosen[1:3]
        measured[policy] = {"model_ms": cost, "sd_rounds": spec_rounds}
    return measured


def reduce(args):
    calibration, evaluation = load(args.calibration), load(args.test)
    ids = {(r["task"], str(r["qid"])) for r in calibration}
    if ids.intersection((r["task"], str(r["qid"])) for r in evaluation):
        raise ValueError("calibration and evaluation overlap")
    times, by_lag = costs(calibration)
    cold_ms = None
    if args.from_cold:
        cold = [step["step_ms"] for row in calibration for step in row["measured_actions"]
                if step["equal_reference"] and step["lag"] == -1]
        if not cold:
            raise ValueError("no token-identical cold start timing")
        cold_ms = statistics.median(cold)
    rows = []
    measured = [step for row in evaluation for step in row["measured_actions"]]
    for r in evaluation:
        if not r["ar_matches_trace"] or not r["n"]:
            continue
        # Constant AR time from that request avoids exploiting per-token timing jitter in hindsight.
        ar_costs = [statistics.median(r["ar_step_ms"])] * r["n"]
        estimates = {str(H): replay(r["teacher_forced_matches"], ar_costs, by_lag, args.k, H, cold_ms)
                     for H in (8, 16, None)}
        rows.append({"qid": r["qid"], "task": r["task"], "predictions": estimates})
    aggregates = {}
    for H in ("8", "16", "None"):
        total = {name: sum(r["predictions"][H][name]["model_ms"] for r in rows)
                 for name in ("all_ar", "always_sd", "greedy", "lookahead")}
        aggregates[H] = {"modeled_total_ms": total, "lookahead_over_greedy":
                         total["greedy"] / total["lookahead"] if rows else None}
    result = {"calibration_step_medians_ms": times, "cold_start_cost_ms": cold_ms,
              "measured_test_actions": len(measured),
              "matched_test_actions": sum(s["equal_reference"] for s in measured),
              "teacher_force_acceptance_matches":
              sum(s["equal_reference"] and s["accepted"] == s["teacher_forced_accepted"] for s in measured),
              "model_evaluated_requests": len(rows), "estimates": aggregates, "by_request": rows}
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def estimate_schedule(calibration, k, horizon, feature):
    """Learn a two-state transition table and price future routing decisions."""
    from adaptive_decode import decision_score

    rows = [row for row in calibration if row["n"] >= k + 2 and row["ar_matches_trace"]]
    scores = [decision_score(feature, signals, None) for row in rows for signals in row["signals"] if signals]
    if not scores or horizon <= k + 1:
        raise ValueError("planning needs calibration traces and a horizon longer than the draft width")
    cutoff = statistics.median(scores)
    ar_transitions = [Counter(), Counter()]
    sd_transitions = [Counter(), Counter()]
    for r in rows:
        regimes = [int(decision_score(feature, f, None) >= cutoff) if f else 0 for f in r["signals"]]
        for position in range(r["n"] - k - 1):
            regime = regimes[position]
            a = longest_match(r["teacher_forced_matches"], position, k)
            ar_transitions[regime][regimes[position + 1]] += 1
            sd_transitions[regime][(a, regimes[position + a + 1])] += 1
    if not all(ar_transitions) or not all(sd_transitions):
        raise ValueError("both decision regimes need observed transitions")
    _, warm = costs(rows)
    cold_times = [event["step_ms"] for row in rows for event in row["measured_actions"]
                  if event["lag"] == -1 and event["equal_reference"]]
    if not cold_times:
        raise ValueError("no token-identical cold start timing")
    ar_ms = statistics.median(statistics.median(row["ar_step_ms"]) for row in rows)
    sd_ms = (*warm, statistics.median(cold_times))
    max_lag = len(warm) - 1
    cold = max_lag + 1
    values = [[[0.0] * len(sd_ms) for _ in range(2)] for _ in range(horizon + 1)]
    planned = [[[0] * len(sd_ms) for _ in range(2)] for _ in range(horizon + 1)]
    greedy = [[0] * len(sd_ms) for _ in range(2)]
    for h in range(1, horizon + 1):
        for regime in (0, 1):
            ar_count = sum(ar_transitions[regime].values())
            sd_count = sum(sd_transitions[regime].values())
            avg_commit = sum((a + 1) * count for (a, _), count in sd_transitions[regime].items()) / sd_count
            for lag, cost in enumerate(sd_ms):
                next_lag = cold if lag == cold else min(lag + 1, max_lag)
                ar_total = ar_ms + sum(count * values[h - 1][next_regime][next_lag]
                                      for next_regime, count in ar_transitions[regime].items()) / ar_count
                values[h][regime][lag] = ar_total
                greedy[regime][lag] = int(cost / avg_commit < ar_ms)
                if h >= k + 1:
                    sd_total = cost + sum(count * values[h - a - 1][next_regime][min(max_lag, int(a == k))]
                                          for (a, next_regime), count in sd_transitions[regime].items()) / sd_count
                    if sd_total < ar_total:
                        values[h][regime][lag] = sd_total
                        planned[h][regime][lag] = 1
    return {"k": k, "feature": feature, "cutoff": cutoff, "max_lag": max_lag, "horizon": horizon,
            "ar_ms": ar_ms, "sd_ms_by_lag_and_cold": sd_ms,
            "training_requests": len(rows),
            "ar_transition_counts": [sum(c.values()) for c in ar_transitions],
            "sd_transition_counts": [sum(c.values()) for c in sd_transitions], "greedy": greedy, "planned": planned}


def plan(args):
    result = estimate_schedule(load(args.calibration), args.k, args.horizon, args.feature)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    profile = sub.add_parser("collect")
    for name in ("draft", "target", "data", "out"):
        profile.add_argument("--" + name, type=Path, required=True)
    profile.add_argument("--device", default="cuda")
    profile.add_argument("--dtype", default="bf16", choices=("bf16", "fp16", "fp32"))
    profile.add_argument("--draft-graph", type=int, default=0)
    profile.add_argument("--verify-width", type=int, default=0)
    profile.add_argument("--alignment", type=Path)
    profile.add_argument("--split", choices=("calibration", "test"), required=True)
    profile.add_argument("--calibration-per-task", type=int, default=5)
    profile.add_argument("--per-task", type=int, default=3)
    profile.add_argument("--cap", type=int, default=96)
    profile.add_argument("--k", type=int, default=4)
    profile.add_argument("--anchors", type=int, nargs="+", default=[8, 24, 48, 72])
    profile.add_argument("--lags", type=int, nargs="+", default=[-1, 0, 1, 8, 16])
    analysis = sub.add_parser("reduce")
    for name in ("calibration", "test", "out"):
        analysis.add_argument("--" + name, type=Path, required=True)
    analysis.add_argument("--k", type=int, default=4)
    analysis.add_argument("--from-cold", action="store_true",
                          help="charge initial draft prefill and keep missed requests cold until their first draft")
    planning = sub.add_parser("plan")
    planning.add_argument("--calibration", type=Path, required=True)
    planning.add_argument("--out", type=Path, required=True)
    planning.add_argument("--k", type=int, default=4)
    planning.add_argument("--horizon", type=int, default=16)
    planning.add_argument("--feature", choices=("margin", "layer", "drift"), default="layer")
    args = parser.parse_args()
    if args.mode == "collect" and args.verify_width and args.verify_width <= args.k:
        parser.error("fixed verification width needs space for the draft and frontier token")
    {"collect": collect, "reduce": reduce, "plan": plan}[args.mode](args)


if __name__ == "__main__":
    main()
