"""Compare frozen confidence routing with count-matched and cache-only controls."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random


ACTIONS = ("ar", "chain4", "chain6", "wide", "wide_late")


def prefix_blocks(path):
    rows = defaultdict(dict)
    for row in map(json.loads, path.read_text().splitlines()):
        key = row["rep"], row["action"]
        if key in rows[row["key"]]:
            raise ValueError("duplicate action on a prefix")
        rows[row["key"]][key] = row
    expected = {(rep, action) for rep in range(2) for action in ACTIONS}
    if any(set(block) != expected for block in rows.values()):
        raise ValueError("incomplete prefix intervention")
    prompts = defaultdict(list)
    for block in rows.values():
        if not all(row["exact_ref"] for row in block.values()):
            continue
        metadata = block[0, "ar"]
        route_state = (metadata["task"], metadata["lag_bin"], metadata["anchor"])
        work = {action: (sum(block[rep, action]["ms"] for rep in range(2)),
                         sum(block[rep, action]["n"] for rep in range(2)))
                for action in ACTIONS}
        prompts[metadata["task"], str(metadata["qid"])].append((route_state, metadata, work))
    return prompts, len(rows)


def assignments(prompts, route, signal):
    result = defaultdict(list)
    for (task, _), states in prompts.items():
        selected = []
        for stratum, metadata, work in states:
            value = metadata["draft_gap"] if signal == "drafter" else metadata["target_margin"]
            regime = 1 if value is None else sum(value >= threshold for threshold in route["cutoffs"])
            action = route["actions"][regime][metadata["lag_bin"]]
            selected.append((stratum, work, action))
        result[task].append(selected)
    return result


def speedup(sample):
    strata = defaultdict(list)
    routed_time = routed_tokens = 0
    for prompt in sample:
        for state, work, action in prompt:
            strata[state].append((work, action))
            elapsed, tokens = work[action]
            routed_time += elapsed
            routed_tokens += tokens
    mixed_time = mixed_tokens = 0.0
    for block in strata.values():
        routed_counts = Counter(action for _, action in block)
        for action, count in routed_counts.items():
            share = count / len(block)
            mixed_time += share * sum(work[action][0] for work, _ in block)
            mixed_tokens += share * sum(work[action][1] for work, _ in block)
    if not routed_tokens or not mixed_tokens:
        raise ValueError("no paired output tokens")
    return {"speedup": (mixed_time / mixed_tokens) / (routed_time / routed_tokens),
            "routed_ms_per_token": routed_time / routed_tokens,
            "mix_expected_ms_per_token": mixed_time / mixed_tokens,
            "strata": len(strata),
            "strata_with_action_variation": sum(len({action for _, action in cells}) > 1
                                              for cells in strata.values())}


def compare_cache_only(sample, pooled_actions):
    routed_time = routed_tokens = pooled_time = pooled_tokens = 0
    changed_states = 0
    for prompt in sample:
        for (_, lag, _), work, action in prompt:
            pooled_action = pooled_actions[lag]
            elapsed, tokens = work[action]
            routed_time += elapsed
            routed_tokens += tokens
            elapsed, tokens = work[pooled_action]
            pooled_time += elapsed
            pooled_tokens += tokens
            changed_states += action != pooled_action
    routed_cost = routed_time / routed_tokens
    pooled_cost = pooled_time / pooled_tokens
    return {"speedup": pooled_cost / routed_cost,
            "routed_ms_per_token": routed_cost, "pooled_ms_per_token": pooled_cost,
            "states_with_different_actions": changed_states}


def bootstrap(task_groups, measure, draws):
    population = [prompt for task in task_groups.values() for prompt in task]
    result = measure(population)
    randomizer = random.Random(234)
    estimates = sorted(measure([prompt for task in task_groups.values()
                                for prompt in randomizer.choices(task, k=len(task))])["speedup"]
                       for _ in range(draws))
    result["ci95"] = [estimates[int((draws - 1) * q)] for q in (0.025, 0.975)]
    return result


def analyze(directory, draws, omit_seeded_long_lag=False):
    prompts, total = prefix_blocks(directory / "observations.jsonl")
    if omit_seeded_long_lag:
        prompts = {key: [state for state in states if state[0][1] != 1] for key, states in prompts.items()}
        prompts = {key: states for key, states in prompts.items() if states}
    route = json.loads((directory / "manifest.json").read_text())["frozen_route"]
    results = {}
    for signal in ("target", "drafter"):
        table = route["drafter"] if signal == "drafter" else route
        task_groups = assignments(prompts, table, signal)
        results[signal] = bootstrap(task_groups, speedup, draws)
        if signal == "drafter":
            results["drafter_vs_cache_only"] = bootstrap(
                task_groups, lambda sample: compare_cache_only(sample, table["pooled_actions"]), draws)
    return {"tested_prefix_states": total, "eligible_prefix_states": sum(map(len, prompts.values())),
            "prompts": len(prompts), "comparisons": results}


def cutoff_sensitivity(directory, draws):
    prompts, _ = prefix_blocks(directory / "observations.jsonl")
    table = json.loads((directory / "manifest.json").read_text())["frozen_route"]["drafter"]
    results = []
    for factor in (0.8, 1.0, 1.2):
        cutoffs = [factor * value for value in table["cutoffs"]]
        groups = assignments(prompts, {**table, "cutoffs": cutoffs}, "drafter")
        contrast = bootstrap(groups, lambda sample: compare_cache_only(sample, table["pooled_actions"]), draws)
        results.append({"factor": factor, "cutoffs": cutoffs, **contrast})
    return {"prompts": len(prompts), "eligible_prefix_states": sum(map(len, prompts.values())),
            "over_cache_only": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing the archived frozen-probe runs")
    parser.add_argument("--out", type=Path, required=True)
    analysis = parser.add_mutually_exclusive_group()
    analysis.add_argument("--cutoff-sensitivity", action="store_true")
    analysis.add_argument("--omit-seeded-long-lag", action="store_true")
    args = parser.parse_args()
    result = {}
    for size in ("8b", "14b"):
        directory = args.root / f"tree-frozen-probe-{size}"
        result[size] = (cutoff_sensitivity(directory, 4000) if args.cutoff_sensitivity
                        else analyze(directory, 4000, args.omit_seeded_long_lag))
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
