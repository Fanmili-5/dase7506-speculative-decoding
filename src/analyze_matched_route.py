"""Compare frozen confidence routing with an exactly count-matched permutation."""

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


def analyze(directory, draws):
    prompts, total = prefix_blocks(directory / "observations.jsonl")
    route = json.loads((directory / "manifest.json").read_text())["frozen_route"]
    results = {}
    for signal in ("target", "drafter"):
        task_groups = assignments(prompts, route["drafter"] if signal == "drafter" else route, signal)
        population = [prompt for task in task_groups.values() for prompt in task]
        result = speedup(population)
        randomizer = random.Random(234)
        estimates = sorted(speedup([prompt for task in task_groups.values()
                                    for prompt in randomizer.choices(task, k=len(task))])["speedup"]
                           for _ in range(draws))
        result["ci95"] = [estimates[int((draws - 1) * q)] for q in (0.025, 0.975)]
        results[signal] = result
    return {"tested_prefix_states": total, "eligible_prefix_states": sum(map(len, prompts.values())),
            "prompts": len(prompts), "comparisons": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing the archived frozen-probe runs")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = {size: analyze(args.root / f"tree-frozen-probe-{size}", 4000) for size in ("8b", "14b")}
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
