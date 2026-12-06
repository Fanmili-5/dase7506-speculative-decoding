"""Test a frozen topology selector on disjoint paired prefix interventions."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from adaptive_tree_profile import ACTIONS, profile


def inspect(observations, route, draws):
    methods = (*ACTIONS, "target", "pooled", "drafter")
    grouped = defaultdict(dict)
    for line in observations.read_text().splitlines():
        row = json.loads(line)
        group = grouped[row["key"], row["rep"]]
        if row["action"] in group:
            raise ValueError("duplicate probe action")
        group[row["action"]] = row
    if any(set(group) != set(ACTIONS) for group in grouped.values()):
        raise ValueError("incomplete probe action matrix")
    valid = [group for group in grouped.values() if all(row["exact_ref"] for row in group.values())]
    if not valid:
        raise ValueError("no exact controlled prefixes")

    by_prompt = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    by_bin = defaultdict(lambda: defaultdict(lambda: [0.0, 0, 0]))
    action_counts = defaultdict(Counter)
    for group in valid:
        metadata = group["ar"]
        lag = metadata["lag_bin"]
        margin = metadata["target_margin"]
        target_bin = sum(margin >= bound for bound in route["cutoffs"]) if margin is not None else 1
        draft_bin = sum(metadata["draft_gap"] >= bound for bound in route["drafter"]["cutoffs"])
        routed = {"target": route["actions"][target_bin][lag], "pooled": route["pooled_actions"][lag],
                  "drafter": route["drafter"]["actions"][draft_bin][lag]}
        for method in methods:
            action = routed.get(method, method)
            action_counts[method][action] += 1
            row = group[action]
            prompt = by_prompt[row["task"], str(row["qid"])][method]
            prompt[0] += row["ms"]
            prompt[1] += row["n"]
            cell = by_bin[f"{lag}:{target_bin}"][method]
            cell[0] += row["ms"]
            cell[1] += row["n"]
            cell[2] += 1

    def cost(prompts, method):
        return sum(rows[method][0] for rows in prompts) / sum(rows[method][1] for rows in prompts)

    strata = defaultdict(list)
    for (task, _), rows in by_prompt.items():
        strata[task].append(rows)
    population = list(by_prompt.values())
    randomizer = random.Random(221)
    estimates = defaultdict(list)
    for _ in range(draws):
        samples = [row for rows in strata.values() for row in randomizer.choices(rows, k=len(rows))]
        target_cost = cost(samples, "target")
        for method in methods:
            estimates[method].append(cost(samples, method) / target_cost)
    comparisons = {}
    for method in methods:
        ordered = sorted(estimates[method])
        comparisons[method] = {"target_speedup": cost(population, method) / cost(population, "target"),
                               "interval": [ordered[int((draws - 1) * q)] for q in (0.025, 0.975)],
                               "ms_token": cost(population, method)}
    return {"prefix_repetitions_total": len(grouped), "prefix_repetitions_exact": len(valid),
            "prompts": len(by_prompt), "comparisons": comparisons, "action_counts": action_counts,
            "by_lag_and_margin_bin": by_bin}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--target", default="models/target")
    parser.add_argument("--draft", default="models/draft")
    parser.add_argument("--draft-graph", default=4096, type=int)
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--per-task", type=int, default=8)
    parser.add_argument("--offset", type=int, default=44)
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--cap", type=int, default=96)
    parser.add_argument("--reduce-only", action="store_true")
    args = parser.parse_args()
    args.split = "confirmation"
    args.calibration_per_task = 5
    route = json.loads(args.route.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
                if key != "reduce_only"}
    manifest["frozen_route"] = route
    path = args.out / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("probe settings changed")
    if not args.reduce_only:
        path.write_text(json.dumps(manifest, indent=2) + "\n")
        profile(args)
    result = inspect(args.out / "observations.jsonl", route, draws=4000)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.out / "DONE").write_text(f"{result['prefix_repetitions_total']} controlled prefixes\n")


if __name__ == "__main__":
    main()
