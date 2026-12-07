"""Aggregate paired transfer timing, fixed-shape ablations and output fidelity."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
from statistics import median, quantiles

from adaptive_tree_summary import bootstrap, compare, read_rows


FACTORIAL = ("chain6", "chain6_skip", "feedback_shape", "feedback")


def interaction(cells, draws):
    prompt_totals = defaultdict(lambda: [0.0] * len(FACTORIAL))
    for cell in cells:
        row = cell["chain6"]
        totals = prompt_totals[row["task"], str(row["qid"])]
        for i, policy in enumerate(FACTORIAL):
            totals[i] += cell[policy]["wall_s"]
    if not prompt_totals:
        return None
    strata = defaultdict(list)
    for (task, _), totals in prompt_totals.items():
        strata[task].append(totals)

    def estimate(groups):
        chain, chain_skip, shape, combined = map(sum, zip(*groups))
        return (chain_skip / combined) / (chain / shape)

    rng = random.Random(622)
    values = sorted(estimate([row for rows in strata.values() for row in rng.choices(rows, k=len(rows))])
                    for _ in range(draws))
    return {"ratio": estimate(prompt_totals.values()),
            "ci95": [values[int((draws - 1) * q)] for q in (0.025, 0.975)],
            "pairs": len(cells), "prompts": len(prompt_totals)}


def description(cells, policy):
    rows = [cell[policy] for cell in cells]
    actions = Counter()
    for row in rows:
        actions.update(row["actions"])
    elapsed = sum(row["wall_s"] for row in rows)
    tokens = sum(row["n"] for row in rows)
    walls = [row["wall_s"] for row in rows]
    round_count = sum(row["rounds"] for row in rows)
    by_task = defaultdict(list)
    for row in rows:
        by_task[row["task"]].append(row["n"])
    return {"wall_s": elapsed, "output_tokens": tokens,
            "tokens_per_second": tokens / elapsed, "actions": actions,
            "median_wall_s": median(walls), "p95_wall_s": quantiles(walls, n=20, method="inclusive")[-1],
            "median_output_tokens_by_task": {task: median(lengths) for task, lengths in by_task.items()},
            "rounds": round_count, "tokens_per_round": tokens / round_count,
            "drafted": sum(row["drafted"] for row in rows), "accepted": sum(row["accepted"] for row in rows),
            "median_first_round_s": median(row["ttft_s"] for row in rows),
            "deliberate_skips": sum(row["deliberate_skips"] for row in rows),
            "alternate_branch_rounds": sum(row["confirmed_from_second_branch"] for row in rows)}


def prompt_outcomes(cells, baseline, policy):
    totals = defaultdict(lambda: [0.0, 0.0])
    for cell in cells:
        row = cell[baseline]
        pair = totals[row["task"], str(row["qid"])]
        pair[0] += row["wall_s"]
        pair[1] += cell[policy]["wall_s"]
    counts = Counter()
    for baseline_wall, policy_wall in totals.values():
        comparison = "tie"
        if policy_wall < baseline_wall:
            comparison = "faster"
        elif policy_wall > baseline_wall:
            comparison = "slower"
        counts[comparison] += 1
    return dict(counts)


def analyze(path, native, draws):
    methods, cells = read_rows(path)
    joint = [cell for cell in cells if len({cell[p]["token_sha256"] for p in FACTORIAL}) == 1]
    factorial = {}
    contrasts = (("shape_skip_off", "chain6", "feedback_shape"),
                 ("shape_skip_on", "chain6_skip", "feedback"),
                 ("skip_fixed_shape", "chain6", "chain6_skip"),
                 ("skip_adaptive_shape", "feedback_shape", "feedback"))
    for name, baseline, policy in contrasts:
        factorial[name] = {label: bootstrap(cohort, baseline, policy, "wall_s", draws)
                           for label, cohort in (("all", cells), ("identical_four_way", joint))}
    factorial["interaction"] = {label: interaction(cohort, draws)
                                for label, cohort in (("all", cells), ("identical_four_way", joint))}
    contrasts = ((native, "feedback"), ("ar", "feedback"), ("wide", "feedback"), ("chain6", "feedback"),
                 ("confidence_chain", "feedback"), (native, "confidence_chain"),
                 (native, "target"), (native, "drafter"), ("feedback", "target"),
                 ("feedback", "drafter"), ("target", "drafter"))
    return {
        "native": native,
        "prompts": len({(cell["ar"]["task"], str(cell["ar"]["qid"])) for cell in cells}),
        "rows": len(cells) * len(methods),
        "requests_per_policy": len(cells),
        "performance": {f"{policy}_vs_{base}": compare(cells, base, policy, draws, [])
                        for base, policy in contrasts},
        "prompt_outcomes": {f"{policy}_vs_{base}": prompt_outcomes(cells, base, policy)
                            for base, policy in contrasts},
        "factorial": factorial,
        "work": {policy: description(cells, policy) for policy in methods},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("--native", required=True)
    parser.add_argument("--draws", type=int, default=4000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(analyze(args.observations, args.native, args.draws), indent=2) + "\n")


if __name__ == "__main__":
    main()
