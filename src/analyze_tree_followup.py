"""Fit a no-feedback shape mixture and report paired routing controls."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from adaptive_tree_summary import compare, read_rows
from analyze_tree_transfer import description, prompt_outcomes


def calibration(path):
    methods, cells = read_rows(path)
    if "feedback_shape" not in methods:
        raise ValueError("shape-only feedback is required for mixture calibration")
    counts = defaultdict(Counter)
    for cell in cells:
        row = cell["feedback_shape"]
        # Both policies open with the early fork. The random control applies after it.
        counts[row["task"]]["wide"] += row["actions"].get("wide", 0) - 1
        counts[row["task"]]["chain6"] += row["actions"].get("chain6", 0)
    return {task: c["chain6"] / (c["chain6"] + c["wide"]) for task, c in sorted(counts.items())}


def test(path):
    methods, cells = read_rows(path)
    baselines = (
        ("shape_mix", "feedback_shape"),
        ("wide", "feedback_shape"),
        ("fixed4", "feedback_shape"),
        ("feedback", "feedback_skip_native"),
        ("feedback_shape", "feedback_skip_native"),
        ("ar", "feedback_skip_native"),
    )
    performance = {}
    for baseline, policy in baselines:
        measurement = compare(cells, baseline, policy, 4000, [])
        measurement["prompt_outcomes"] = prompt_outcomes(cells, baseline, policy)
        performance[f"{policy}_vs_{baseline}"] = measurement

    work = {method: description(cells, method) for method in methods}
    for method in ("feedback_shape", "shape_mix", "feedback", "feedback_skip_native"):
        per_task = defaultdict(Counter)
        for cell in cells:
            row = cell[method]
            per_task[row["task"]].update(row["actions"])
            per_task[row["task"]]["post_initial_wide"] += row["actions"].get("wide", 0) - 1
        work[method]["realized_chain_fraction"] = {
            task: c["chain6"] / (c["chain6"] + c["post_initial_wide"])
            for task, c in sorted(per_task.items())
            if c["chain6"] + c["post_initial_wide"]
        }
        work[method]["native_skips"] = sum(cell[method]["native_skips"] for cell in cells)
    return {"requests_per_policy": len(cells), "rows": len(cells) * len(methods),
            "performance": performance, "work": work}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "test"))
    parser.add_argument("observations", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = calibration(args.observations) if args.stage == "fit" else test(args.observations)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
