"""Measure equal-budget timing and token agreement in the long-answer test."""

import argparse
import json
from pathlib import Path
from statistics import median

from adaptive_tree_summary import bootstrap, read_rows


def common_prefix(left, right):
    for position, (first, second) in enumerate(zip(left, right)):
        if first != second:
            return position
    return min(len(left), len(right))


def reduce_run(directory):
    cap = json.loads((directory / "manifest.json").read_text())["cap"]
    methods, cells = read_rows(directory / "observations.jsonl")
    details = {}
    for method in methods:
        rows = [cell[method] for cell in cells]
        details[method] = {"median_tokens": median(row["n"] for row in rows),
                           "cap_requests": sum(row["n"] == cap for row in rows)}
    result = {}
    for reference in ("wide", "cache_lag"):
        equal_cap = [cell for cell in cells if cell["drafter"]["n"] == cell[reference]["n"] == cap]
        prefixes = [common_prefix(cell["drafter"]["tokens"], cell[reference]["tokens"]) for cell in cells]
        work = {}
        for method in (reference, "drafter"):
            work[method] = {key: sum(cell[method][key] for cell in equal_cap)
                            for key in ("n", "rounds", "draft_ms", "wall_s")}
        result[reference] = {"capped_pairs": len(equal_cap),
                             "capped_timing": bootstrap(equal_cap, reference, "drafter", "wall_s", 4000),
                             "capped_work": work, "median_common_prefix_tokens": median(prefixes),
                             "pairs_sharing_first_192_tokens": sum(size >= 192 for size in prefixes),
                             "exact_pairs": sum(cell["drafter"]["tokens"] == cell[reference]["tokens"]
                                                for cell in cells)}
    return {"pairs": len(cells), "cap": cap, "details": details, "comparisons": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(reduce_run(args.directory), indent=2) + "\n")


if __name__ == "__main__":
    main()
