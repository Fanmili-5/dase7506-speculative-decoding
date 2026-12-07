"""Audit the timing and work of feedback and confidence-based routing."""

import argparse
import json
from pathlib import Path

from adaptive_tree_summary import compare, read_rows


def observed_work(rows, policy):
    timings = [row[policy] for row in rows]
    wall = sum(row["wall_s"] for row in timings)
    tokens = sum(row["n"] for row in timings)
    return {"wall_s": wall, "tokens": tokens, "wall_tokens_per_s": tokens / wall,
            "draft_s": sum(row["draft_ms"] for row in timings) / 1000,
            "rounds": sum(row["rounds"] for row in timings)}


def decision_audit(path, tuned):
    _, rows = read_rows(path)
    all_work = {policy: observed_work(rows, policy) for policy in (tuned, "feedback")}
    wall_saved = all_work[tuned]["wall_s"] - all_work["feedback"]["wall_s"]
    feedback_skips = sum(row["feedback"]["actions"].get("ar", 0) for row in rows)
    # At most one AR round is forced by the cap, and only if the completion reaches it.
    cap = json.loads((path.parent / "manifest.json").read_text())["cap"]
    cap_hits = sum(row["feedback"]["n"] == cap for row in rows)
    comparisons = {}
    for reference, candidate in (("feedback", "drafter"), ("target", "drafter")):
        exact = [row for row in rows if row[reference]["token_sha256"] == row[candidate]["token_sha256"]]
        comparisons[f"{reference}_to_{candidate}"] = {
            **compare(rows, reference, candidate, 4000, ["ar-shaped"]),
            "exact_work": {policy: observed_work(exact, policy) for policy in (reference, candidate)},
        }
    return {"tuned": tuned, "requests_per_policy": len(rows), "all_work": all_work,
            "mean_wall_s_saved_vs_tuned": wall_saved / len(rows),
            "feedback_target_only_rounds": feedback_skips,
            "feedback_deliberate_skip_lower_bound": feedback_skips - cap_hits,
            "direct_comparisons": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory holding both tree confirmation runs")
    args = parser.parse_args()
    result = {}
    for size in ("8b", "14b"):
        tuned = (args.root / f"tree-native-width-{size}.txt").read_text().strip()
        path = args.root / f"tree-confirm-{size}" / "observations.jsonl"
        result[size] = decision_audit(path, tuned)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
