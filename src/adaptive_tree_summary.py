"""Check the timing matrix and bootstrap live packed-tree speedups over paired requests."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
from statistics import median


def read_rows(path):
    manifest = json.loads((path.parent / "manifest.json").read_text())
    if not (path.parent / "DONE").exists():
        raise ValueError("the timing run is still incomplete")
    rows = defaultdict(dict)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = f'{row["task"]}::{row["qid"]}', row["rep"]
        policy = row["policy"]
        if policy in rows[key]:
            raise ValueError(f"duplicate row for {key}, {policy}")
        rows[key][policy] = row
    expected = {(qid, rep) for qid in manifest["selected"] for rep in range(manifest["reps"])}
    if set(rows) != expected:
        raise ValueError("the prompt and repetition matrix differs from the manifest")
    methods = manifest["policies"]
    for cell, data in rows.items():
        if set(data) != set(methods) or len({r["input_hash"] for r in data.values()}) != 1:
            raise ValueError(f"incomplete or unmatched methods for {cell}")
    return methods, list(rows.values())


def bootstrap(cells, base, policy, field, draws):
    by_prompt = defaultdict(list)
    for rows in cells:
        row = rows[base]
        by_prompt[row["task"], str(row["qid"])].append((row[field], rows[policy][field]))
    strata = defaultdict(list)
    for (task, _), pairs in by_prompt.items():
        strata[task].append((sum(x for x, _ in pairs), sum(y for _, y in pairs)))
    b_sum = sum(x for pairs in strata.values() for x, _ in pairs)
    p_sum = sum(y for pairs in strata.values() for _, y in pairs)
    if not p_sum:
        return None
    randomizer = random.Random(621)
    estimates = []
    for _ in range(draws):
        sampled = [pair for pairs in strata.values() for pair in randomizer.choices(pairs, k=len(pairs))]
        estimates.append(sum(x for x, _ in sampled) / sum(y for _, y in sampled))
    estimates.sort()
    interval = [estimates[int((draws - 1) * quantile)] for quantile in (0.025, 0.975)]
    return {"speedup": b_sum / p_sum, "ci95": interval, "pairs": len(cells), "prompts": len(by_prompt)}


def compare(rows, base, policy, draws, common):
    exact = [cell for cell in rows if cell[base]["token_sha256"] == cell[policy]["token_sha256"]]
    joint = [cell for cell in rows if len({cell[m]["token_sha256"] for m in (*common, base, policy)}) == 1]
    result = {"all": bootstrap(rows, base, policy, "wall_s", draws),
              "exact": bootstrap(exact, base, policy, "wall_s", draws),
              "joint": bootstrap(joint, base, policy, "wall_s", draws),
              "ttft": bootstrap(rows, base, policy, "ttft_s", draws)}
    result["exact_pairs"] = len(exact)
    result["task"] = {task: bootstrap([cell for cell in rows if cell[base]["task"] == task], base, policy, "wall_s", draws)
                      for task in sorted({cell[base]["task"] for cell in rows})}
    return result


def summarize(path, baselines, common, draws):
    methods, rows = read_rows(path)
    if set(baselines + common) - set(methods):
        raise ValueError("a comparison method is missing from the run")
    comparisons = {base: {method: compare(rows, base, method, draws, common) for method in methods if method != base}
                   for base in baselines}
    details = {}
    for method in methods:
        observations = [cell[method] for cell in rows]
        actions = Counter()
        for row in observations:
            actions.update(row["actions"])
        emitted = sum(row["n"] for row in observations)
        wall = sum(row["wall_s"] for row in observations)
        verify_calls = sum(row["rounds"] for row in observations)
        details[method] = {"requests": len(rows), "actions": actions, "wall_s": wall,
                           "tokens": emitted, "tokens_per_wall_s": emitted / wall,
                           "tokens_per_round": emitted / verify_calls,
                           "alternate_branch_rounds": sum(row["confirmed_from_second_branch"] for row in observations),
                           "ttft_median_s": median(row["ttft_s"] for row in observations)}
    return {"requests_per_policy": len(rows), "common_anchors": common, "details": details, "comparisons": comparisons}


def paired_quality(path, name, baselines, draws):
    data = json.loads(path.read_text())[name]["request_scores"]
    requests = defaultdict(dict)
    for row in data:
        task, qid, rep = row["task"], str(row["qid"]), row["rep"]
        value = row.get("rougeL_f1", float(row.get("outcome") in {"pass", "correct"}))
        values = requests[task, qid, rep]
        if row["policy"] in values:
            raise ValueError("duplicate request score")
        values[row["policy"]] = value
    result = {}
    for base in baselines:
        pairs = defaultdict(lambda: defaultdict(list))
        for (task, qid, _), values in requests.items():
            if base not in values:
                raise ValueError(f"missing scores for {base}")
            for policy, value in values.items():
                pairs[task, policy][qid].append(value - values[base])
        for (task, policy), groups in pairs.items():
            prompts = [(sum(xs), len(xs)) for xs in groups.values()]
            rng = random.Random(309)
            estimates = []
            for _ in range(draws):
                sampled = rng.choices(prompts, k=len(prompts))
                estimates.append(sum(x for x, _ in sampled) / sum(n for _, n in sampled))
            estimates.sort()
            result.setdefault(base, {}).setdefault(task, {})[policy] = {
                "difference": sum(x for x, _ in prompts) / sum(n for _, n in prompts),
                "ci95": [estimates[int((draws - 1) * q)] for q in (0.025, 0.975)],
                "prompts": len(prompts), "pairs": sum(n for _, n in prompts)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("--baselines", default=["ar"], nargs="+")
    parser.add_argument("--common", default=[], nargs="+")
    parser.add_argument("--draws", type=int, default=4000)
    parser.add_argument("--quality", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    summary = summarize(args.observations, args.baselines, args.common, args.draws)
    if args.quality:
        summary["quality_differences"] = paired_quality(args.quality, args.observations.parent.name,
                                                        args.baselines, args.draws)
    rendered = json.dumps(summary, indent=2) + "\n"
    if args.out:
        args.out.write_text(rendered)
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
