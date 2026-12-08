"""Compare draft-confidence routing with a state-independent action mixture."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

from adaptive_tree_summary import compare, read_rows
from benchmark import append, digest


LIVE = "drafter"
CONTROL = "draft_mix"
CAP = 192


class BlindLagChoices:
    def __init__(self, schedule):
        self.schedule = iter(schedule)

    def __getitem__(self, cache_lag_bin):
        return "wide" if cache_lag_bin == 2 else next(self.schedule)


class BlindScoreChoices:
    def __init__(self, schedule):
        self.by_lag = BlindLagChoices(schedule)

    def __getitem__(self, _score_bin):
        return self.by_lag


def mixture(source):
    methods, cells = read_rows(source)
    if LIVE not in methods:
        raise ValueError("mixture fitting needs past draft-gap observations")
    counters = defaultdict(Counter)
    for cell in cells:
        row = cell[LIVE]
        counters[row["task"]].update({action: count for action, count in row["actions"].items() if action != "ar"})
        counters[row["task"]]["wide"] -= 1
    if any(sum(counts.values()) <= 0 or any(value < 0 for value in counts.values()) for counts in counters.values()):
        raise ValueError("invalid counts after removing the common first fork")
    return {task: dict(sorted(counts.items())) for task, counts in sorted(counters.items())}


def analysis(path):
    _, cells = read_rows(path)
    shares = defaultdict(lambda: defaultdict(Counter))
    for cell in cells:
        for policy, row in cell.items():
            actions = {action: count for action, count in row["actions"].items() if action != "ar"}
            actions["wide"] -= 1
            shares[policy][row["task"]].update(actions)
    return {"comparison": compare(cells, CONTROL, LIVE, 4000, []),
            "action_counts_without_first_fork": shares,
            "requests_per_policy": len(cells)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="models/target")
    parser.add_argument("--draft", default="models/draft")
    parser.add_argument("--draft-graph", type=int, default=4096)
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--device", default="cuda")
    for field in ("prompts", "route", "calibration"):
        parser.add_argument("--" + field, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reduce-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / "observations.jsonl"
    summary_file = args.out / "summary.json"
    if args.reduce_only:
        summary_file.write_text(json.dumps(analysis(output), indent=2) + "\n")
        return
    if not (args.prompts and args.route and args.calibration):
        parser.error("a fresh run needs --prompts, --route and --calibration")
    from adaptive_study import load_decoder, tokenized
    from adaptive_tree import TreeDecoder
    from adaptive_tree_study import provenance

    raw = args.prompts.read_bytes()
    examples = list(map(json.loads, raw.splitlines()))
    ids = [f"{row['task']}::{row['qid']}" for row in examples]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("prompts must be nonempty and have unique task IDs")
    route = json.loads(args.route.read_text())["drafter"]
    if any(action_row[2] != "wide" or "ar" in action_row for action_row in route["actions"]):
        raise ValueError("control expects a common first fork and no voluntary skips")
    weights = mixture(args.calibration)
    sources = provenance()
    sources["source_sha256"][Path(__file__).name] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    manifest = {"selected": ids, "reps": 2, "cap": CAP, "policies": [LIVE, CONTROL], "route": route,
                "mixture_weights": weights, "prompts_sha256": hashlib.sha256(raw).hexdigest(),
                "calibration_sha256": hashlib.sha256(args.calibration.read_bytes()).hexdigest(),
                "target": args.target, "draft": args.draft, "draft_graph": args.draft_graph, "provenance": sources}
    manifest_file = args.out / "manifest.json"
    if manifest_file.exists() and json.loads(manifest_file.read_text()) != manifest:
        raise ValueError("draft mixing experiment configuration changed")
    manifest_file.write_text(json.dumps(manifest, indent=2) + "\n")
    existing = list(map(json.loads, output.read_text().splitlines())) if output.exists() else []
    known = {(row["task"], str(row["qid"]), row["rep"], row["policy"]) for row in existing}
    if len(known) != len(existing):
        raise ValueError("duplicate stored measurements")
    decoder, tokenizer = load_decoder(args)
    tree = TreeDecoder(decoder)
    inputs = [tokenized(tokenizer, row["text"]) for row in examples]

    def run(tokens, policy, task, cap, seed):
        actions = route["actions"]
        if policy == CONTROL:
            frequencies = weights[task]
            picked = random.Random(seed).choices(list(frequencies), weights=list(frequencies.values()), k=cap)
            actions = BlindScoreChoices(picked)
        return tree.run_topology(tokens, cap=cap, mode="drafter", cutoffs=route["cutoffs"], actions=actions)

    for policy in (LIVE, CONTROL):
        run(inputs[0], policy, examples[0]["task"], 14, 0)
    for rep in range(2):
        order = list(range(len(examples)))
        random.Random(507 + rep).shuffle(order)
        for index in order:
            example, tokens = examples[index], inputs[index]
            task, qid = example["task"], str(example["qid"])
            fingerprint = digest(tokens)
            policies = (LIVE, CONTROL) if (index + rep) % 2 else (CONTROL, LIVE)
            for policy in policies:
                key = task, qid, rep, policy
                if key in known:
                    continue
                result = run(tokens, policy, task, CAP, int(fingerprint[:14], 16) + rep)
                generated, steps = result.pop("tokens"), result.pop("steps")
                append(output, {"task": task, "qid": qid, "rep": rep, "policy": policy, "input_hash": fingerprint,
                                "tokens": generated, "token_sha256": digest(generated), "n": len(generated),
                                "rounds": len(steps), "actions": Counter(step["action"] for step in steps),
                                "draft_ms": sum(step["draft_ms"] for step in steps), **result})
                print(f"{rep} {task} {qid} {policy}: {result['wall_s']:.3f}s", flush=True)
                known.add(key)
    (args.out / "DONE").write_text(f"{len(known)} rows\n")
    summary_file.write_text(json.dumps(analysis(output), indent=2) + "\n")


if __name__ == "__main__":
    main()
