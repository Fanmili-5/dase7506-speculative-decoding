"""Intervene on the two draft shapes at prefixes visited by live target feedback."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

from analyze_matched_route import speedup


SHAPES = ("wide", "chain6")


def profile(args):
    from adaptive_study import load_decoder, tokenized
    from adaptive_tree import TreeDecoder

    decoder, tokenizer = load_decoder(args)
    tree = TreeDecoder(decoder)
    per_task = defaultdict(list)
    for line in args.prompts.read_text().splitlines():
        row = json.loads(line)
        if len(per_task[row["task"]]) < 6:
            per_task[row["task"]].append(row)
    observations = []
    for cases in per_task.values():
        for row in cases:
            tokens = tokenized(tokenizer, row["text"])
            reference = tree.run_topology(tokens, cap=192, mode="feedback_shape")
            emitted = reference["tokens"]
            eligible = [step for step in reference["steps"][1:] if step["action"] in SHAPES]
            if not eligible:
                continue
            indices = {round((len(eligible) - 1) * i / 5) for i in range(6)}
            for index in sorted(indices):
                step = eligible[index]
                offset = step["position"]
                prefix = [*tokens, *emitted[:offset]]
                lag = step["lag"]
                # Warm both layouts at this input shape before the paired measurements.
                for rep in (-1, 0, 1):
                    order = SHAPES if (index + rep) % 2 else reversed(SHAPES)
                    for action in order:
                        result = tree.run_topology(prefix, cap=192 - offset, mode=action,
                                                   max_rounds=1, seeded_draft_lag=lag)
                        out = result["tokens"]
                        if rep >= 0:
                            observations.append({"task": row["task"], "qid": row["qid"], "offset": offset,
                                                 "lag": lag, "rep": rep, "action": action,
                                                 "routed_action": step["action"], "n": len(out),
                                                 "ms": result["steps"][0]["step_ms"],
                                                 "exact": out == emitted[offset:offset + len(out)]})
    return observations


def summarize(observations):
    by_state = defaultdict(dict)
    for row in observations:
        state = row["task"], str(row["qid"]), row["offset"], row["lag"]
        key = row["rep"], row["action"]
        if key in by_state[state]:
            raise ValueError("duplicate prefix measurement")
        by_state[state][key] = row
    expected = {(rep, action) for rep in range(2) for action in SHAPES}
    by_prompt = defaultdict(list)
    for (task, qid, position, lag), block in by_state.items():
        if set(block) != expected or len({row["routed_action"] for row in block.values()}) != 1:
            raise ValueError("incomplete prefix intervention")
        if not all(row["exact"] for row in block.values()):
            continue
        phase = 0 if position < 16 else 1 if position < 48 else 2
        stratum = task, phase, lag
        work = {action: (sum(block[rep, action]["ms"] for rep in range(2)),
                         sum(block[rep, action]["n"] for rep in range(2))) for action in SHAPES}
        by_prompt[task, qid].append((stratum, work, block[0, "wide"]["routed_action"]))
    groups = defaultdict(list)
    for (task, _), states in by_prompt.items():
        groups[task].append(states)
    result = speedup(list(by_prompt.values()))
    randomizer = random.Random(189)
    draws = 4000
    values = sorted(speedup([prompt for task in groups.values()
                              for prompt in randomizer.choices(task, k=len(task))])["speedup"]
                    for _ in range(draws))
    return {**result, "ci95": [values[int((draws - 1) * q)] for q in (0.025, 0.975)],
            "tested_prefixes": len(by_state), "matched_prefixes": sum(map(len, by_prompt.values())),
            "matched_prompts": len(by_prompt)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="models/target")
    parser.add_argument("--draft", default="models/draft")
    parser.add_argument("--draft-graph", type=int, default=4096)
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reduce-only", action="store_true")
    args = parser.parse_args()
    if args.reduce_only:
        observations = json.loads(args.out.read_text())["observations"]
    else:
        if not args.prompts:
            parser.error("a fresh run needs --prompts")
        observations = profile(args)
    args.out.write_text(json.dumps({"summary": summarize(observations), "observations": observations}, indent=2) + "\n")


if __name__ == "__main__":
    main()
