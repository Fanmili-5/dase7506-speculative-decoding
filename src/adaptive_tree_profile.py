"""Fit a target-side topology rule using paired, pre-draft one-round interventions."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import quantiles

import torch

from adaptive_study import load_decoder, tokenized
from adaptive_tree import TreeDecoder, logit_gap
from adaptive_tree_study import provenance, select_examples
from benchmark import append, digest


ACTIONS = ("ar", "chain4", "chain6", "wide", "wide_late")
ANCHORS = (0, 6, 14, 28, 48, 76)


@torch.inference_mode()
def profile(args):
    examples = select_examples(args)
    decoder, tokenizer = load_decoder(args)
    tree = TreeDecoder(decoder)
    output = args.out / "observations.jsonl"
    existing = [json.loads(line) for line in output.read_text().splitlines()] if output.exists() else []
    seen = {(row["key"], row["rep"], row["action"]) for row in existing}
    if len(existing) != len(seen):
        raise ValueError("duplicate prefix measurements")
    warm = tokenized(tokenizer, examples[0]["text"])
    for action in ACTIONS:
        tree.run_topology(warm, cap=8, mode=action, max_rounds=1)
    for example in examples:
        tokens = tokenized(tokenizer, example["text"])
        reference = tree.run_topology(tokens, cap=args.cap, mode="ar", observe_target=True)
        ref = reference["tokens"]
        for anchor in ANCHORS:
            if len(ref) <= anchor:
                continue
            prefix = [*tokens, *ref[:anchor]]
            margin = reference["steps"][anchor - 1]["target_margin"] if anchor else None
            for lag_bin, lag in ((2, None),) if anchor == 0 else ((0, 0), (1, 4)):
                record_id = digest([example["task"], example["qid"], anchor, lag])
                if all((record_id, rep, action) in seen for rep in range(args.reps) for action in ACTIONS):
                    continue
                draft_cache = tree._draft_cache()
                start = 0 if lag is None else len(prefix) - 1 - lag
                if start > 0:
                    tree._forward(tree.draft, prefix[:start], draft_cache, 1)
                draft_gap = logit_gap(tree._prepare_draft(prefix, draft_cache)[0])
                order = list(ACTIONS)
                random.Random(record_id).shuffle(order)
                for rep in range(args.reps):
                    for action in order if rep % 2 == 0 else reversed(order):
                        if (record_id, rep, action) in seen:
                            continue
                        result = tree.run_topology(prefix, cap=args.cap - anchor, mode=action,
                                                   max_rounds=1, seeded_draft_lag=lag)
                        step = result["steps"][0]
                        emit = result["tokens"]
                        append(output, {"key": record_id, "task": example["task"], "qid": example["qid"],
                                        "anchor": anchor, "target_margin": margin, "draft_gap": draft_gap, "lag_bin": lag_bin,
                                        "rep": rep, "action": action, "n": len(emit), "ms": step["step_ms"],
                                        "exact_ref": emit == ref[anchor:anchor + len(emit)],
                                        "draft_ms": step["draft_ms"], "alt_branch": step["branch_two"]})
        print(f"profiled {example['task']} {example['qid']}", flush=True)


def choose(groups, allow_ar=True):
    scores = {}
    for action in ACTIONS:
        if action == "ar" and not allow_ar:
            continue
        time = sum(group[action]["ms"] for group in groups)
        tokens = sum(group[action]["n"] for group in groups)
        if tokens:
            scores[action] = time / tokens
    if not scores:
        return "ar" if allow_ar else "chain4", {}
    selected = min(scores, key=scores.get)
    # A small dead band avoids fitting the target gate to timing noise on calibration.
    if allow_ar and scores["ar"] < 1.02 * scores[selected]:
        selected = "ar"
    return selected, scores


def fit_feature(valid, field, allow_ar):
    usable = {g["ar"]["key"]: g["ar"][field] for g in valid if g["ar"][field] is not None}
    cutoffs = quantiles(list(usable.values()), n=3, method="inclusive")
    pooled = [choose([g for g in valid if g["ar"]["lag_bin"] == lag], allow_ar) for lag in range(3)]
    actions, cells = [], []
    for score_bin in range(3):
        cell_actions, counts = [], []
        for lag in range(3):
            part = [g for g in valid if g["ar"]["lag_bin"] == lag
                    and g["ar"][field] is not None
                    and sum(g["ar"][field] >= boundary for boundary in cutoffs) == score_bin]
            keys = {g["ar"]["key"] for g in part}
            selected, costs = choose(part, allow_ar) if len(keys) >= 8 else pooled[lag]
            cell_actions.append(selected)
            counts.append({"prefixes": len(keys), "cost_ms_token": costs, "used_pooled": len(keys) < 8})
        actions.append(cell_actions)
        cells.append(counts)
    return {"cutoffs": cutoffs, "actions": actions, "pooled_actions": [row[0] for row in pooled], "cells": cells}


def fit(path):
    grouped = defaultdict(dict)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        group = grouped[row["key"], row["rep"]]
        if row["action"] in group:
            raise ValueError("duplicate profile action")
        group[row["action"]] = row
    if any(set(group) != set(ACTIONS) for group in grouped.values()):
        raise ValueError("incomplete profile blocks")
    valid = [group for group in grouped.values() if all(row["exact_ref"] for row in group.values())]
    return {**fit_feature(valid, "target_margin", allow_ar=True),
            "drafter": fit_feature(valid, "draft_gap", allow_ar=False),
            "exact_window_reps": len(valid), "total_window_reps": len(grouped)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="models/target")
    parser.add_argument("--draft", default="models/draft")
    parser.add_argument("--draft-graph", type=int, default=4096)
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cap", type=int, default=96)
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--per-task", type=int, default=5)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--calibration-per-task", type=int, default=5)
    parser.add_argument("--split", choices=["calibration", "confirmation"], default="calibration")
    parser.add_argument("--fit-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
              if key != "fit_only"}
    config_path = args.out / "manifest.json"
    if not args.fit_only:
        config["provenance"] = provenance()
        if config_path.exists() and json.loads(config_path.read_text()) != config:
            raise ValueError("profile settings changed")
        config_path.write_text(json.dumps(config, indent=2) + "\n")
        profile(args)
    elif not config_path.exists():
        raise ValueError("profile manifest is missing")
    route = fit(args.out / "observations.jsonl")
    (args.out / "route.json").write_text(json.dumps(route, indent=2) + "\n")
    (args.out / "DONE").write_text(f"{route['total_window_reps']} windows\n")


if __name__ == "__main__":
    main()
