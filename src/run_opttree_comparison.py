"""Interleave the frozen draft selector with upstream OPT-Tree on Qwen3."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from time import time_ns

import torch

from adaptive_decode import Policy
from adaptive_study import load_decoder, tokenized
from adaptive_tree import TreeDecoder
from adaptive_tree_study import provenance
from adaptive_tree_summary import read_rows, summarize
from benchmark import append, digest
from opttree_qwen import OptTreeQwen, UPSTREAM_REVISION, UPSTREAM_TREE_SHA256, load_upstream_tree


WIDTHS = (6, 12, 24, 60)
REPS = 2
CAP = 192
THRESHOLD = 0.5
MAX_DEPTH = 10


def cohort(path):
    raw = path.read_bytes()
    examples = list(map(json.loads, raw.splitlines()))
    return examples, hashlib.sha256(raw).hexdigest()


def identity(example):
    return f"{example['task']}::{example['qid']}"


def run_matrix(directory, examples, tokens, methods, manifest, run):
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {**manifest, "selected": [identity(example) for example in examples], "policies": methods, "reps": REPS}
    manifest_file = directory / "manifest.json"
    if manifest_file.exists() and json.loads(manifest_file.read_text()) != manifest:
        raise ValueError(f"experiment settings changed for {directory}")
    manifest_file.write_text(json.dumps(manifest, indent=2) + "\n")
    output = directory / "observations.jsonl"
    existing = list(map(json.loads, output.read_text().splitlines())) if output.exists() else []
    completed = {(identity(row), row["rep"], row["policy"]) for row in existing}
    if len(completed) != len(existing):
        raise ValueError("duplicate timing observations")
    expected = {(identity(example), rep, method) for example in examples for rep in range(REPS) for method in methods}
    if not completed <= expected:
        raise ValueError("existing timings contain unrequested cells")
    if completed == expected:
        (directory / "DONE").write_text(f"{len(completed)} rows\n")
        return output

    for method in methods:
        run(tokens[0], method, 14)
    rotations = [index % len(methods) for index in range(len(examples))]
    random.Random(610).shuffle(rotations)
    for rep in range(REPS):
        order = list(range(len(examples)))
        random.Random(611 + rep).shuffle(order)
        for index in order:
            example, prompt = examples[index], tokens[index]
            rotation = rotations[index]
            policies = methods[rotation:] + methods[:rotation]
            if rep % 2:
                policies.reverse()
            for method in policies:
                key = identity(example), rep, method
                if key in completed:
                    continue
                started = time_ns()
                result = run(prompt, method, CAP)
                generated, steps = result.pop("tokens"), result.pop("steps")
                if not 0 < len(generated) <= CAP:
                    raise ValueError("invalid evaluated output length")
                append(output, {"task": example["task"], "qid": str(example["qid"]), "rep": rep,
                                "policy": method, "input_hash": digest(prompt), "input_n": len(prompt),
                                "started_unix_ns": started, "tokens": generated, "n": len(generated),
                                "token_sha256": digest(generated), "rounds": len(steps),
                                "actions": Counter(step["action"] for step in steps),
                                "confirmed_from_second_branch": sum(step.get("branch_two", False) for step in steps),
                                "accepted": sum(step["accepted"] for step in steps),
                                "drafted": sum(step["drafted"] for step in steps),
                                "draft_forwards": (sum(step["draft_forwards"] for step in steps)
                                                   if method.startswith("opttree") else None),
                                "draft_ms": sum(step["draft_ms"] for step in steps), **result})
                completed.add(key)
                print(f"{directory.name} {example['task']} {example['qid']} {rep} {method} "
                      f"{len(generated)} tokens {result['wall_s']:.4f}s", flush=True)
    (directory / "DONE").write_text(f"{len(completed)} rows\n")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="models/target")
    parser.add_argument("--draft", default="models/draft")
    parser.add_argument("--opttree", type=Path, required=True)
    parser.add_argument("--route", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.dtype, args.device, args.draft_graph = "bf16", "cuda", 4096
    upstream = load_upstream_tree(args.opttree)
    calibration, calibration_sha = cohort(args.calibration)
    examples, test_sha = cohort(args.prompts)
    tasks = ("mbpp", "svamp", "dialogsum", "squad")
    for rows, count in ((calibration, 4), (examples, 30)):
        if (Counter(row["task"] for row in rows) != dict.fromkeys(tasks, count)
                or len({identity(row) for row in rows}) != len(rows)):
            raise ValueError("unexpected calibration or test cohort")
    if {identity(row) for row in calibration} & {identity(row) for row in examples}:
        raise ValueError("calibration and evaluation cohorts overlap")

    route_bytes = args.route.read_bytes()
    route = json.loads(route_bytes)["drafter"]
    decoder, tokenizer = load_decoder(args)
    tree = TreeDecoder(decoder)
    adapters = {f"opttree{n}": OptTreeQwen(tree, upstream, n, THRESHOLD, MAX_DEPTH) for n in WIDTHS}

    def run(prompt, method, cap, validate=False):
        if method == "drafter":
            return tree.run_topology(prompt, cap=cap, mode="drafter", cutoffs=route["cutoffs"], actions=route["actions"])
        return adapters[method].run(prompt, cap, validate)

    if args.smoke:
        for task in tasks:
            example = next(row for row in examples if row["task"] == task)
            prompt = tokenized(tokenizer, example["text"])
            reference = decoder.run(prompt, cap=32, k=1, policy=Policy("ar"))["tokens"]
            for method in ("drafter", *adapters):
                result = run(prompt, method, 32, validate=True)
                tokens = result["tokens"]
                prefix = next((i for i, (a, b) in enumerate(zip(tokens, reference)) if a != b),
                              min(len(tokens), len(reference)))
                if prefix == 0 or not 0 < len(tokens) <= 32:
                    raise RuntimeError(f"invalid greedy smoke output for {task}/{method}")
                print(task, method, "shared prefix", prefix, "output lengths", len(reference), len(tokens), flush=True)
        return

    device = torch.cuda.get_device_properties(0)
    sources = provenance()
    for name in ("opttree_qwen.py", Path(__file__).name):
        sources["source_sha256"][name] = hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    common = {"target": args.target, "draft": args.draft, "draft_graph": 4096, "cap": CAP,
              "threshold": THRESHOLD, "max_depth": MAX_DEPTH, "width_candidates": list(WIDTHS),
              "upstream_commit": UPSTREAM_REVISION, "upstream_tree_sha256": UPSTREAM_TREE_SHA256,
              "route_sha256": hashlib.sha256(route_bytes).hexdigest(), "route": route,
              "device": device.name, "device_uuid": str(device.uuid), "device_memory_bytes": device.total_memory,
              "provenance": sources}
    cal_input = [tokenized(tokenizer, row["text"]) for row in calibration]
    test_input = [tokenized(tokenizer, row["text"]) for row in examples]
    if set(map(digest, cal_input)) & set(map(digest, test_input)):
        raise ValueError("calibration and test share tokenized prompts")
    cal_path = run_matrix(args.out / "calibration", calibration, cal_input, list(adapters),
                          {**common, "prompts_sha256": calibration_sha}, run)
    _, calibration_rows = read_rows(cal_path)
    costs = {method: sum(cell[method]["wall_s"] for cell in calibration_rows)
                     / sum(cell[method]["n"] for cell in calibration_rows) for method in adapters}
    best = min(costs, key=costs.get)
    print(f"Frozen OPT-Tree choice: {best} from {costs}", flush=True)
    baselines = list(dict.fromkeys((best, "opttree6")))
    test_path = run_matrix(args.out / "test", examples, test_input, ["drafter", *baselines],
                           {**common, "prompts_sha256": test_sha, "selected_opt_tree": best,
                            "calibration_sha256": calibration_sha, "calibration_s_per_token": costs}, run)
    summary = summarize(test_path, baselines, [], 4000)
    (test_path.parent / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
