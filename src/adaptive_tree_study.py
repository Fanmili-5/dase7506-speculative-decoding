"""Interleave packed-tree and fixed-chain decoding on single-GPU requests."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
from time import time_ns

import torch
import transformers

from adaptive_decode import Policy
from adaptive_study import load_decoder, prompts, tokenized
from adaptive_tree import TreeDecoder
from benchmark import append, digest


NATIVE = {"ar": 0, "fixed2": 2, "fixed4": 4, "fixed6": 6, "fixed8": 8, "fixed16": 16}
PACKED = ("ar-shaped", "chain2", "chain4", "chain6", "chain6_skip", "wide", "wide_top1", "wide_late",
          "feedback", "feedback_locus", "feedback_shape", "feedback_skip_native", "shape_mix",
          "target", "pooled", "drafter", "cache_lag", "cache_lag_scored")
EAGER = {"eager4": 4, "eager8": 8}
CONFIDENCE_CHAIN = "confidence_chain"


def provenance():
    code = Path(__file__).resolve().parent
    sources = ("adaptive_tree.py", "adaptive_tree_study.py", "adaptive_tree_profile.py", "adaptive_decode.py",
               "adaptive_graph_draft.py", "adaptive_study.py", "benchmark.py", "extension.py")
    return {"torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
            "source_sha256": {name: hashlib.sha256((code / name).read_bytes()).hexdigest() for name in sources}}


def select_examples(args):
    if args.prompts_jsonl:
        args.split = "external"
        examples = [json.loads(line) for line in args.prompts_jsonl.read_text().splitlines()]
        keys = [(row["task"], str(row["qid"])) for row in examples]
        if not examples or len(set(keys)) != len(examples) or any(not row["text"].strip() for row in examples):
            raise ValueError("prompt file must contain unique, nonempty task examples")
        return examples
    if args.split == "smoke":
        args.stage = "smoke"
        return prompts(args)
    args.stage = "full"
    limit = args.per_task
    args.per_task += args.offset
    groups = defaultdict(list)
    for row in prompts(args):
        groups[row["task"]].append(row)
    args.per_task = limit
    if any(len(rows) < args.offset + limit for rows in groups.values()):
        raise ValueError("requested prompt cohort contains an unavailable slice")
    return [row for group in groups.values() for row in group[args.offset:args.offset + limit]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="models/target")
    parser.add_argument("--draft", default="models/draft")
    parser.add_argument("--draft-graph", type=int, default=4096)
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--prompts-jsonl", type=Path, help="Use all prompts in an externally frozen cohort file")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=["smoke", "calibration", "test", "confirmation"], default="smoke")
    parser.add_argument("--cap", type=int, default=64)
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--per-task", type=int, default=5)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--calibration-per-task", type=int, default=5)
    parser.add_argument("--route", type=Path)
    parser.add_argument("--mix-profile", type=Path, help="Frozen per-task chain probabilities for shape_mix")
    parser.add_argument("--policies", choices=(*NATIVE, *PACKED, *EAGER, CONFIDENCE_CHAIN), nargs="+",
                        default=["ar", "fixed4", "ar-shaped", "chain4", "chain6", "wide", "feedback"])
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()
    if len(set(args.policies)) != len(args.policies) or args.reps < 1 or args.cap < 1:
        parser.error("policies must be unique and cap and repetitions must be positive")
    greedy_only = {*EAGER, CONFIDENCE_CHAIN}
    if not math.isfinite(args.temperature) or args.temperature < 0 or (args.temperature and greedy_only.intersection(args.policies)):
        parser.error("temperature must be finite and nonnegative, and eager and confidence-chain baselines are greedy only")
    route = json.loads(args.route.read_text()) if args.route else None
    calibrated = {"target", "pooled", "drafter", "cache_lag", "cache_lag_scored"}
    if calibrated.intersection(args.policies) and not route:
        parser.error("calibrated policies need a frozen profile")
    examples = select_examples(args)
    mix = json.loads(args.mix_profile.read_text()) if args.mix_profile else {}
    if "shape_mix" in args.policies and any(
            row["task"] not in mix or not 0 <= mix[row["task"]] <= 1 for row in examples):
        parser.error("shape_mix needs a valid frozen probability for each task")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    manifest["selected"] = [f"{row['task']}::{row['qid']}" for row in examples]
    if args.prompts_jsonl:
        manifest["prompts_sha256"] = hashlib.sha256(args.prompts_jsonl.read_bytes()).hexdigest()
    manifest["route_profile"] = route
    if args.mix_profile:
        manifest["mix_probabilities"] = mix
    manifest["provenance"] = provenance()
    manifest_path = args.out / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("configuration changed. Choose a fresh output directory")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    output = args.out / "observations.jsonl"
    existing = [json.loads(line) for line in output.read_text().splitlines()] if output.exists() else []
    known = {(row["task"], str(row["qid"]), row["rep"], row["policy"]) for row in existing}
    if len(known) != len(existing):
        raise ValueError("duplicate observations in existing run")
    decoder, tokenizer = load_decoder(args)
    packed = TreeDecoder(decoder)
    token_lists = [tokenized(tokenizer, row["text"]) for row in examples]

    def run(tokens, mode, cap, task, seed=0):
        if mode == CONFIDENCE_CHAIN:
            return decoder.run(tokens, cap=cap, k=6, policy=Policy(CONFIDENCE_CHAIN, threshold=0.4))
        if mode in NATIVE:
            k = NATIVE[mode]
            if args.temperature:
                return packed.run_topology(tokens, cap=cap, mode=f"chain{k}" if k else "ar", shape=0,
                                           temperature=args.temperature, seed=seed)
            return decoder.run(tokens, cap=cap, k=k or 1, policy=Policy("sd" if k else "ar"))
        if mode in EAGER:
            graph = decoder.graph_draft
            decoder.graph_draft = None
            try:
                return decoder.run(tokens, cap=cap, k=EAGER[mode], policy=Policy("sd"))
            finally:
                decoder.graph_draft = graph
        kwargs = {}
        topology = "ar" if mode == "ar-shaped" else mode
        if mode in {"target", "pooled"}:
            kwargs["cutoffs"] = route["cutoffs"]
            kwargs["actions"] = route["actions"] if mode == "target" else [route["pooled_actions"]] * 3
        elif mode in {"drafter", "cache_lag", "cache_lag_scored"}:
            profile = route["drafter"]
            if mode == "cache_lag":
                kwargs["actions"] = profile["pooled_actions"]
            else:
                topology = "drafter"
                kwargs["cutoffs"] = profile["cutoffs"]
                kwargs["actions"] = (profile["actions"] if mode == "drafter"
                                     else [profile["pooled_actions"]] * len(profile["actions"]))
        elif mode == "shape_mix":
            kwargs["mix_probability"] = mix[task]
        return packed.run_topology(tokens, cap=cap, mode=topology,
                                   temperature=args.temperature, seed=seed, **kwargs)

    for mode in args.policies:
        run(token_lists[0], mode, min(14, args.cap), examples[0]["task"])
    rotations = list(range(len(args.policies))) * (len(examples) // len(args.policies) + 1)
    random.Random(905).shuffle(rotations)
    for rep in range(args.reps):
        order = list(range(len(examples)))
        random.Random(907 + rep).shuffle(order)
        for i in order:
            example, tokens = examples[i], token_lists[i]
            seed = int(digest(tokens)[:14], 16) + rep
            rotate = rotations[i]
            modes = args.policies[rotate:] + args.policies[:rotate]
            if rep % 2:
                modes = list(reversed(modes))
            for mode in modes:
                key = example["task"], str(example["qid"]), rep, mode
                if key in known:
                    continue
                started_ns = time_ns()
                result = run(tokens, mode, args.cap, example["task"], seed)
                output_tokens, steps = result.pop("tokens"), result.pop("steps")
                row = {"qid": example["qid"], "task": example["task"], "rep": rep, "policy": mode,
                       "input_hash": digest(tokens), "input_n": len(tokens), "started_unix_ns": started_ns,
                       "n": len(output_tokens), "tokens": output_tokens, "token_sha256": digest(output_tokens),
                       **result, "rounds": len(steps), "actions": Counter(step.get("action", mode) for step in steps),
                       "confirmed_from_second_branch": sum(step.get("branch_two", False) for step in steps),
                       "deliberate_skips": sum(step.get("deliberate_skip", False) for step in steps),
                       "native_skips": sum(step.get("native_skip", False) for step in steps),
                       "drafted": sum(step["drafted"] for step in steps), "accepted": sum(step["accepted"] for step in steps),
                       "draft_ms": sum(step["draft_ms"] for step in steps),
                       "resume_rows": sum(step["catchup_rows"] for step in steps)}
                if args.temperature:
                    row["sampling_seed"] = seed
                if args.trace:
                    row["steps"] = steps
                append(output, row)
                known.add(key)
                print(f"{rep} {row['task']} {row['qid']} {mode}: {row['n']} tokens in {row['wall_s']:.3f}s, "
                      f"{row['confirmed_from_second_branch']} alternative branches", flush=True)
    (args.out / "DONE").write_text(f"{len(known)} rows\n")


if __name__ == "__main__":
    main()
