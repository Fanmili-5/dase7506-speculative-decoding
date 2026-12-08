"""Measure one-row and padded seven-row target-only steps at the same prefix."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from transformers import DynamicCache

from adaptive_study import load_decoder, tokenized
from adaptive_tree import TreeDecoder


@torch.inference_mode()
def measure(args):
    decoder, tokenizer = load_decoder(args)
    tree = TreeDecoder(decoder)
    inputs = [json.loads(line) for line in args.prompts.read_text().splitlines()]
    ordered = [(tokenized(tokenizer, row["text"]), row["task"], row["qid"]) for row in inputs]
    ordered.sort(key=lambda record: (len(record[0]), record[1], record[2]))
    ranks = [round((len(ordered) - 1) * fraction) for fraction in (0.05, 0.20, 0.40, 0.60, 0.80, 0.95)]
    observations = []
    for rank in ranks:
        tokens, task, qid = ordered[rank]
        cache = DynamicCache(config=tree.target.config)
        prefix, root = tokens[:-1], [tokens[-1]]
        if prefix:
            tree._forward(tree.target, prefix, cache, 1)
        for rep in range(-4, args.reps):
            timings, guesses = {}, {}
            for width in ((1, 7) if rep % 2 == 0 else (7, 1)):
                torch.cuda.synchronize(tree.device)
                start = perf_counter()
                if width == 1:
                    logits = tree._forward(tree.target, root, cache, 1)
                else:
                    logits = tree.tree_verify(cache, root, 0, 7, branched=False)
                guesses[width] = int(logits[0].argmax().item())
                tree._rewind(cache, len(prefix))
                torch.cuda.synchronize(tree.device)
                timings[width] = (perf_counter() - start) * 1000
            if rep >= 0:
                observations.append({"task": task, "qid": qid, "prefix_tokens": len(prefix), "rep": rep,
                                     "native_ms": timings[1], "padded_ms": timings[7],
                                     "same_token": guesses[1] == guesses[7]})
    return {"native_ms": median(row["native_ms"] for row in observations),
            "padded_ms": median(row["padded_ms"] for row in observations),
            "paired_speedup_median": median(row["padded_ms"] / row["native_ms"] for row in observations),
            "same_token": sum(row["same_token"] for row in observations),
            "rows": observations}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--draft", default="models/draft")
    parser.add_argument("--draft-graph", type=int, default=4096)
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=24)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("repetitions must be positive")
    args.out.write_text(json.dumps(measure(args), indent=2) + "\n")


if __name__ == "__main__":
    main()
