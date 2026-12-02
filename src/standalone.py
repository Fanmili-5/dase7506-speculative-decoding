"""Measure ordinary decoding for each checkpoint on the same short, fixed-length workload."""
import argparse
import json
import random
from pathlib import Path

from benchmark import WARMUPS, server
from extension import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("server", "models", "data-dir", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--port", default=18742, type=int)
    args = parser.parse_args()
    code = load(args.data_dir, code_holdout=True)[:4]
    math = [r for r in load(args.data_dir) if r["task"] == "gsm8k"][:4]
    args.out.mkdir(parents=True, exist_ok=True)
    for rep, order in enumerate([["0.8B", "4B", "9B"], ["9B", "4B", "0.8B"]]):
        prompts = code + math
        random.Random(701 + rep).shuffle(prompts)
        for size in order:
            args.target = args.models / f"Qwen3.5-{size}-BF16.gguf"
            tag = f"standalone-{rep}-{size}"
            dest = args.out / (tag + ".jsonl")
            if dest.exists():
                prior = [json.loads(line) for line in dest.read_text().splitlines()]
                if len(prior) != len(prompts) or {r["qid"] for r in prior} != {r["qid"] for r in prompts}:
                    raise ValueError(f"Incomplete block: {tag}")
                continue
            block = []
            with server(args, 0, tag) as client:
                for text in WARMUPS:
                    client.complete(client.tokenize(text), 24, [])
                for row in prompts:
                    prompt = client.tokenize(row["text"])
                    response = json.load(client.request("POST", "/completion", {
                        "prompt": prompt, "n_predict": 64, "ignore_eos": True,
                        "stream": False, "cache_prompt": False, "temperature": 0,
                        "seed": 23, "top_k": 1, "samplers": ["top_k"],
                    }))
                    timings = response["timings"]
                    if response["tokens_predicted"] != 64 or timings["predicted_n"] != 64:
                        raise ValueError("Fixed-length control did not generate 64 tokens")
                    block.append(dict(rep=rep, model=size, qid=row["qid"], task=row["task"],
                                      input_tokens=len(prompt), output_tokens=64,
                                      engine_decode_ms=timings["predicted_ms"]))
            dest.write_text("".join(json.dumps(r) + "\n" for r in block))
            print(f"{tag} complete", flush=True)


if __name__ == "__main__":
    main()
