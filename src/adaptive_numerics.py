"""Inspect greedy divergences using one identical committed prefix in two target-forward shapes."""

import argparse
import json
from pathlib import Path

from adaptive_study import SMOKE, load_decoder, tokenized


def first_difference(left, right):
    for i, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return i
    return None


def ranking(logits):
    top = logits.float().topk(5)
    return {"top_ids": top.indices.tolist(), "top_scores": top.values.tolist(),
            "greedy": int(logits.argmax().item())}


def check(decoder, prompt, reference, positions, width):
    import torch
    from transformers import DynamicCache

    anchor, divergent = positions
    prefix = prompt + reference[:anchor]
    tail = [prefix[-1], *reference[anchor:anchor + width]]
    if divergent - anchor >= len(tail):
        raise ValueError("position outside verification window")
    with torch.inference_mode():
        earlier = prefix[:-1]
        results = []
        for batched in (False, True):
            cache = DynamicCache(config=decoder.target.config)
            if earlier:
                decoder._forward(decoder.target, earlier, cache, 1)
            for j, token in enumerate(tail):
                if batched:
                    logits = decoder._forward(decoder.target, tail, cache, len(tail))[divergent - anchor]
                    break
                logits = decoder._forward(decoder.target, [token], cache, 1)[0]
                if j == divergent - anchor:
                    break
            results.append(logits.float())
        serial, batched = results
        return {"serial": ranking(serial), "batched": ranking(batched),
                "max_absolute_logit_difference": float((serial - batched).abs().max().item())}


def replay(decoder, prompt, reference, position, row):
    from adaptive_decode import Policy

    captures = []
    forward = decoder._forward
    target_position = len(prompt) + position - 1

    def capture(model, ids, cache, keep):
        start = cache.get_seq_length() if model is decoder.target else None
        logits = forward(model, ids, cache, keep)
        if start is not None and start <= target_position < start + len(ids) and keep == len(ids):
            offset = target_position - start
            captures.append((start, ids, ranking(logits[offset])))
        return logits

    decoder._forward = capture
    responses = {}
    try:
        for name in ("ar", row["policy"]):
            captures.clear()
            result = decoder.run(prompt, cap=row["cap"], k=row["k"], policy=Policy(name, 1.2), trace=True)
            exact_prefix = result["tokens"][:position] == reference[:position]
            responses[name] = {"same_reference_prefix": exact_prefix,
                               "same_recorded_tokens": result["tokens"] == (reference if name == "ar" else row["tokens"]),
                               "committed_token": result["tokens"][position] if len(result["tokens"]) > position else None,
                               "target_calls_containing_position": [
                                   {"cached_positions": start, "input_tokens": ids, **ranks}
                                   for start, ids, ranks in captures]}
    finally:
        decoder._forward = forward
    return responses


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("target", "draft", "rows", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args()
    rows = [json.loads(line) for line in args.rows.read_text().splitlines()]
    baselines = {(r["qid"], r["rep"]): r for r in rows if r["policy"] == "ar"}
    prompts = dict(SMOKE)
    decoder, tokenizer = load_decoder(args)
    output = []
    seen = set()
    for row in rows:
        baseline = baselines[(row["qid"], row["rep"])]
        position = first_difference(row["tokens"], baseline["tokens"])
        if position is None:
            continue
        step = next(s for s in row["steps"] if s["position"] <= position < s["position"] + s["count"])
        key = row["qid"], row["rep"], step["position"], position, step["drafted"]
        if key in seen:
            continue
        seen.add(key)
        prompt = tokenized(tokenizer, prompts[row["qid"]])
        result = check(decoder, prompt, baseline["tokens"], (step["position"], position), step["drafted"])
        if row["policy"] in {"margin", "layer", "drift"}:
            result["live_replay"] = replay(decoder, prompt, baseline["tokens"], position, row)
        output.append({"qid": row["qid"], "rep": row["rep"], "policy": row["policy"],
                       "first_divergent_position": position, "verify_round_start": step["position"],
                       "drafted": step["drafted"], "observed_ar_token": baseline["tokens"][position],
                       "observed_policy_token": row["tokens"][position], **result})
    args.out.write_text(json.dumps(output, indent=2) + "\n")
    print(f"reconstructed {len(output)} distinct first-divergence cases")


if __name__ == "__main__":
    main()
