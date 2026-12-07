"""Check tree attention paths and KV compaction against independent Qwen3 replay."""

import argparse
import json
import random

import torch
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM

from adaptive_decode import Decoder
from adaptive_tree import PackedDraftPair, TreeDecoder, acceptance_path, branch_template, compact_cache, sample_rows


@torch.inference_mode()
def check_target():
    torch.set_num_threads(1)
    config = Qwen3Config(vocab_size=89, hidden_size=48, intermediate_size=96, head_dim=12,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         max_position_embeddings=256)
    config._attn_implementation = "sdpa"
    torch.manual_seed(810)
    target = Qwen3ForCausalLM(config).double().eval()
    plain = Decoder(target, target, [])
    tree = TreeDecoder.__new__(TreeDecoder)
    tree.__dict__.update(plain.__dict__)
    tree.layouts = {}
    rng = random.Random(365)
    sample_rng = random.Random(797)
    checked_nodes = checked_replays = 0

    def new_tokens(count):
        return [rng.randrange(config.vocab_size) for _ in range(count)]

    def logits(ids):
        return target(input_ids=torch.tensor([ids])).logits[0, -1]

    for case in range(36):
        base = new_tokens(rng.randrange(1, 31))
        stem = 2 if case % 2 else 0
        depth = case // 2 % (2 if stem else 3) + 1
        nodes = new_tokens(2 * depth + stem + 1)
        second = stem + depth + 1
        while nodes[stem + 1] == nodes[second]:
            nodes[second] = new_tokens(1)[0]
        _, parents = branch_template(depth, stem)
        cache = DynamicCache(config=config)
        tree._forward(target, base, cache, 1)
        actual = tree.tree_verify(cache, nodes, depth, 7, stem=stem)
        for node in range(len(nodes)):
            ancestors = [node]
            while parents[ancestors[-1]] != -1:
                ancestors.append(parents[ancestors[-1]])
            sequence = [nodes[index] for index in reversed(ancestors)]
            independent = logits(base + sequence)
            torch.testing.assert_close(actual[node], independent, atol=1e-12, rtol=1e-9)
            draws = torch.tensor([sample_rng.random() for _ in range(51)], dtype=torch.float64)
            samples = sample_rows(actual[node].expand(51, -1), draws, 0.7)
            reference = sample_rows(independent.expand(51, -1), draws, 0.7)
            torch.testing.assert_close(samples, reference)
            checked_nodes += 1

        # Force a round that rejects at the root, keeps the top-one branch, or keeps the alternative.
        side = case // 3 % 3
        accepted = list(range(1, stem + 1))
        if side:
            accepted.extend(range(stem + 1 + (side - 1) * depth, stem + 1 + side * depth))
        if accepted and case % 4 >= 2:
            accepted.pop()
        expected = [0, *accepted]
        predictions = [0] * len(nodes)
        for parent, child in zip(expected, expected[1:]):
            predictions[parent] = nodes[child]
        forbidden = {token for token, parent in zip(nodes, parents) if parent == expected[-1]}
        bonus = next(token for token in range(config.vocab_size) if token not in forbidden)
        predictions[expected[-1]] = bonus
        path, confirmed = acceptance_path(nodes, parents, predictions)
        assert path == expected
        assert confirmed == [*(nodes[i] for i in accepted), bonus]

        compact_cache(cache, len(base), path)
        tree._rewind(cache, len(base) + len(path))
        after = tree._forward(target, [bonus], cache, 1)[-1]
        expected_prefix = [*base, *(nodes[i] for i in path), bonus]
        torch.testing.assert_close(after, logits(expected_prefix), atol=1e-12, rtol=1e-9)
        checked_replays += 1

    print(f"{checked_nodes} node logits, {checked_nodes * 51} coupled samples, and "
          f"{checked_replays} KV-repair continuations matched independent replay")


@torch.inference_mode()
def check_drafter(path):
    """Compare real BF16 packed paths with independent one-row CUDA Graph replays."""
    from adaptive_graph_draft import DraftCursor, GraphDraft

    draft = Qwen3ForCausalLM.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True,
                                           attn_implementation="sdpa").cuda().eval()
    graph = GraphDraft(draft, 512)
    pair = PackedDraftPair(graph)
    randomizer = random.Random(319)
    observations = []
    for case in range(24):
        prefix = [randomizer.randrange(draft.config.vocab_size) for _ in range(48 + case * 3)]
        branches = [[randomizer.randrange(draft.config.vocab_size) for _ in range(3)] for _ in range(2)]
        baseline = []
        for branch in branches:
            cursor = DraftCursor()
            graph(prefix, cursor, 1)
            baseline.append([int(graph([text], cursor, 1).argmax().item()) for text in branch])
        for side in range(2):
            cursor = DraftCursor()
            graph(prefix, cursor, 1)
            matches = []
            for offset in range(2):
                two = pair(branches[0][offset], branches[1][offset], len(prefix), offset, 3)
                matches.extend(token == baseline[i][offset] for i, token in enumerate(two))
            cache_start = len(prefix) - 1
            kept = [0, 1 + 3 * side, 2 + 3 * side]
            compact_cache(graph.cache, cache_start, kept)
            cursor.crop(len(prefix) + 2)
            continuation = int(graph([branches[side][-1]], cursor, 1).argmax().item())
            observations.append({"case": case, "branch": side, "prefix_tokens": len(prefix),
                                 "packed_matches": matches, "continuation_match": continuation == baseline[side][-1]})
    print(json.dumps({"packed_positions": sum(len(r["packed_matches"]) for r in observations),
                      "packed_argmax_agreements": sum(sum(r["packed_matches"]) for r in observations),
                      "continuations": len(observations),
                      "cache_repair_argmax_agreements": sum(r["continuation_match"] for r in observations),
                      "rows": observations}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-draft")
    args = parser.parse_args()
    if args.gpu_draft:
        check_drafter(args.gpu_draft)
    else:
        check_target()


if __name__ == "__main__":
    main()
