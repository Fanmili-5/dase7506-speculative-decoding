"""Packed, ancestor-masked verification for a two-branch external drafter."""

from argparse import ArgumentParser
import json
import random
from statistics import median
from time import perf_counter

import torch
from transformers import DynamicCache

from adaptive_decode import Decoder


def branch_template(depth, stem=0):
    """Root and shared stem, then the top-one branch and the alternative."""
    branch_depths = list(range(stem + 1, stem + depth + 1))
    depths = [*range(stem + 1), *branch_depths, *branch_depths]
    parents = [-1, *range(stem), stem, *range(stem + 1, stem + depth),
               stem, *range(stem + depth + 1, stem + 2 * depth)]
    return depths, parents


def acceptance_path(tokens, parents, predictions, allowed=None):
    """Follow the target's predicted child and emit its own token at the frontier."""
    children = {(parent, token): i for i, (parent, token) in enumerate(zip(parents, tokens))
                if i and (allowed is None or i <= allowed)}
    path = [0]
    while (child := children.get((path[-1], predictions[path[-1]]))) is not None:
        path.append(child)
    return path, [*(tokens[i] for i in path[1:]), predictions[path[-1]]]


def logit_gap(logits):
    values = logits.topk(2).values.float()
    return float((values[0] - values[1]).item())


def sample_rows(logits, uniforms, temperature):
    """One inverse-CDF target draw per row, with caller-supplied uniforms."""
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    cdf = (logits.to(dtype) / temperature).softmax(dim=-1).cumsum(dim=-1)
    draws = (uniforms[:, None] * cdf[:, -1:]).contiguous()
    return torch.searchsorted(cdf, draws, right=True).squeeze(-1).clamp_max(logits.size(-1) - 1)


def compact_cache(cache, base, path):
    """Keep only consecutive committed positions, copying a surviving alternative if needed."""
    if path != list(range(len(path))):
        first = next(i for i, slot in enumerate(path) if i != slot)
        for layer in cache.layers:
            for state in (layer.keys, layer.values):
                for dest, source in enumerate(path[first:], start=first):
                    state[..., base + dest, :].copy_(state[..., base + source, :])


class PackedDraftPair:
    """Two independent logical sequences at one depth, sharing their prefix and graph."""

    @torch.inference_mode()
    def __init__(self, draft):
        self.draft = draft
        device = draft.device
        self.tokens = torch.zeros((1, 2), device=device, dtype=torch.long)
        self.positions = torch.zeros(2, device=device, dtype=torch.long)
        self.logical = torch.zeros((1, 2), device=device, dtype=torch.long)
        self.boundaries = torch.zeros((2, 1), device=device, dtype=torch.long)
        self.prefix = torch.zeros((), device=device, dtype=torch.long)
        caller = torch.cuda.current_stream(device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(caller)
        with torch.cuda.stream(stream):
            self.positions.copy_(draft.slots[:2])
            for _ in range(3):
                self._forward()
        caller.wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = self._forward()

    def _forward(self):
        slots = self.draft.slots[None, :]
        keep = (slots < self.prefix) | ((slots >= self.boundaries) & (slots <= self.positions[:, None]))
        logits = self.draft.model(input_ids=self.tokens, cache_position=self.positions,
                                  position_ids=self.logical, use_cache=True,
                                  past_key_values=self.draft.cache, attention_mask=keep[None, None])
        return logits.logits[0].argmax(dim=-1)

    def __call__(self, first, second, prefix, offset, branch_length):
        # prefix includes the already evaluated root; branch_length is the scratch stride.
        if prefix + branch_length + offset >= self.draft.capacity:
            raise ValueError("packed draft pair exceeds cache capacity")
        self.tokens[0, 0].fill_(first)
        self.tokens[0, 1].fill_(second)
        self.positions[0].fill_(prefix + offset)
        self.positions[1].fill_(prefix + branch_length + offset)
        self.logical.fill_(prefix + offset)
        self.boundaries[0].fill_(prefix)
        self.boundaries[1].fill_(prefix + branch_length)
        self.prefix.fill_(prefix)
        self.graph.replay()
        return self.output.tolist()


class TreeDecoder(Decoder):
    """Shared frozen models with greedy chain, tree and no-draft rounds."""

    def __init__(self, decoder):
        self.__dict__.update(decoder.__dict__)
        self.draft_pair = PackedDraftPair(self.graph_draft)
        self.layouts = {}

    def tree_verify(self, cache, tokens, depth, width, *, branched=True, stem=0):
        base = cache.get_seq_length()
        key = branched, depth, width, stem
        if key not in self.layouts:
            if branched:
                depths, parents = branch_template(depth, stem)
            else:
                depths, parents = list(range(depth + 1)), list(range(-1, depth))
            lengths = depths + [0] * (width - len(tokens))
            block = torch.zeros((width, width), dtype=torch.bool)
            for row in range(width):
                ancestor = row
                while ancestor >= 0:
                    block[row, ancestor] = True
                    ancestor = parents[ancestor] if ancestor < len(parents) else -1
            self.layouts[key] = (torch.tensor([lengths], device=self.device), block.to(self.device))
        offsets, block = self.layouts[key]
        mask = torch.nn.functional.pad(block, (base, 0), value=True)[None, None]
        ids = torch.tensor([tokens + [0] * (width - len(tokens))], device=self.device)
        return self.target(input_ids=ids, position_ids=offsets + base, attention_mask=mask,
                           past_key_values=cache, use_cache=True).logits[0, :len(tokens)]

    def branch(self, first_logits, cache, depth):
        prefix = cache.get_seq_length()
        best = first_logits.argmax()
        candidates = first_logits.topk(2).indices
        alternative = torch.where(candidates[0] == best, candidates[1], candidates[0])
        first, second = torch.stack((best, alternative)).tolist()
        left, right = [first], [second]
        for offset in range(depth - 1):
            first, second = self.draft_pair(left[-1], right[-1], prefix, offset, depth)
            left.append(first)
            right.append(second)
        return [*left, *right]

    @torch.inference_mode()
    def run_topology(self, prompt, *, cap, mode, shape=7, cutoffs=None, actions=None, max_rounds=None,
                     seeded_draft_lag=None, observe_target=False, temperature=0.0, seed=0,
                     mix_probability=None):
        """Run one live request, or a controlled one-round intervention from a known prefix."""
        target_cache = DynamicCache(config=self.target.config)
        draft_cache = self._draft_cache()
        committed = list(prompt)
        steps = []
        margin = None
        feedback = "start"
        last_accepted = 0
        zero_run = 0
        policy_cooldown = False
        choose_shape = mode in {"feedback", "feedback_locus", "feedback_shape", "feedback_skip_native"}
        allow_skip = mode in {"feedback", "feedback_locus", "chain6_skip", "feedback_skip_native"}
        mix_rng = random.Random(seed) if mode == "shape_mix" else None
        if mix_rng is not None and (mix_probability is None or not 0 <= mix_probability <= 1):
            raise ValueError("mixed topology needs a chain probability in [0, 1]")
        read_margin = mode == "target" or observe_target
        torch.cuda.synchronize(self.device)
        start = perf_counter()
        tape = None
        if temperature > 0:
            rng = torch.Generator(device=self.device).manual_seed(seed)
            tape = torch.rand(cap, generator=rng, device=self.device)
        if len(prompt) > 1:
            self._forward(self.target, prompt[:-1], target_cache, 1)
        if seeded_draft_lag is not None:
            limit = len(prompt) - 1 - seeded_draft_lag
            if limit > 0:
                self._forward(self.draft, prompt[:limit], draft_cache, 1)
        torch.cuda.synchronize(self.device)
        decode_start = perf_counter()
        while len(committed) - len(prompt) < cap:
            begin = perf_counter()
            base = len(committed) - 1
            remaining = cap - (len(committed) - len(prompt))
            lag = base - draft_cache.get_seq_length()
            lag_bin = 2 if draft_cache.get_seq_length() == 0 else int(lag > 1)
            action = mode
            prepared = None
            if choose_shape or allow_skip:
                if allow_skip and zero_run >= 2 and not policy_cooldown:
                    action = "ar"
                elif not choose_shape or feedback == "full":
                    action = "chain6"
                elif mode == "feedback_locus" and last_accepted >= 2:
                    action = "wide_late"
                else:
                    action = "wide"
            elif mix_rng is not None:
                action = "chain6" if steps and mix_rng.random() < mix_probability else "wide"
            elif mode in {"target", "pooled"}:
                regime = 1 if margin is None else sum(margin >= cutoff for cutoff in cutoffs)
                action = actions[regime][lag_bin]
            elif mode == "cache_lag":
                action = actions[lag_bin]
            elif mode == "drafter" and remaining > 1:
                prepared = self._prepare_draft(committed, draft_cache)
                gap = logit_gap(prepared[0])
                action = actions[sum(gap >= cutoff for cutoff in cutoffs)][lag_bin]
            if remaining == 1:
                action = "ar"
            branched = action in {"wide", "wide_top1", "wide_late"}
            stem = min(2, remaining - 2) if action == "wide_late" else 0
            n = int(action.removeprefix("chain")) if action.startswith("chain") else 0
            if branched:
                n = 2 if action == "wide_late" else 3
            depth = min(n, remaining - 1 - stem)
            tokens = [committed[-1]]
            draft_ms = 0.0
            catchup = 0
            if depth:
                first, _, _, catchup = prepared if prepared is not None else self._prepare_draft(committed, draft_cache)
                if branched:
                    for _ in range(stem):
                        token = int(first.argmax().item())
                        tokens.append(token)
                        first = self._forward(self.draft, [token], draft_cache, 1)[-1]
                    tokens.extend(self.branch(first, draft_cache, depth))
                else:
                    tokens.extend(self._propose(first, draft_cache, depth))
                    depth = len(tokens) - 1
                draft_ms = (perf_counter() - begin) * 1000
            parents = branch_template(depth, stem)[1] if branched else list(range(-1, depth))
            native_skip = mode == "feedback_skip_native" and action == "ar" and remaining > 1
            if shape and not native_skip:
                logits = self.tree_verify(target_cache, tokens, depth, shape, branched=branched, stem=stem)
            elif branched:
                logits = self.tree_verify(target_cache, tokens, depth, len(tokens), stem=stem)
            else:
                logits = self._forward(self.target, tokens, target_cache, len(tokens))
            if read_margin:
                values = logits.topk(2, dim=-1).values.float()
                gaps = values[:, 0] - values[:, 1]
            if tape is not None:
                depths = branch_template(depth, stem)[0] if branched else range(len(tokens))
                indices = torch.tensor(list(depths), device=self.device) + cap - remaining
                predictions = sample_rows(logits, tape[indices], temperature)
            else:
                predictions = logits.argmax(dim=-1)
            if read_margin:
                margins, predictions = torch.stack((gaps, predictions.float())).tolist()
                predictions = [int(token) for token in predictions]
            else:
                predictions = predictions.tolist()
            path, confirmed = acceptance_path(tokens, parents, predictions, depth + stem if action == "wide_top1" else None)
            accepted = len(path) - 1
            for i, token in enumerate(confirmed):
                if token in self.eos:
                    confirmed = confirmed[:i + 1]
                    break
            path = path[:len(confirmed)]
            compact_cache(target_cache, base, path)
            self._rewind(target_cache, base + len(path))
            if branched:
                # The last token drafted on either branch was read as a prediction, not fed through the drafter.
                drafted_path = path[:depth + stem]
                compact_cache(self.graph_draft.cache, base, drafted_path)
                draft_cache.crop(base + len(drafted_path))
            else:
                self._rewind(draft_cache, base + len(path))
            committed.extend(confirmed)
            if read_margin:
                margin = margins[path[-1]]
            if depth:
                zero_run = zero_run + 1 if accepted == 0 else 0
                feedback = "full" if accepted == depth + stem else "partial"
                last_accepted = accepted
                policy_cooldown = False
            else:
                zero_run = 0
                policy_cooldown = True
            now = perf_counter()
            steps.append({"action": action, "drafted": len(tokens) - 1, "accepted": min(accepted, len(confirmed)),
                          "deliberate_skip": action == "ar" and remaining > 1 and (allow_skip or mode == "target"),
                          "native_skip": native_skip,
                          "position": base + 1 - len(prompt), "count": len(confirmed), "lag": lag,
                          "draft_ms": draft_ms, "step_ms": (now - begin) * 1000, "target_margin": margin,
                          "branch_two": branched and len(path) > stem + 1 and path[stem + 1] > stem + depth,
                          "catchup_rows": catchup})
            if committed[-1] in self.eos or (max_rounds is not None and len(steps) >= max_rounds):
                break
        torch.cuda.synchronize(self.device)
        end = perf_counter()
        return {"tokens": committed[len(prompt):], "steps": steps, "wall_s": end - start,
                "decode_s": end - decode_start, "ttft_s": decode_start - start + steps[0]["step_ms"] / 1000}

    @torch.inference_mode()
    def costs(self, prompt, reps):
        """Measure warm forward latency on the same real prefix before a full experiment."""
        target_cache = DynamicCache(config=self.target.config)
        self._forward(self.target, prompt[:-1], target_cache, 1)
        self._forward(self.draft, prompt, self._draft_cache(), 1)
        prefix = len(prompt) - 1
        token = prompt[-1]

        def target_chain(width):
            self._forward(self.target, [token] * width, target_cache, width).argmax(dim=-1).tolist()
            self._rewind(target_cache, prefix)

        def target_tree():
            self.tree_verify(target_cache, [token] * 7, 3, 7).argmax(dim=-1).tolist()
            self._rewind(target_cache, prefix)

        def draft_one():
            cache = self._draft_cache()
            cache.crop(prefix)
            self._forward(self.draft, [token], cache, 1).argmax(dim=-1).tolist()

        def draft_two():
            self.draft_pair(token, token, prefix, 0, 3)

        calls = {"target_5": lambda: target_chain(5), "target_7": lambda: target_chain(7),
                 "target_tree_7": target_tree, "draft_1": draft_one, "draft_2": draft_two}
        rows = {key: [] for key in calls}
        for rep in range(reps + 3):
            order = list(calls) if rep % 2 == 0 else list(reversed(calls))
            for key in order:
                torch.cuda.synchronize(self.device)
                start = perf_counter()
                calls[key]()
                torch.cuda.synchronize(self.device)
                if rep >= 3:
                    rows[key].append((perf_counter() - start) * 1000)
        return rows


def main():
    from adaptive_study import SMOKE, load_decoder, tokenized

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="models/target")
    parser.add_argument("--draft", default="models/draft")
    parser.add_argument("--draft-graph", type=int, default=4096)
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--reps", type=int, default=12)
    args = parser.parse_args()
    decoder, tokenizer = load_decoder(args)
    tree = TreeDecoder(decoder)
    for key, text in SMOKE:
        prompt = tokenized(tokenizer, text)
        for prefix_len in (128, 512, 1024):
            prefix = ([*prompt] * (prefix_len // len(prompt) + 1))[:prefix_len]
            rows = tree.costs(prefix, args.reps)
            print(json.dumps({"prompt": key, "prefix_len": prefix_len, "samples_ms": rows,
                              "medians_ms": {name: median(values) for name, values in rows.items()}}), flush=True)


if __name__ == "__main__":
    main()
