"""Connect the pinned upstream OPT-Tree search to the Qwen3 timing backend."""

import hashlib
import importlib.util
from time import perf_counter

import torch
from torch.nn import functional as F
from transformers import DynamicCache

from adaptive_tree import acceptance_path, compact_cache


UPSTREAM_REVISION = "8102cb247990811298e3fe40b8dc21509b811fe6"
UPSTREAM_TREE_SHA256 = "886129f536ef6f407d360070004bfcbfbd60191202422aec1197fe52a534251e"


def load_upstream_tree(root):
    source = root / "opt_classic/tree.py"
    if hashlib.sha256(source.read_bytes()).hexdigest() != UPSTREAM_TREE_SHA256:
        raise ValueError("OPT-Tree source differs from the pinned upstream implementation")
    spec = importlib.util.spec_from_file_location("upstream_opttree", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Tree


class PackedOptFrontier:
    """Evaluate one fixed-width upstream frontier in the same static draft cache."""

    @torch.inference_mode()
    def __init__(self, draft, width):
        self.draft = draft
        self.width = width
        self.tokens = torch.zeros((1, width), device=draft.device, dtype=torch.long)
        self.physical = draft.slots[:width].clone()
        self.logical = self.physical[None, :].clone()
        self.mask = torch.zeros((width, draft.capacity), device=draft.device, dtype=torch.bool)
        self.mask[:, :width].copy_(torch.eye(width, device=draft.device, dtype=torch.bool))
        caller = torch.cuda.current_stream(draft.device)
        stream = torch.cuda.Stream(device=draft.device)
        stream.wait_stream(caller)
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._forward()
        caller.wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = self._forward()

    def _forward(self):
        result = self.draft.model(input_ids=self.tokens, cache_position=self.physical,
                                  position_ids=self.logical, use_cache=True,
                                  past_key_values=self.draft.cache, attention_mask=self.mask[None, None])
        return result.logits

    def __call__(self, layout, stable_length):
        tree_mask = layout["attention_mask"]
        end = stable_length + tree_mask.shape[-1]
        if end > self.draft.capacity:
            raise ValueError("OPT-Tree frontier exceeds static draft cache capacity")
        self.tokens[0].copy_(layout["input_ids"])
        torch.add(layout["position_ids"], stable_length - 1, out=self.logical[0])
        self.physical.copy_(self.draft.slots[end - self.width:end])
        self.mask.zero_()
        self.mask[:, :stable_length].fill_(True)
        self.mask[:, stable_length:end].copy_(tree_mask)
        self.graph.replay()
        return self.output


def check_layout(layout):
    """Check upstream final child order, rotary depths and ancestry on smoke runs."""
    positions = layout["position_ids"].tolist()
    parents = layout["parent_last"].tolist()
    mask = layout["attention_mask"].tolist()
    if not (len(positions) == len(parents) == len(mask)):
        raise ValueError("OPT-Tree returned inconsistent node counts")
    for node, depth in enumerate(positions):
        path = {node}
        cursor = node
        for level in range(depth, 1, -1):
            parent = parents[cursor]
            if parent >= cursor or positions[parent] != level - 1:
                raise ValueError("OPT-Tree returned an invalid parent or depth")
            path.add(parent)
            cursor = parent
        if path != {i for i, visible in enumerate(mask[node]) if visible}:
            raise ValueError("OPT-Tree verifier mask disagrees with its parent indices")


class OptTreeQwen:
    def __init__(self, decoder, upstream_tree, nodes, threshold=0.5, max_depth=10):
        self.decoder = decoder
        self.upstream_tree = upstream_tree
        self.nodes = nodes
        self.threshold = threshold
        self.max_depth = max_depth
        self.frontier = PackedOptFrontier(decoder.graph_draft, nodes)

    def propose(self, committed, cache, max_depth):
        decoder = self.decoder
        first, _, _, _ = decoder._prepare_draft(committed, cache)
        tree = self.upstream_tree(self.nodes, decoder.device, self.threshold, max_depth)
        logits = first[None, None, :]
        for forward_count in range(1, max_depth + 1):
            layout = tree.update(torch.softmax(logits, dim=-1, dtype=torch.float32))
            if layout["is_final"]:
                return layout, forward_count
            logits = self.frontier(layout, cache.get_seq_length())
        raise RuntimeError("upstream OPT-Tree did not stop at the configured depth")

    def verify(self, committed, cache, layout):
        decoder = self.decoder
        base = cache.get_seq_length()
        root = torch.tensor([committed[-1]], device=decoder.device)
        ids = torch.cat((root, layout["input_ids"]))
        depths = F.pad(layout["position_ids"], (1, 0))
        block = F.pad(layout["attention_mask"].bool(), (1, 0, 1, 0), value=True)
        block[0, 1:] = False
        mask = F.pad(block, (base, 0), value=True)[None, None]
        result = decoder.target(input_ids=ids[None, :], position_ids=(depths + base)[None, :],
                                attention_mask=mask, past_key_values=cache, use_cache=True)
        parent = torch.where(depths[1:] == 1, 0, layout["parent_last"] + 1)
        parent = F.pad(parent, (1, 0), value=-1)
        tokens, parents, predictions = torch.stack((ids, parent, result.logits[0].argmax(dim=-1))).tolist()
        return acceptance_path(tokens, parents, predictions)

    @torch.inference_mode()
    def run(self, prompt, cap, validate=False):
        decoder = self.decoder
        target_cache = DynamicCache(config=decoder.target.config)
        draft_cache = decoder._draft_cache()
        committed = list(prompt)
        steps = []
        torch.cuda.synchronize(decoder.device)
        start = perf_counter()
        if len(prompt) > 1:
            decoder._forward(decoder.target, prompt[:-1], target_cache, 1)
        torch.cuda.synchronize(decoder.device)
        decode_start = perf_counter()
        while len(committed) - len(prompt) < cap:
            begin = perf_counter()
            remaining = cap - (len(committed) - len(prompt))
            base = len(committed) - 1
            draft_ms = 0.0
            forwards = 0
            if remaining == 1:
                logits = decoder.tree_verify(target_cache, [committed[-1]], 0, 7, branched=False)
                path, confirmed = [0], logits.argmax(dim=-1).tolist()
            else:
                layout, forwards = self.propose(committed, draft_cache, min(self.max_depth, remaining))
                if validate:
                    check_layout(layout)
                draft_ms = (perf_counter() - begin) * 1000
                path, confirmed = self.verify(committed, target_cache, layout)
            for i, token in enumerate(confirmed):
                if token in decoder.eos:
                    confirmed = confirmed[:i + 1]
                    break
            path = path[:len(confirmed)]
            compact_cache(target_cache, base, path)
            decoder._rewind(target_cache, base + len(path))
            # Upstream retains only the stable draft prefix and replays new committed tokens next round.
            committed.extend(confirmed)
            now = perf_counter()
            steps.append({"action": "opttree" if forwards else "ar", "accepted": len(path) - 1,
                          "drafted": self.nodes if forwards else 0, "draft_forwards": forwards,
                          "draft_ms": draft_ms, "step_ms": (now - begin) * 1000})
            if committed[-1] in decoder.eos:
                break
        torch.cuda.synchronize(decoder.device)
        end = perf_counter()
        return {"tokens": committed[len(prompt):], "steps": steps, "wall_s": end - start,
                "decode_s": end - decode_start, "ttft_s": decode_start - start + steps[0]["step_ms"] / 1000}
