"""Optional CUDA graph for the external draft's one-token forward pass."""

import torch
from transformers import StaticCache


class DraftCursor:
    def __init__(self):
        self.position = 0

    def get_seq_length(self):
        return self.position

    def crop(self, length):
        self.position = length


class GraphDraft:
    """Reuse one static cache and graph for serial requests on one device."""

    @torch.inference_mode()
    def __init__(self, model, capacity):
        self.model = model
        self.device = next(model.parameters()).device
        self.capacity = capacity
        if self.device.type != "cuda" or capacity < 1:
            raise ValueError("draft CUDA graphs need a CUDA device and a positive cache capacity")
        if set(model.config.layer_types) != {"full_attention"}:
            raise ValueError("graph mode expects a draft with full attention at every layer")
        self.cache = StaticCache(config=model.config, max_cache_len=capacity)
        self.slots = torch.arange(capacity, device=self.device)
        self.token = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self.position = torch.zeros((1,), dtype=torch.long, device=self.device)
        with torch.cuda.device(self.device):
            caller = torch.cuda.current_stream()
            stream = torch.cuda.Stream()
            stream.wait_stream(caller)
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._forward(self.token, self.position, 1)
            caller.wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.output = self._forward(self.token, self.position, 1)

    def _forward(self, tokens, positions, keep):
        # Uncommitted slots can remain allocated because the causal mask hides them.
        mask = self.slots[None, :] <= positions[:, None]
        return self.model(input_ids=tokens, cache_position=positions, use_cache=True,
                          past_key_values=self.cache, attention_mask=mask[None, None, :, :],
                          logits_to_keep=keep).logits[0]

    def __call__(self, ids, cursor, keep):
        start = cursor.position
        end = start + len(ids)
        if end > self.capacity:
            raise ValueError(f"draft cache needs {end} positions, capacity is {self.capacity}")
        if len(ids) == keep == 1:
            self.token.fill_(ids[0])
            self.position.fill_(start)
            self.graph.replay()
            logits = self.output
        else:
            tokens = torch.tensor([ids], device=self.device)
            positions = self.slots[start:end]
            logits = self._forward(tokens, positions, keep)
        cursor.position = end
        return logits
