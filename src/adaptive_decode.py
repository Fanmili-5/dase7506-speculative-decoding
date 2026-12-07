"""Single-stream greedy decoding with interchangeable pre-draft decisions."""

from bisect import bisect_right
from dataclasses import dataclass
import math
import random
from time import perf_counter

import torch
from torch.nn import functional as F
from transformers import DynamicCache

from adaptive_phase import PHASE_POLICIES, PhaseTracker


@dataclass(frozen=True)
class Policy:
    name: str
    threshold: float = 0.0
    cooldown: int = 4
    audit_width: int = 4
    audit_agree: int = 3
    schedule: object = None
    draft_cost_ratio: float = 0.0
    width_schedule: object = None
    phase_profile: object = None
    defer_width_first: bool = False


def decision_score(policy, signals, previous):
    """Compute a score before touching the drafter. Larger favors drafting."""
    if policy == "history":
        return previous
    if signals is None:
        return None
    if policy == "margin":
        return signals["margin"]
    if policy == "layer":
        return signals["margin"] + signals["layer_score"]
    if policy == "drift":
        return signals["margin"] + signals["drift_score"]
    if policy == "alignment":
        return signals["margin"] + signals["alignment_score"]
    raise ValueError(f"unknown adaptive policy: {policy}")


def planning_regime(schedule, signals):
    if not signals:
        return 0
    score = decision_score(schedule["feature"], signals, None)
    return int(score >= schedule["cutoff"])


class Decoder:
    def __init__(self, target, draft, eos, *, verify_width=0, draft_graph=0, alignment=None):
        self.target = target.eval()
        self.draft = draft.eval()
        self.eos = frozenset(eos)
        self.verify_width = verify_width
        self.alignment = alignment
        self.device = next(target.parameters()).device
        if next(draft.parameters()).device != self.device:
            raise ValueError("both models must use the same device")
        self.graph_draft = None
        if draft_graph:
            from adaptive_graph_draft import GraphDraft

            self.graph_draft = GraphDraft(self.draft, draft_graph)
        count = len(target.model.layers)
        self.tap_indices = sorted({count // 2 - 1, 3 * count // 4 - 1, count - 3, count - 1})

    def _forward(self, model, ids, cache, logits):
        if self.graph_draft is not None and model is self.draft and not isinstance(cache, DynamicCache):
            return self.graph_draft(ids, cache, logits)
        return model(
            input_ids=torch.tensor([ids], device=self.device),
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=logits,
        ).logits[0]

    def _draft_cache(self):
        if self.graph_draft is not None:
            from adaptive_graph_draft import DraftCursor

            return DraftCursor()
        return DynamicCache(config=self.draft.config)

    @staticmethod
    def _rewind(cache, length):
        if cache.get_seq_length() > length:
            cache.crop(length)

    def _features(self, logits, taps, row, token, prev_hidden, use_layers, use_alignment):
        values, leaders = torch.topk(logits[row].float(), 4)
        margin = (values[0] - values[1]).clamp(min=0)
        if not use_layers and not use_alignment:
            return {"margin": float(margin.item())}, None
        competitors = leaders[(leaders == token).to(torch.int32).argsort(stable=True)[:3]]
        leaders = torch.cat((leaders.new_tensor([token]), competitors))
        features = {"margin": margin}
        final_hidden = None
        if use_layers:
            head = self.target.get_output_embeddings().weight.index_select(0, leaders)
            hidden = torch.stack([taps[i][0, row] for i in self.tap_indices])
            normalized = self.target.model.norm(hidden)
            intermediate = F.linear(normalized[:-1], head).float()
            differences = intermediate[:, 0] - intermediate[:, 1:].amax(dim=-1)
            # Check agreement among the final candidates at each selected layer.
            features["layer_score"] = ((differences > 0).float().mean() - 0.5) * 4
            final_state = normalized[-1]
            final_hidden = final_state.float()
            if row:
                prev_hidden = self.target.model.norm(taps[self.tap_indices[-1]][0, row - 1]).float()
            if prev_hidden is not None:
                change = (1 - F.cosine_similarity(final_hidden, prev_hidden, dim=-1)).clamp(0, 2)
            else:
                change = final_hidden.new_tensor(0.5)
            features["drift_score"] = (0.5 - change) * 4
        else:
            final_state = self.target.model.norm(taps[self.tap_indices[-1]][0, row])
        if use_alignment:
            small_head = self.draft.get_output_embeddings().weight.index_select(0, leaders)
            projected = F.linear(F.linear(final_state, self.alignment), small_head).float()
            gap = projected[0] - projected[1:].max()
            features["alignment_score"] = 2 * torch.tanh(gap / 4)
        return dict(zip(features, torch.stack(list(features.values())).tolist())), final_hidden

    def _prepare_draft(self, committed, cache, audit_width=0):
        """Catch up only when asked, optionally reading predictions on known tokens."""
        start = cache.get_seq_length()
        if start >= len(committed):
            raise ValueError("drafter must have an unprocessed frontier token")
        suffix = committed[start:]
        checked = min(audit_width, len(suffix) - 1)
        logits = self._forward(self.draft, suffix, cache, checked + 1)
        agreements = None
        if checked:
            guesses = logits[:-1].argmax(dim=-1).tolist()
            agreements = sum(a == b for a, b in zip(guesses, suffix[-checked:]))
        return logits[-1], checked, agreements, len(suffix)

    def _propose(self, logits, cache, limit, confidence=0.0):
        result = []
        for j in range(limit):
            stop = False
            if confidence:
                probability, selected = logits.float().softmax(dim=-1).max(dim=-1)
                selected, probability = torch.stack((selected, probability)).tolist()
                token = int(selected)
                stop = probability < confidence
            else:
                token = int(logits.argmax().item())
            result.append(token)
            if stop or token in self.eos or j + 1 == limit:
                break
            logits = self._forward(self.draft, [token], cache, 1)[-1]
        return result

    @torch.inference_mode()
    def run(self, prompt, *, cap, k, policy, trace=False, stop_eos=True, seeded_draft_lag=None,
            max_rounds=None):
        if not prompt or cap < 1 or k < 1:
            raise ValueError("empty prompt or invalid generation limit")
        if policy.name not in {"ar", "sd", "sd_once", "sd_after_first", "confidence_chain", "margin", "layer", "drift", "history", "audit", "ucb", "random",
                               "width_pooled", "width_margin", "width_alignment",
                               "ucb_profiled", "state_greedy", "state_plan", "alignment", "margin_once", "alignment_once",
                               "margin_once_tuned", *PHASE_POLICIES}:
            raise ValueError(f"unknown policy: {policy.name}")
        choose_once = policy.name in {"margin_once", "alignment_once", "margin_once_tuned"}
        signal_name = "margin" if policy.name == "margin_once_tuned" else policy.name.removesuffix("_once")
        width_feature = policy.width_schedule["feature"] if policy.width_schedule is not None else None
        uses_alignment = signal_name == "alignment" or width_feature == "alignment"
        want_alignment = self.alignment is not None and (trace or uses_alignment)
        if uses_alignment and not want_alignment:
            raise ValueError("the alignment gate needs a target-to-draft projection")
        phase = PhaseTracker(policy.phase_profile, policy.name) if policy.name in PHASE_POLICIES else None
        phase_reads_target = phase is not None and phase.use_target
        want_features = (trace or phase_reads_target or signal_name in {"margin", "layer", "drift", "alignment"}
                         or width_feature is not None or policy.schedule is not None)
        want_layers = trace or phase_reads_target or policy.name in {"layer", "drift"} or (
            policy.schedule is not None and policy.schedule["feature"] != "margin"
        )
        target_cache = DynamicCache(config=self.target.config)
        draft_cache = self._draft_cache()
        committed = list(prompt)
        steps = []
        arms = {length: [] for length in sorted({0, max(1, k // 2), k, k + 2})}
        generator = random.Random(sum(prompt) + 997 * len(prompt))
        signals = prev_hidden = None
        fixed_decision = None
        acceptance = 0.6
        since_decline = policy.cooldown
        tap_data = {}
        hooks = []

        def capture(index):
            def save(_module, _inputs, output):
                tap_data[index] = (output[0] if isinstance(output, tuple) else output).detach()
            return save

        if want_layers or want_alignment:
            indices = self.tap_indices if want_layers else self.tap_indices[-1:]
            hooks = [self.target.model.layers[i].register_forward_hook(capture(i)) for i in indices]
        target_device = self.device.type == "cuda"
        if target_device:
            torch.cuda.synchronize(self.device)
        wall_start = perf_counter()
        first_token_s = None
        decode_start = wall_start
        try:
            if len(prompt) > 1:
                self._forward(self.target, prompt[:-1], target_cache, 1)
            if seeded_draft_lag is not None:
                prefix_end = max(0, len(prompt) - 1 - seeded_draft_lag)
                if prefix_end:
                    self._forward(self.draft, prompt[:prefix_end], draft_cache, 1)
            if target_device:
                torch.cuda.synchronize(self.device)
            decode_start = perf_counter()
            while len(committed) - len(prompt) < cap:
                round_start = perf_counter()
                position = len(committed) - len(prompt)
                remaining = cap - position
                limit = min(k, remaining - 1)
                prev_signals = signals
                prev_acceptance = acceptance
                lag = len(committed) - draft_cache.get_seq_length() - 1
                asked = (policy.name in {"sd", "confidence_chain"} or (policy.name == "sd_once" and position == 0)
                         or (policy.name == "sd_after_first" and position > 0))
                arm = None
                if policy.schedule is not None:
                    schedule = policy.schedule
                    regime = planning_regime(schedule, signals)
                    cold = draft_cache.get_seq_length() == 0
                    lag_bin = schedule["max_lag"] + 1 if cold else min(lag, schedule["max_lag"])
                    horizon = min(schedule["horizon"], remaining)
                    table = schedule["greedy"] if policy.name == "state_greedy" else schedule["planned"][horizon]
                    asked = remaining >= k + 1 and bool(table[regime][lag_bin])
                elif policy.width_schedule is not None:
                    schedule = policy.width_schedule
                    max_lag = schedule["max_lag"]
                    lag_bin = max_lag + 1 if draft_cache.get_seq_length() == 0 else min(lag, max_lag)
                    if width_feature is not None and signals is not None:
                        regime = bisect_right(schedule["cutoffs"], decision_score(width_feature, signals, None))
                        proposed = schedule["actions"][regime][lag_bin]
                    else:
                        proposed = schedule["pooled"][lag_bin]
                    limit = max(width for width in schedule["choices"] if width <= proposed and width < remaining)
                    if position == 0 and policy.defer_width_first:
                        limit = 0
                    asked = bool(limit)
                elif phase is not None:
                    if position and remaining >= k + 1:
                        profitable = phase.should_draft(signals, lag, draft_cache.get_seq_length() == 0)
                        asked = position == 1 or profitable
                elif policy.name in {"ucb", "ucb_profiled"}:
                    active = [length for length in arms if length < remaining]
                    untried = [length for length in active if not arms[length]]
                    if untried:
                        arm = untried[0]
                    else:
                        total = sum(len(arms[length]) for length in active)
                        exploration = 1.0 if policy.name == "ucb_profiled" else 0.08
                        arm = max(active, key=lambda length: sum(arms[length]) / len(arms[length])
                                  + exploration * math.sqrt(math.log(total + 1) / len(arms[length])))
                    limit = arm
                    asked = bool(arm)
                elif policy.name == "audit":
                    asked = since_decline >= policy.cooldown
                elif policy.name == "random":
                    asked = generator.random() < policy.threshold
                elif choose_once:
                    if fixed_decision is None and signals is not None:
                        fixed_decision = decision_score(signal_name, signals, None) >= policy.threshold
                        if not trace:
                            for handle in hooks:
                                handle.remove()
                            hooks.clear()
                    asked = bool(fixed_decision)
                elif policy.name not in {"ar", "sd", "sd_once", "sd_after_first", "confidence_chain"}:
                    score = decision_score(policy.name, signals, prev_acceptance)
                    asked = score is not None and score >= policy.threshold
                    if policy.name == "history" and since_decline >= policy.cooldown:
                        asked = True
                candidate = []
                checked = forwarded = 0
                agreements = None
                used_draft = bool(limit and asked)
                draft_ms = 0.0
                if used_draft:
                    # On re-entry, the audit reuses strictly causal rows of one catch-up pass.
                    width = policy.audit_width if policy.name == "audit" and lag > 0 else 0
                    logits, checked, agreements, forwarded = self._prepare_draft(committed, draft_cache, width)
                    required = min(checked, policy.audit_agree)
                    if checked and agreements < required:
                        since_decline = 0
                        self._rewind(draft_cache, len(committed) - 1)
                    else:
                        confidence = policy.threshold if policy.name == "confidence_chain" else 0.0
                        candidate = self._propose(logits, draft_cache, limit, confidence)
                    draft_ms = (perf_counter() - round_start) * 1000
                tap_data.clear()
                verify = [committed[-1], *candidate]
                valid_width = len(verify)
                if self.verify_width:
                    if valid_width > self.verify_width:
                        raise ValueError("fixed verification width is shorter than the draft")
                    # Causal positions cannot attend to these discarded dummy rows.
                    verify.extend([0] * (self.verify_width - valid_width))
                logits = self._forward(self.target, verify, target_cache, len(verify))
                if self.verify_width:
                    logits = logits[:valid_width]
                greedy = logits.argmax(dim=-1).tolist()
                accepted = 0
                for guess, answer in zip(candidate, greedy):
                    if guess != answer:
                        break
                    accepted += 1
                confirmed = [*candidate[:accepted], greedy[accepted]]
                if stop_eos:
                    for index, token in enumerate(confirmed):
                        if token in self.eos:
                            confirmed = confirmed[: index + 1]
                            break
                committed.extend(confirmed)
                final_valid_row = min(len(confirmed) - 1, accepted)
                keep = len(committed) - 1
                self._rewind(target_cache, keep)
                self._rewind(draft_cache, keep)
                if candidate:
                    acceptance = 0.65 * acceptance + 0.35 * (accepted / len(candidate))
                    since_decline = 0
                else:
                    since_decline += 1
                if phase is not None:
                    observed = accepted if candidate and (len(candidate) == k or accepted < len(candidate)) else None
                    phase.advance(len(confirmed), observed)
                if want_features and (trace or fixed_decision is None):
                    signals, prev_hidden = self._features(logits, tap_data, final_valid_row,
                                                          greedy[final_valid_row], prev_hidden, want_layers, want_alignment)
                now = perf_counter()
                if arm is not None:
                    cost = (1 + arm * policy.draft_cost_ratio if policy.name == "ucb_profiled"
                            else max((now - round_start) * 1000, 0.001))
                    arms[arm].append(len(confirmed) / cost)
                    arms[arm] = arms[arm][-8:]
                if first_token_s is None:
                    first_token_s = now - wall_start
                steps.append({
                    "position": position, "count": len(confirmed), "lag": lag,
                    "asked": used_draft, "drafted": len(candidate), "accepted": min(accepted, len(confirmed)),
                    "limit": limit,
                    "checked": checked, "agreements": agreements, "catchup_rows": forwarded,
                    "recent_acceptance": prev_acceptance, "signals": prev_signals,
                    "draft_ms": draft_ms, "step_ms": (now - round_start) * 1000,
                })
                if stop_eos and committed[-1] in self.eos:
                    break
                if max_rounds is not None and len(steps) >= max_rounds:
                    break
            if target_device:
                torch.cuda.synchronize(self.device)
            now = perf_counter()
        finally:
            for handle in hooks:
                handle.remove()
        tokens = committed[len(prompt):]
        return {"tokens": tokens, "steps": steps, "wall_s": now - wall_start,
                "decode_s": now - decode_start, "ttft_s": first_token_s,
                "drafted": sum(step["drafted"] for step in steps),
                "accepted": sum(step["accepted"] for step in steps)}

    @torch.inference_mode()
    def draft_matches_on_path(self, prompt, reference):
        """Compute candidate matches along one fixed target trajectory in teacher-forced mode."""
        if not reference:
            return []
        cache = self._draft_cache()
        logits = self._forward(self.draft, [*prompt, *reference[:-1]], cache, len(reference))
        return [proposal == answer for proposal, answer in zip(logits.argmax(dim=-1).tolist(), reference)]
