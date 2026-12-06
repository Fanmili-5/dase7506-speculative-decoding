"""Exercise the adaptive cache paths with tiny, deterministically seeded Qwen3 models."""

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from adaptive_decode import Decoder, Policy


def main():
    torch.set_num_threads(2)
    config = Qwen3Config(vocab_size=64, hidden_size=48, intermediate_size=96,
                         num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2,
                         head_dim=12, eos_token_id=None, bos_token_id=1)
    torch.manual_seed(17)
    target = Qwen3ForCausalLM(config).eval()
    torch.manual_seed(31)
    mismatched_draft = Qwen3ForCausalLM(config).eval()
    prompt = [1, 6, 19, 2, 3, 7]
    approaches = ("sd", "layer", "margin", "drift", "history", "audit", "ucb", "ucb_profiled", "random")
    for draft in (target, mismatched_draft):
        decoder = Decoder(target, draft, [])
        reference = decoder.run(prompt, cap=30, k=4, policy=Policy("ar"))
        for name in approaches:
            policy = Policy(name, threshold=0.5 if name == "random" else -0.25, draft_cost_ratio=0.2)
            result = decoder.run(prompt, cap=30, k=4, policy=policy)
            assert result["tokens"] == reference["tokens"], name
            if name == "sd" and draft is target:
                assert result["accepted"] == result["drafted"] > 0
            if name == "sd" and draft is mismatched_draft:
                assert result["accepted"] < result["drafted"]
        lagged = decoder.run(prompt, cap=16, k=4, policy=Policy("sd"), seeded_draft_lag=2)
        assert lagged["tokens"] == reference["tokens"][:16]
        assert lagged["steps"][0]["catchup_rows"] == 3
        single = decoder.run(prompt, cap=16, k=4, policy=Policy("sd_once"), seeded_draft_lag=2)
        assert single["tokens"] == reference["tokens"][:16]
        assert [step["position"] for step in single["steps"] if step["asked"]] == [0]
        delayed = decoder.run(prompt, cap=16, k=4, policy=Policy("sd_after_first"))
        assert delayed["tokens"] == reference["tokens"][:16]
        assert not delayed["steps"][0]["asked"] and delayed["steps"][1]["asked"]
        cold = decoder.run(prompt, cap=8, k=4, policy=Policy("layer", threshold=1e5))
        assert all(not step["asked"] for step in cold["steps"])
    aligned = Decoder(target, mismatched_draft, [], alignment=torch.eye(config.hidden_size))
    routed = aligned.run(prompt, cap=8, k=4, policy=Policy("alignment", threshold=-1e5))
    assert routed["tokens"] == reference["tokens"][:8]
    assert not routed["steps"][0]["asked"] and routed["steps"][1]["asked"]
    assert "alignment_score" in routed["steps"][1]["signals"]
    for name in ("margin_once", "alignment_once", "margin_once_tuned"):
        latched = aligned.run(prompt, cap=8, k=4, policy=Policy(name, threshold=1e5))
        assert latched["tokens"] == reference["tokens"][:8]
        assert not any(step["asked"] for step in latched["steps"])
    width = {"feature": "alignment", "choices": [0, 2, 4], "max_lag": 1, "cutoffs": [0],
             "actions": [[2, 2, 2], [4, 4, 4]], "pooled": [0, 0, 0]}
    variable = aligned.run(prompt, cap=12, k=4, policy=Policy("width_alignment", width_schedule=width))
    assert variable["tokens"] == reference["tokens"][:12]
    assert all(step["limit"] in {0, 2, 4} for step in variable["steps"])
    early = {**width, "pooled": [2, 2, 2]}
    deferred = aligned.run(prompt, cap=12, k=4, policy=Policy("width_alignment", width_schedule=early,
                                                             defer_width_first=True))
    assert deferred["tokens"] == reference["tokens"][:12]
    assert not deferred["steps"][0]["asked"] and deferred["steps"][1]["asked"]
    phase = {"target_ms": 1.0, "draft_ms": [3.0, 3.0], "max_lag": 0, "cutoffs": [-10.0],
             "prior": 0.1, "emission": [[0.99, 0.01], [0.01, 0.99]], "mean_committed": [1.0, 5.0],
             "break_even_accepted": 3, "transition": [[0.1, 0.9]] * 6}
    for name in ("phase_state", "phase_target", "phase_history"):
        result = aligned.run(prompt, cap=12, k=4, policy=Policy(name, phase_profile=phase))
        assert result["tokens"] == reference["tokens"][:12]
        assert not result["steps"][0]["asked"] and result["steps"][1]["asked"]
    print("Matched and mismatched drafters passed the policy, re-entry, single-round and alignment controls.")


if __name__ == "__main__":
    main()
