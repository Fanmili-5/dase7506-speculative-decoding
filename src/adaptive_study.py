"""Run resumable, paired single-GPU experiments for adaptive decoding."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import statistics
from time import time_ns

from adaptive_phase import PHASE_POLICIES
from benchmark import DATA_SHA, append, digest, workloads
from extension import load as load_extension


POLICIES = ("ar", "sd", "history", "margin", "layer", "drift", "audit", "ucb", "random")
PLANNED = ("state_greedy", "state_plan")
ALIGNMENT = "alignment"
FIXED_DECISION = ("margin_once", "alignment_once", "margin_once_tuned")
PROFILED_BANDIT = "ucb_profiled"
EAGER_CONTROL = "sd_eager"
TUNED_CONTROL = "sd_selected"
DELAYED_CONTROL = "sd_delayed"
AR_UNPADDED_CONTROL = "ar_unpadded"
WIDTH_POLICIES = ("width_pooled", "width_margin", "width_alignment")
FEATURE_CONTROLS = ("ar_features", "sd_features")
SMOKE = [
    ("smoke-code", "Write a Python function that counts distinct integers in a list. Include only the function."),
    ("smoke-math", "There are 23 boxes. Each has 17 pencils. Five boxes are given away. How many pencils remain?"),
    ("smoke-text", "Explain in three concise sentences how rainbows form."),
]


def prompts(args):
    if args.stage == "smoke":
        return [{"qid": key, "task": key, "text": text} for key, text in SMOKE]
    source = args.data / "questions.jsonl"
    all_rows = load_extension(args.data)
    all_rows.extend(row for row in workloads(source) if row["task"] == "summarization")
    if args.split == "confirmation":
        all_rows.extend(load_extension(args.data, code_holdout=True))
        all_rows.extend(load_extension(args.data, code_confirmation=True))
        excluded = {(row["task"], str(row["qid"])) for row in all_rows}
        raw = source.read_bytes()
        if hashlib.sha256(raw).hexdigest() != DATA_SHA:
            raise ValueError("unexpected Spec-Bench revision")
        all_rows = load_extension(args.data, all_examples=True)
        all_rows.extend({"qid": row["question_id"], "task": row["category"], "text": row["turns"][0]}
                        for row in map(json.loads, raw.splitlines()) if row["category"] == "summarization")
        all_rows = [row for row in all_rows if (row["task"], str(row["qid"])) not in excluded]
    groups = defaultdict(list)
    for row in all_rows:
        groups[row["task"]].append(row)
    chosen = []
    for task, rows in sorted(groups.items()):
        rows.sort(key=lambda row: digest(["adaptive20261206v1", row["qid"]]))
        lo = args.calibration_per_task + getattr(args, "test_offset", 0) if args.split == "test" else 0
        hi = min(lo + args.per_task, len(rows))
        if hi <= lo or (args.split == "calibration" and hi > args.calibration_per_task):
            raise ValueError(f"invalid or overlapping {args.split} slice for {task}")
        chosen.extend(rows[lo:hi])
    return chosen


def prepare(out, args, examples, torch, transformers):
    out.mkdir(parents=True, exist_ok=True)
    keys = [f"{row['task']}::{row['qid']}" for row in examples]
    options = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    for optional in ("verify_width", "test_offset", "draft_graph", "alignment", "draft_cost_ratio", "control_k",
                     "width_schedule", "phase_profile", "counterbalanced", "delayed_k", "defer_width_first"):
        if not options[optional]:
            del options[optional]
    if options["probe_action"] == "sustained":
        del options["probe_action"]
    config = {"arguments": options, "ordered_prompt_keys": keys, "torch": torch.__version__,
              "transformers": transformers.__version__, "cuda": torch.version.cuda,
              "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    target = out / "manifest.json"
    if target.exists() and json.loads(target.read_text()) != config:
        raise ValueError("output directory belongs to a different run")
    target.write_text(json.dumps(config, indent=2) + "\n")
    directory = Path(__file__).parent
    names = ("adaptive_study.py", "adaptive_decode.py", "adaptive_graph_draft.py", "benchmark.py", "extension.py")
    if args.phase_profile:
        names += ("adaptive_phase.py",)
    source_hashes = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                     for name in names if (directory / name).is_file()}
    append(out / "executions.jsonl", {"started_unix_ns": time_ns(), "source_sha256": source_hashes})


def load_decoder(args):
    import torch
    import transformers
    from adaptive_decode import Decoder

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    load_args = {"dtype": dtype, "local_files_only": True, "attn_implementation": "sdpa"}
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.target, local_files_only=True)
    assistant_tokenizer = transformers.AutoTokenizer.from_pretrained(args.draft, local_files_only=True)
    if tokenizer.get_vocab() != assistant_tokenizer.get_vocab():
        raise ValueError("draft and target tokenizer token IDs differ")
    target = transformers.AutoModelForCausalLM.from_pretrained(args.target, **load_args).to(args.device).eval()
    draft = transformers.AutoModelForCausalLM.from_pretrained(args.draft, **load_args).to(args.device).eval()
    alignment = None
    if getattr(args, "alignment", None):
        from safetensors.torch import load_file

        alignment = load_file(args.alignment)["projection"]
        shape = draft.config.hidden_size, target.config.hidden_size
        if alignment.shape != shape:
            raise ValueError(f"expected alignment shape {shape}, found {tuple(alignment.shape)}")
        alignment = alignment.to(device=args.device, dtype=dtype)
    eos = target.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos or [])
    return Decoder(target, draft, eos, verify_width=getattr(args, "verify_width", 0),
                   draft_graph=getattr(args, "draft_graph", 0), alignment=alignment), tokenizer


def tokenized(tokenizer, text):
    formatted = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                              add_generation_prompt=True, enable_thinking=False)
    return tokenizer.encode(formatted, add_special_tokens=False)


def adaptive_policies(args):
    from adaptive_decode import Policy

    thresholds = {"margin": 1.2, "layer": 1.2, "drift": 1.2, "alignment": 1.2,
                  "history": 0.45, "random": 0.5}
    if args.thresholds:
        updates = json.loads(args.thresholds.read_text())
        for name in ("margin", "layer", "drift", "alignment", *FIXED_DECISION):
            if name in updates:
                thresholds[name] = float(updates[name])
    if "margin_once_tuned" in args.policies and "margin_once_tuned" not in thresholds:
        raise ValueError("the tuned route-once policy needs a threshold fitted at the first generated token")
    plan = json.loads(args.schedule.read_text()) if args.schedule else None
    if any(name in PLANNED for name in args.policies) and (plan is None or plan["k"] != args.k):
        raise ValueError("a schedule with the same k is required for planned policies")
    widths = json.loads(args.width_schedule.read_text()) if args.width_schedule else None
    if any(name in WIDTH_POLICIES for name in args.policies) and (widths is None or widths["max_k"] != args.k):
        raise ValueError("a width schedule with the same maximum k is required for width policies")
    phase = json.loads(args.phase_profile.read_text()) if args.phase_profile else None
    if any(name in PHASE_POLICIES for name in args.policies) and (phase is None or phase["width"] != args.k):
        raise ValueError("a phase profile with the same draft width is required for phase policies")
    return [Policy(name, thresholds.get(name, thresholds.get(name.removesuffix("_once"), 0.0)), args.cooldown,
                   schedule=plan if name in PLANNED else None, draft_cost_ratio=args.draft_cost_ratio,
                   width_schedule=widths["policies"][name] if name in WIDTH_POLICIES else None,
                   phase_profile=phase if name in PHASE_POLICIES else None, defer_width_first=args.defer_width_first)
            for name in args.policies]


def comparable_result(result):
    tokens = result["tokens"]
    steps = result["steps"]
    return {
        "n": len(tokens), "token_sha256": digest(tokens), "tokens": tokens,
        "wall_s": result["wall_s"], "decode_s": result["decode_s"], "ttft_s": result["ttft_s"],
        "drafted": result["drafted"], "accepted": result["accepted"], "rounds": len(steps),
        "asked": sum(step["asked"] for step in steps),
        "draft_ms": sum(step["draft_ms"] for step in steps),
        "resume_rows": sum(step["catchup_rows"] for step in steps),
        "audit_rounds": sum(step["checked"] > 0 for step in steps),
        "audit_rejections": sum(step["checked"] > 0 and not step["drafted"] for step in steps),
        "draft_width_counts": dict(Counter(step["limit"] for step in steps if step["asked"])),
    }


def execute_policy(decoder, tokens, policy, cap, k, trace):
    if policy.name == AR_UNPADDED_CONTROL:
        padded = decoder.verify_width
        decoder.verify_width = 0
        try:
            return decoder.run(tokens, cap=cap, k=k, policy=replace(policy, name="ar"), trace=trace)
        finally:
            decoder.verify_width = padded
    if policy.name in FEATURE_CONTROLS:
        return decoder.run(tokens, cap=cap, k=k, policy=replace(policy, name=policy.name.removesuffix("_features")),
                           trace=True)
    if policy.name == TUNED_CONTROL:
        policy = replace(policy, name="sd")
    elif policy.name == DELAYED_CONTROL:
        policy = replace(policy, name="sd_after_first")
    if policy.name != EAGER_CONTROL:
        return decoder.run(tokens, cap=cap, k=k, policy=policy, trace=trace)
    graph = decoder.graph_draft
    decoder.graph_draft = None
    try:
        return decoder.run(tokens, cap=cap, k=k, policy=replace(policy, name="sd"), trace=trace)
    finally:
        decoder.graph_draft = graph


def run_width(args, name):
    if name == DELAYED_CONTROL:
        return args.delayed_k or args.control_k or args.k
    return args.control_k if name == TUNED_CONTROL else args.k


def run_request(args, decoder, tokens, order, rep, example, rows, known):
    for policy in order:
        policy_k = run_width(args, policy.name)
        prefix = (example["task"], str(example["qid"]), rep, policy.name)
        if prefix in known:
            continue
        started_ns = time_ns()
        result = execute_policy(decoder, tokens, policy, args.cap, policy_k, args.trace)
        row = {"qid": example["qid"], "task": example["task"], "rep": rep,
               "policy": policy.name, "input_hash": digest(tokens), "input_n": len(tokens),
               "cap": args.cap, "k": policy_k, "started_unix_ns": started_ns, **comparable_result(result)}
        if args.trace:
            row["steps"] = result["steps"]
        append(rows, row)
        known.add(prefix)
        print(f"{rep} {row['task']} {row['qid']} {policy.name} {row['n']} tokens {row['wall_s']:.3f}s", flush=True)


def run_probes(args, decoder, tokens, example, rows, known):
    from adaptive_decode import Policy

    baseline = decoder.run(tokens, cap=args.cap, k=args.k, policy=Policy("ar"), trace=True)
    stages = {step["position"]: step for step in baseline["steps"]}
    intervention = "sd_once" if args.probe_action == "single" else "sd"
    for age in args.anchors:
        if age <= 0 or age + args.horizon > len(baseline["tokens"]):
            continue
        frozen_prefix = tokens + baseline["tokens"][:age]
        reference = baseline["tokens"][age:age + args.horizon]
        lags = [int(lag) for lag in args.lags]
        for lag in lags:
            tag = (example["task"], str(example["qid"]), age, lag)
            if tag in known:
                continue
            measurements = defaultdict(list)
            for rep in range(args.reps):
                for name in (["ar", "sd"] if (rep + age // 8) % 2 == 0 else ["sd", "ar"]):
                    action = intervention if name == "sd" else "ar"
                    result = decoder.run(frozen_prefix, cap=args.horizon, k=args.k, policy=Policy(action),
                                         seeded_draft_lag=lag if name == "sd" else None)
                    measurements[name].append({
                        "decode_s": result["decode_s"], "tokens": result["tokens"],
                        "first_accepted": result["steps"][0]["accepted"],
                        "first_drafted": result["steps"][0]["drafted"],
                    })
            ar_ms = 1000 * statistics.median(run["decode_s"] for run in measurements["ar"])
            sd_ms = 1000 * statistics.median(run["decode_s"] for run in measurements["sd"])
            match = all(run["tokens"] == reference for series in measurements.values() for run in series)
            row = {"qid": example["qid"], "task": example["task"], "age": age,
                   "probe_action": args.probe_action,
                   "lag": lag, "prefix_hash": digest(frozen_prefix), "reference_hash": digest(reference),
                   "signals": stages[age]["signals"], "ar_ms": ar_ms, "sd_ms": sd_ms,
                   "gain_ms": ar_ms - sd_ms, "all_reference_match": match,
                   "first_accepted": [run["first_accepted"] for run in measurements["sd"]],
                   "measurements": measurements}
            append(rows, row)
            known.add(tag)
            print(f"probe {row['task']} {row['qid']} age={age} lag={lag} gain_ms={ar_ms-sd_ms:.1f} match={match}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "full", "probe"), required=True)
    for name in ("draft", "target", "data", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--split", choices=("calibration", "test", "confirmation"), default="calibration")
    parser.add_argument("--calibration-per-task", type=int, default=5)
    parser.add_argument("--test-offset", type=int, default=0,
                        help="skip a fixed number of held-out prompts in each task")
    parser.add_argument("--per-task", type=int, default=3)
    parser.add_argument("--cap", type=int, default=96)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--counterbalanced", action="store_true",
                        help="use an exact reverse policy order for each prompt on odd repeats")
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--probe-action", choices=("sustained", "single"), default="sustained")
    parser.add_argument("--anchors", nargs="+", type=int, default=[8, 24, 48])
    parser.add_argument("--lags", nargs="+", type=int, default=[0, 8])
    parser.add_argument("--cooldown", type=int, default=4)
    parser.add_argument("--policies", nargs="+",
                        choices=POLICIES + PLANNED + FIXED_DECISION + WIDTH_POLICIES + PHASE_POLICIES + FEATURE_CONTROLS +
                                (ALIGNMENT, PROFILED_BANDIT, EAGER_CONTROL, TUNED_CONTROL, DELAYED_CONTROL,
                                 AR_UNPADDED_CONTROL),
                        default=list(POLICIES))
    parser.add_argument("--thresholds", type=Path)
    parser.add_argument("--schedule", type=Path)
    parser.add_argument("--width-schedule", type=Path)
    parser.add_argument("--defer-width-first", action="store_true",
                        help="choose width only after the target has produced its first token")
    parser.add_argument("--phase-profile", type=Path)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--verify-width", type=int, default=0,
                        help="numerical control that pads each target round to a fixed width")
    parser.add_argument("--draft-graph", type=int, default=0,
                        help="maximum cache length of an optional CUDA graph for one-token draft passes")
    parser.add_argument("--alignment", type=Path, help="weight-only target-to-draft linear projection")
    parser.add_argument("--draft-cost-ratio", type=float, default=0.0,
                        help="profiled draft token time divided by an unassisted target step")
    parser.add_argument("--control-k", type=int, default=0, help="fixed width for the validation-selected control")
    parser.add_argument("--delayed-k", type=int, default=0, help="optional separate width for delayed fixed speculation")
    args = parser.parse_args()
    if min(args.cap, args.k, args.reps, args.horizon, args.per_task, args.cooldown) < 1 or min(args.lags) < 0:
        parser.error("all limits must be positive; lag may be zero")
    if args.test_offset < 0 or (args.test_offset and args.split != "test"):
        parser.error("the held-out offset is available only for nonnegative test blocks")
    if args.draft_graph < 0 or (args.draft_graph and args.device == "cpu"):
        parser.error("a draft graph needs a nonnegative capacity and a CUDA device")
    if EAGER_CONTROL in args.policies and not args.draft_graph:
        parser.error("the eager control is only needed in a draft-graph comparison")
    if AR_UNPADDED_CONTROL in args.policies and not args.verify_width:
        parser.error("the unpadded control is only needed in a fixed-width verification comparison")
    if TUNED_CONTROL in args.policies and args.control_k < 1:
        parser.error("--control-k must be positive with the validation-selected control")
    if args.stage != "probe" and args.probe_action != "sustained":
        parser.error("single-round intervention applies only to paired probes")
    if {ALIGNMENT, "alignment_once", "width_alignment"}.intersection(args.policies) and args.alignment is None:
        parser.error("--alignment is required with the alignment policy")
    if PROFILED_BANDIT in args.policies and not 0 < args.draft_cost_ratio < float("inf"):
        parser.error("--draft-cost-ratio must be positive with the profiled bandit")
    if args.delayed_k < 0:
        parser.error("--delayed-k must be nonnegative")
    max_attempt = max(args.control_k, args.delayed_k,
                      args.k + (2 if {"ucb", PROFILED_BANDIT}.intersection(args.policies) else 0))
    if args.verify_width and args.verify_width <= max_attempt:
        parser.error("fixed verification width needs space for the draft and frontier token")
    import torch
    import transformers
    from adaptive_decode import Policy

    options = prompts(args)
    prepare(args.out, args, options, torch, transformers)
    decoder, tokenizer = load_decoder(args)
    print(f"models loaded; stage={args.stage}; prompts={len(options)}; device={args.device}", flush=True)
    warm_prompt = tokenized(tokenizer, SMOKE[-1][1])
    extra_warmup = (EAGER_CONTROL, TUNED_CONTROL, DELAYED_CONTROL, AR_UNPADDED_CONTROL, *FEATURE_CONTROLS)
    for name in ("ar", "sd", *(n for n in extra_warmup if n in args.policies)):
        width = run_width(args, name)
        execute_policy(decoder, warm_prompt, Policy(name), max(12, width + 2), width, False)
    path = args.out / "observations.jsonl"
    existing = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    if args.stage == "probe":
        known = {(row["task"], str(row["qid"]), row["age"], row["lag"]) for row in existing}
        for row in options:
            run_probes(args, decoder, tokenized(tokenizer, row["text"]), row, path, known)
    else:
        known = {(row["task"], str(row["qid"]), row["rep"], row["policy"]) for row in existing}
        policies = adaptive_policies(args)
        prompt_order = {(row["task"], row["qid"]): n for n, row in enumerate(options)}
        for rep in range(args.reps):
            cohort = list(options)
            random.Random(13097 + rep).shuffle(cohort)
            for n, row in enumerate(cohort):
                index = prompt_order[row["task"], row["qid"]] if args.counterbalanced else n
                offset = index % len(policies)
                order = policies[offset:] + policies[:offset]
                if rep % 2:
                    order = order[::-1]
                run_request(args, decoder, tokenized(tokenizer, row["text"]), order, rep, row, path, known)
    (args.out / "DONE").write_text("complete\n")


if __name__ == "__main__":
    main()
