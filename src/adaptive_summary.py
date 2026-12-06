"""Calibrate and summarize paired adaptive-decoding experiments without a GPU."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
from types import SimpleNamespace


SIGNALS = ("margin", "layer", "drift")


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def score(name, features):
    return features["margin"] + (0.0 if name == "margin" else features[name + "_score"])


def available_signals(rows):
    return SIGNALS + (("alignment",) if all("alignment_score" in row["signals"] for row in rows) else ())


def auc(scores, outcomes):
    yes = [s for s, outcome in zip(scores, outcomes) if outcome]
    no = [s for s, outcome in zip(scores, outcomes) if not outcome]
    if not yes or not no:
        return None
    return sum((good > bad) + 0.5 * (good == bad) for good in yes for bad in no) / (len(yes) * len(no))


def calibrate(args):
    observed = read(args.probes)
    rows = [r for r in observed if r["all_reference_match"] and r["lag"] == args.lag and r["signals"] is not None]
    if not rows:
        raise SystemExit("no token-identical calibration windows with the chosen draft lag")
    cutoff, candidates = {}, {}
    for name in available_signals(rows):
        paired = [(score(name, r["signals"]), r["gain_ms"]) for r in rows]
        scores = sorted(value for value, _ in paired)
        if args.criterion == "activation":
            cutoff[name] = scores[min(len(scores) - 1, int(len(scores) * (1.0 - args.activation)))]
        else:
            thresholds = {scores[0] - 1, scores[-1] + 1}
            thresholds.update(scores[int(len(scores) * fraction)] for fraction in (0.125, 0.25, 0.5, 0.75, 0.875))
            ranked = []
            for threshold in sorted(thresholds):
                selected = [gain for value, gain in paired if value >= threshold]
                ranked.append({"threshold": threshold, "selected": len(selected), "saved_ms": sum(selected)})
            best = max(ranked, key=lambda r: (r["saved_ms"], -r["selected"]))
            cutoff[name] = best["threshold"]
            candidates[name] = ranked
    args.out.write_text(json.dumps(cutoff, indent=2) + "\n")
    metadata = {"probe_sha256": hashlib.sha256(args.probes.read_bytes()).hexdigest(),
                "matched_windows": len(rows), "target_activation": args.activation,
                "lag": args.lag, "criterion": args.criterion, "cutoffs": cutoff}
    if candidates:
        metadata["calibration_candidates"] = candidates
    args.out.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2) + "\n")


def conditional_rank(rows, signal):
    comparisons = 0
    correct = 0.0
    for i, x in enumerate(rows):
        for y in rows[i + 1:]:
            if x["task"] != y["task"] or x["lag"] != y["lag"] or x["qid"] == y["qid"]:
                continue
            if abs(x["signals"]["margin"] - y["signals"]["margin"]) > 0.75:
                continue
            difference = x["gain_ms"] - y["gain_ms"]
            if abs(difference) <= 2:
                continue
            predicted = x["signals"][signal + "_score"] - y["signals"][signal + "_score"]
            comparisons += 1
            correct += 0.5 if predicted == 0 else float(predicted * difference > 0)
    return {"pairs": comparisons, "fraction_ordered_correctly": correct / comparisons if comparisons else None}


def incremental_signal(rows, signal, repeats=199):
    """Shuffle the added score within task and generation age, holding margin fixed."""
    strata = defaultdict(list)
    for i, row in enumerate(rows):
        strata[row["task"], row["age"]].append(i)
    margins = [score("margin", r["signals"]) for r in rows]
    extra = [r["signals"][signal + "_score"] for r in rows]
    labels = [r["gain_ms"] > 2 for r in rows]
    baseline = auc(margins, labels)
    if baseline is None:
        return None
    observed = auc([a + b for a, b in zip(margins, extra)], labels) - baseline
    rng = random.Random(29353)
    larger = 0
    for _ in range(repeats):
        permutation = extra[:]
        for group in strata.values():
            values = [extra[i] for i in group]
            rng.shuffle(values)
            for i, value in zip(group, values):
                permutation[i] = value
        null = auc([a + b for a, b in zip(margins, permutation)], labels) - baseline
        larger += null >= observed
    return {"auc_increment": observed, "null_at_least_as_large": (larger + 1) / (repeats + 1)}


def cross_repeat_oracle(rows, *, one_choice_per_prompt=False):
    """Choose on one timing repeat and measure on the other to expose noise bias."""
    total_ar = total_selected = 0.0
    n = 0
    grouped = defaultdict(list)
    for index, row in enumerate(rows):
        key = (row["task"], str(row["qid"])) if one_choice_per_prompt else index
        if all(len(row["measurements"][m]) >= 2 for m in ("ar", "sd")):
            grouped[key].append(row["measurements"])
    for windows in grouped.values():
        elapsed = {m: [sum(pair[m][i]["decode_s"] for pair in windows) for i in range(2)] for m in ("ar", "sd")}
        for choose, evaluate in ((0, 1), (1, 0)):
            total_ar += elapsed["ar"][evaluate]
            selection = "sd" if elapsed["sd"][choose] < elapsed["ar"][choose] else "ar"
            total_selected += elapsed[selection][evaluate]
            n += len(windows)
    return {"speedup": total_ar / total_selected if n else None, "cross_evaluated_pairs": n}


def within_prompt_ranking(rows, name):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["task"], row["qid"]].append(row)
    pairs = prompts = 0
    correct = 0.0
    for windows in grouped.values():
        faster = [score(name, row["signals"]) for row in windows if row["gain_ms"] > 2]
        slower = [score(name, row["signals"]) for row in windows if row["gain_ms"] < -2]
        concordance = auc(faster + slower, [True] * len(faster) + [False] * len(slower))
        if concordance is not None:
            count = len(faster) * len(slower)
            prompts += 1
            pairs += count
            correct += concordance * count
    return {"pairs": pairs, "prompts": prompts, "auc": correct / pairs if pairs else None}


def summarize_probes(args):
    observed = read(args.probes)
    interventions = {r.get("probe_action", "sustained") for r in observed}
    if len(interventions) != 1:
        raise ValueError("expected one intervention per probe run")
    matched = [r for r in observed if r["all_reference_match"] and r["signals"]]
    thresholds = json.loads(args.thresholds.read_text()) if args.thresholds else {}
    groups = {str(lag): [r for r in matched if r["lag"] == lag] for lag in sorted({r["lag"] for r in observed})}
    output = {"intervention": interventions.pop(), "measurement_rows": len(observed),
              "matched_rows": len(matched), "by_lag": {}}
    for key, rows in groups.items():
        if not rows:
            continue
        ar_ms = sum(r["ar_ms"] for r in rows)
        summary = {"n": len(rows), "sd_faster": sum(r["gain_ms"] > 2 for r in rows),
                   "ar_faster": sum(r["gain_ms"] < -2 for r in rows),
                   "within_2_ms": sum(abs(r["gain_ms"]) <= 2 for r in rows),
                   "draft_action_speedup": ar_ms / sum(r["sd_ms"] for r in rows),
                   "in_sample_oracle_speedup": ar_ms / sum(min(r["ar_ms"], r["sd_ms"]) for r in rows),
                   "cross_repeat_oracle": cross_repeat_oracle(rows),
                   "cross_repeat_route_once": cross_repeat_oracle(rows, one_choice_per_prompt=True),
                   "signals": {}}
        if output["intervention"] == "sustained":
            summary["always_sd_speedup"] = summary["draft_action_speedup"]
        for name in available_signals(rows):
            scores = [score(name, r["signals"]) for r in rows]
            signal = {"auc_speedup": auc(scores, [r["gain_ms"] > 2 for r in rows]),
                      "auc_first_token_accepted": auc(scores, [statistics.median(r["first_accepted"]) > 0 for r in rows]),
                      "within_prompt_ranking": within_prompt_ranking(rows, name)}
            if name in thresholds:
                use = [s >= thresholds[name] for s in scores]
                predicted_ms = sum(r["sd_ms"] if select else r["ar_ms"] for select, r in zip(use, rows))
                signal.update({"activation": sum(use) / len(use), "offline_speedup": ar_ms / predicted_ms})
            if name != "margin":
                signal["auc_added_score_alone"] = auc([r["signals"][name + "_score"] for r in rows],
                                                       [r["gain_ms"] > 2 for r in rows])
                signal["within_margin"] = conditional_rank(rows, name)
                signal["within_task_age_shuffle"] = incremental_signal(rows, name)
            summary["signals"][name] = signal
        output["by_lag"][key] = summary
    return output


def interval(by_prompt, seed=613):
    if len(by_prompt) < 2:
        return None
    rng = random.Random(seed)
    strata = defaultdict(list)
    for (task, _), pair in by_prompt.items():
        strata[task].append(pair)
    results = []
    for _ in range(2000):
        sample = [pair for pairs in strata.values() for pair in rng.choices(pairs, k=len(pairs))]
        results.append(sum(a for a, _ in sample) / sum(b for _, b in sample))
    results.sort()
    return [results[49], results[1949]]


def common_prefix(left, right):
    return next((index for index, (a, b) in enumerate(zip(left, right)) if a != b),
                min(len(left), len(right)))


def sum_speedup(pairs, metric):
    return (sum(a[metric] for a, _ in pairs) / sum(b[metric] for _, b in pairs)) if pairs else None


def repeat_agreement(pairs):
    repeated = defaultdict(list)
    for a, b in pairs:
        repeated[a["task"], str(a["qid"])].append((a["token_sha256"], b["token_sha256"]))
    repeats = [rows for rows in repeated.values() if len(rows) > 1]
    return {"questions": len(repeats), "target_consistent": sum(len({a for a, _ in rows}) == 1 for rows in repeats),
            "policy_consistent": sum(len({b for _, b in rows}) == 1 for rows in repeats)}


def draft_cost_ratio(rows):
    target_ms = {}
    for row in rows:
        if row["policy"] == "ar":
            key = row["task"], str(row["qid"]), row["rep"]
            target_ms[key] = 1000 * row["decode_s"] / row["rounds"]
    ratios = []
    for row in rows:
        key = row["task"], str(row["qid"]), row["rep"]
        if row["policy"] == "sd" and row["drafted"] and key in target_ms:
            ratios.append(row["draft_ms"] / row["drafted"] / target_ms[key])
    if not ratios:
        raise ValueError("cost profiling needs paired target-only and fixed SD calibration")
    return statistics.median(ratios)


def choose_width(paths, fallback):
    widths = {}
    for path in paths:
        records = read(path)
        widths_here = {r["k"] for r in records if r["policy"] == "sd"}
        if len(widths_here) != 1:
            raise ValueError(f"expect one fixed SD width in {path}")
        width = widths_here.pop()
        if width in widths:
            raise ValueError(f"duplicate calibration for draft width {width}")
        modes = defaultdict(dict)
        for row in records:
            modes[row["task"], str(row["qid"]), row["rep"]][row["policy"]] = row
        widths[width] = {key: (row["ar"], row["sd"]) for key, row in modes.items()
                         if {"ar", "sd"}.issubset(row) and row["ar"]["token_sha256"] == row["sd"]["token_sha256"]}
    shared = sorted(set.intersection(*(set(rows) for rows in widths.values())))
    for key in shared:
        if len({(source[key][0]["input_hash"], source[key][0]["token_sha256"]) for source in widths.values()}) != 1:
            raise ValueError(f"input or target output changed across width profiles at {key}")
    speeds = {k: sum_speedup([pairs[key] for key in shared], "wall_s") for k, pairs in widths.items()}
    if len(shared) >= 6:
        selected = max(sorted(widths), key=speeds.get)
    else:
        selected = fallback if fallback in widths else min(widths)
    return {"selected": selected, "token_identical_common_pairs": len(shared), "wall_speedup": speeds}


def request_groups(args):
    observed = read(args.requests)
    groups = defaultdict(dict)
    for r in observed:
        ident = r["task"], str(r["qid"]), r["rep"]
        if r["policy"] in groups[ident]:
            raise ValueError(f"duplicate result for {ident} and {r['policy']}")
        groups[ident][r["policy"]] = r
    if getattr(args, "require_complete", False):
        directory = args.requests.parent
        manifest = json.loads((directory / "manifest.json").read_text())
        arguments = manifest["arguments"]
        if not (directory / "DONE").is_file():
            raise ValueError(f"incomplete request run in {directory}")
        expected = {(*key.split("::", 1), repeat, policy) for key in manifest["ordered_prompt_keys"]
                    for repeat in range(arguments["reps"]) for policy in arguments["policies"]}
        actual = {(*key, policy) for key, methods in groups.items() for policy in methods}
        if actual != expected:
            raise ValueError(f"request matrix differs from its manifest: {len(expected - actual)} missing, "
                             f"{len(actual - expected)} unexpected")
    return groups


def summarize_requests(args):
    groups = request_groups(args)
    report = {}
    policies = sorted({mode for modes in groups.values() for mode in modes if mode != "ar"})
    tasks = ["all", *sorted({task for task, _, _ in groups})]
    for task in tasks:
        for policy in policies:
            picked = [(a, rows["ar"], rows[policy]) for (a, _, _), rows in groups.items()
                      if (a == task or task == "all") and {"ar", policy}.issubset(rows)]
            if not picked:
                continue
            if any(a["input_hash"] != b["input_hash"] for _, a, b in picked):
                raise ValueError("paired tokenized inputs differ")
            all_pairs = [(a, b) for _, a, b in picked]
            matched = [(a, b) for a, b in all_pairs if a["tokens"] == b["tokens"]]
            by_prompt = defaultdict(lambda: [0.0, 0.0])
            all_by_prompt = defaultdict(lambda: [0.0, 0.0])
            for a, b in all_pairs:
                key = a["task"], str(a["qid"])
                all_by_prompt[key][0] += a["wall_s"]
                all_by_prompt[key][1] += b["wall_s"]
            for a, b in matched:
                key = a["task"], str(a["qid"])
                by_prompt[key][0] += a["wall_s"]
                by_prompt[key][1] += b["wall_s"]
            draft_total = sum(b["drafted"] for _, _, b in picked)
            rounds = sum(b["rounds"] for _, _, b in picked)
            outputs = sum(b["n"] for _, _, b in picked)
            divergences = [common_prefix(a["tokens"], b["tokens"]) for a, b in all_pairs
                           if a["tokens"] != b["tokens"]]
            got = {
                "pairs": len(picked), "matched": len(matched), "matched_prompts": len(by_prompt),
                "wall_speedup_all": sum_speedup(all_pairs, "wall_s"),
                "all_ci95": interval(all_by_prompt),
                "wall_speedup_matched": sum_speedup(matched, "wall_s"),
                "decode_speedup_matched": sum_speedup(matched, "decode_s"),
                "ttft_speedup_matched": sum_speedup(matched, "ttft_s"),
                "matched_ci95": interval(by_prompt),
                "repeat_agreement": repeat_agreement(all_pairs),
                "matched_pairs_faster": sum(b["wall_s"] < a["wall_s"] for a, b in matched),
                "matched_pairs_over_5pct_slower": sum(b["wall_s"] > 1.05 * a["wall_s"] for a, b in matched),
                "matched_decode_tokens_per_s": (sum(b["n"] for _, b in matched) /
                                                sum(b["decode_s"] for _, b in matched)) if matched else None,
                "first_difference_median": statistics.median(divergences) if divergences else None,
                "asked_per_round": sum(b["asked"] for _, _, b in picked) / rounds,
                "draft_time_share": sum(b["draft_ms"] for _, b in all_pairs) /
                                    (1000 * sum(b["decode_s"] for _, b in all_pairs)),
                "draft_tokens_per_output": draft_total / outputs,
                "accepted_per_draft": sum(b["accepted"] for _, _, b in picked) / draft_total if draft_total else None,
                "total_seconds": sum(b["wall_s"] for _, _, b in picked),
            }
            if policy == "audit" and all("audit_rounds" in b for _, b in all_pairs):
                got["audit_rounds"] = sum(b["audit_rounds"] for _, b in all_pairs)
                got["audit_rejections"] = sum(b["audit_rejections"] for _, b in all_pairs)
            if all("draft_width_counts" in b for _, b in all_pairs):
                width_counts = Counter()
                for _, b in all_pairs:
                    width_counts.update(b["draft_width_counts"])
                got["draft_width_counts"] = dict(width_counts)
            compared = {}
            for control in ("sd", "sd_eager", "sd_selected", "sd_delayed", "margin", "margin_once", "alignment_once", "history", "ucb",
                            "ucb_profiled", "state_greedy", "width_pooled", "width_margin"):
                if control == policy:
                    continue
                paired_control = defaultdict(lambda: [0.0, 0.0])
                direct = defaultdict(lambda: [0.0, 0.0])
                cases = direct_cases = 0
                for key, rows in groups.items():
                    if (task != "all" and task != key[0]) or not {"ar", policy, control}.issubset(rows):
                        continue
                    if rows[policy]["tokens"] != rows[control]["tokens"]:
                        continue
                    direct[key[:2]][0] += rows[control]["wall_s"]
                    direct[key[:2]][1] += rows[policy]["wall_s"]
                    direct_cases += 1
                    if rows[policy]["tokens"] != rows["ar"]["tokens"]:
                        continue
                    paired_control[key[:2]][0] += rows[control]["wall_s"]
                    paired_control[key[:2]][1] += rows[policy]["wall_s"]
                    cases += 1
                if direct_cases:
                    compared[control] = {
                        "matched_pairs": cases,
                        "matched_prompts": len(paired_control),
                        "speedup": (sum(a for a, _ in paired_control.values()) /
                                    sum(b for _, b in paired_control.values())) if cases else None,
                        "ci95": interval(paired_control),
                        "direct_matched_pairs": direct_cases,
                        "direct_matched_prompts": len(direct),
                        "direct_speedup": sum(a for a, _ in direct.values()) / sum(b for _, b in direct.values()),
                        "direct_ci95": interval(direct),
                    }
            got["vs_other_controls"] = compared
            report.setdefault(task, {})[policy] = got
    return report


def summarize_cohort(args):
    groups = request_groups(args)
    reference = args.modes[0]
    modes = set(args.modes)
    complete = {key: rows for key, rows in groups.items() if modes.issubset(rows)}
    if not complete:
        raise ValueError("no requests contain every selected method")
    if any(len({rows[mode]["input_hash"] for mode in modes}) != 1 for rows in complete.values()):
        raise ValueError("paired tokenized inputs differ")
    common = {key: rows for key, rows in complete.items()
              if all(rows[mode]["tokens"] == rows[reference]["tokens"] for mode in modes)}
    report = {}
    for task in ("all", *sorted({task for task, _, _ in complete})):
        paired = [rows for key, rows in complete.items() if key[0] == task or task == "all"]
        matched = {key: rows for key, rows in common.items() if key[0] == task or task == "all"}
        report[task] = {"paired_runs": len(paired), "joint_exact_runs": len(matched),
                        "joint_exact_prompts": len({key[:2] for key in matched}), "reference": reference,
                        "policies": {}}
        for mode in args.modes:
            exact_pairs = [(rows[reference], rows[mode]) for rows in matched.values()]
            by_prompt = defaultdict(lambda: [0.0, 0.0])
            for a, b in exact_pairs:
                key = a["task"], str(a["qid"])
                by_prompt[key][0] += a["wall_s"]
                by_prompt[key][1] += b["wall_s"]
            report[task]["policies"][mode] = {
                "wall_speedup_all": sum_speedup([(r[reference], r[mode]) for r in paired], "wall_s"),
                "wall_speedup_joint_exact": sum_speedup(exact_pairs, "wall_s"),
                "decode_speedup_joint_exact": sum_speedup(exact_pairs, "decode_s"),
                "ttft_speedup_joint_exact": sum_speedup(exact_pairs, "ttft_s"),
                "wall_ci95_joint_exact": interval(by_prompt) if mode != reference else None,
                "decode_tokens_per_second_joint_exact": (sum(b["n"] for _, b in exact_pairs) /
                                                         sum(b["decode_s"] for _, b in exact_pairs)
                                                         if exact_pairs else None),
                "joint_exact_runs_faster": sum(b["wall_s"] < a["wall_s"] for a, b in exact_pairs),
                "joint_exact_runs_5pct_slower": sum(b["wall_s"] > 1.05 * a["wall_s"] for a, b in exact_pairs),
            }
    return report


def compare_probes(args):
    first, second = ({(r["task"], str(r["qid"]), r["age"], r["lag"]): r for r in read(source)
                      if r["all_reference_match"]} for source in (args.first, args.second))
    shared = sorted(first.keys() & second.keys())
    if not shared:
        raise ValueError("no exact probe windows occur in both runs")
    for key in shared:
        if any(first[key].get(field) != second[key].get(field) for field in ("prefix_hash", "reference_hash")):
            raise ValueError(f"reference continuation differs at {key}")
        if first[key].get("probe_action", "sustained") != second[key].get("probe_action", "sustained"):
            raise ValueError(f"draft intervention differs at {key}")

    def outcome(time_saved_ms):
        if time_saved_ms > 2:
            return "draft_faster"
        if time_saved_ms < -2:
            return "target_faster"
        return "within_2_ms"

    report = {}
    for lag in sorted({key[-1] for key in shared}):
        windows = [(first[key], second[key]) for key in shared if key[-1] == lag]
        transitions = Counter(f"{outcome(a['gain_ms'])}_to_{outcome(b['gain_ms'])}" for a, b in windows)
        timings = {}
        for metric in ("ar_ms", "sd_ms", "gain_ms"):
            timings[metric] = {"first_median": statistics.median(a[metric] for a, _ in windows),
                               "second_median": statistics.median(b[metric] for _, b in windows),
                               "median_paired_change": statistics.median(b[metric] - a[metric] for a, b in windows)}
        report[lag] = {"joint_exact_windows": len(windows), "outcome_transitions": transitions, "timings_ms": timings}
    return report


def compare_common_run_pairs(args):
    complete = {}
    for path in args.observations:
        name = path.parent.name
        if name in complete:
            raise ValueError(f"repeated experiment name: {name}")
        groups = request_groups(SimpleNamespace(requests=path, require_complete=True))
        complete[name] = {key: (g["ar"], g[args.policy]) for key, g in groups.items()
                          if {"ar", args.policy}.issubset(g) and g["ar"]["tokens"] == g[args.policy]["tokens"]}
    keys = sorted(set.intersection(*(set(pairs) for pairs in complete.values())))
    if not keys:
        raise ValueError("no input appears with token-identical paired outputs in every block")
    for key in keys:
        if len({(r["input_hash"], r["cap"]) for pairs in complete.values() for r in pairs[key]}) != 1:
            raise ValueError(f"input or generation cap differs at {key}")
    report = {}
    for name, pairs in complete.items():
        by_prompt = defaultdict(lambda: [0.0, 0.0])
        for key in keys:
            a, b = pairs[key]
            by_prompt[key[:2]][0] += a["wall_s"]
            by_prompt[key[:2]][1] += b["wall_s"]
        report[name] = {"wall_speedup": sum_speedup([pairs[key] for key in keys], "wall_s"),
                        "ci95": interval(by_prompt)}
    return {"policy": args.policy, "pairs": len(keys), "prompts": len({key[:2] for key in keys}), "runs": report}


def fit_latch(args):
    from benchmark import digest

    profile = {(r["task"], str(r["qid"])): r for r in read(args.features)
               if r["ar_matches_trace"] and r["n"] > 1}
    arguments = json.loads((args.requests.parent / "manifest.json").read_text())["arguments"]
    if arguments["split"] != "calibration":
        raise ValueError("the route-once threshold requires calibration requests")
    groups = request_groups(args)
    samples = []
    for key, methods in groups.items():
        row = profile.get(key[:2])
        if row is None:
            continue
        ordinary, delayed = methods["ar"], methods["sd_delayed"]
        if digest(ordinary["tokens"][:row["n"]]) != row["reference_hash"]:
            raise ValueError(f"target reference differs between first-token readout and timing at {key}")
        if ordinary["tokens"] == delayed["tokens"]:
            samples.append((row["signals"][1]["margin"], ordinary["wall_s"] - delayed["wall_s"]))
    if not samples:
        raise ValueError("no exact calibration pairs for route-once selection")
    values = sorted({value for value, _ in samples})
    candidates = []
    for threshold in (*values, values[-1] + 1):
        gains = [gain for value, gain in samples if value >= threshold]
        candidates.append({"cutoff": threshold, "drafted_requests": len(gains), "total_saved_s": sum(gains)})
    chosen = max(candidates, key=lambda c: (c["total_saved_s"], -c["drafted_requests"]))
    original = json.loads(args.thresholds.read_text())
    out = {**original, "margin_once_tuned": chosen["cutoff"]}
    args.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    evidence = {"exact_pairs": len(samples), "calibration_prompts": len(profile), "selected": chosen,
                "measured_candidates": candidates}
    args.out.with_suffix(".meta.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode", required=True)
    calibration = sub.add_parser("calibrate")
    calibration.add_argument("--probes", type=Path, required=True)
    calibration.add_argument("--out", type=Path, required=True)
    calibration.add_argument("--activation", type=float, default=0.5)
    calibration.add_argument("--lag", type=int, default=0)
    calibration.add_argument("--criterion", choices=("activation", "saving"), default="activation")
    probes = sub.add_parser("probes")
    probes.add_argument("--probes", type=Path, required=True)
    probes.add_argument("--thresholds", type=Path)
    requests = sub.add_parser("requests")
    requests.add_argument("--requests", type=Path, required=True)
    requests.add_argument("--require-complete", action="store_true")
    cohort = sub.add_parser("cohort", help="compare selected methods on the same exact-token subset")
    cohort.add_argument("--requests", type=Path, required=True)
    cohort.add_argument("--require-complete", action="store_true")
    cohort.add_argument("--modes", nargs="+", required=True, help="list the reference method first")
    paired_probes = sub.add_parser("compare-probes", help="compare timing at the same exact continuation windows")
    paired_probes.add_argument("--first", type=Path, required=True)
    paired_probes.add_argument("--second", type=Path, required=True)
    common_runs = sub.add_parser("compare-common-run-pairs", help="compare identical inputs across experiment blocks")
    common_runs.add_argument("--observations", type=Path, required=True, nargs="+")
    common_runs.add_argument("--policy", default="sd")
    latch = sub.add_parser("fit-latch", help="calibrate a route-once threshold on first-token readouts")
    for field in ("features", "requests", "thresholds", "out"):
        latch.add_argument("--" + field, type=Path, required=True)
    latch.set_defaults(require_complete=True)
    cost = sub.add_parser("draft-ratio")
    cost.add_argument("--requests", type=Path, required=True)
    width = sub.add_parser("choose-width")
    width.add_argument("--requests", type=Path, required=True, nargs="+")
    width.add_argument("--out", type=Path, required=True)
    width.add_argument("--fallback", type=int, default=4)
    args = cli.parse_args()
    if args.mode == "calibrate":
        if not math.isfinite(args.activation) or not 0 < args.activation < 1:
            cli.error("activation must be between zero and one")
        calibrate(args)
    elif args.mode == "draft-ratio":
        print(draft_cost_ratio(read(args.requests)))
    elif args.mode == "cohort":
        if len(set(args.modes)) != len(args.modes) or len(args.modes) < 2:
            cli.error("cohort mode needs at least two distinct policies")
        print(json.dumps(summarize_cohort(args), indent=2, allow_nan=False))
    elif args.mode == "compare-probes":
        print(json.dumps(compare_probes(args), indent=2, allow_nan=False))
    elif args.mode == "compare-common-run-pairs":
        if len(args.observations) < 2:
            cli.error("compare-common-run-pairs needs at least two experiment blocks")
        print(json.dumps(compare_common_run_pairs(args), indent=2, allow_nan=False))
    elif args.mode == "fit-latch":
        fit_latch(args)
    elif args.mode == "choose-width":
        selection = choose_width(args.requests, args.fallback)
        args.out.write_text(json.dumps(selection, indent=2, allow_nan=False) + "\n")
        print(selection["selected"])
    else:
        output = summarize_probes(args) if args.mode == "probes" else summarize_requests(args)
        print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
