"""Join official test outcomes to the released request timings and check the pairing."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from analyze import summarize as summarize_timings


def summarize(root):
    audit = root / "code-quality"
    controls = json.loads((audit / "controls.json").read_text())
    with (audit / "repairs.csv").open() as handle:
        outcomes = list(csv.DictReader(handle))
    checked = {}
    for item in outcomes:
        key = (item["cohort"], item["qid"], int(item["rep"]), int(item["k"]), int(item["cap"]))
        if key in checked:
            raise ValueError(f"Duplicate record: {key}")
        checked[key] = item
    expected = set()
    joined = defaultdict(dict)
    for cohort in sorted({r["cohort"] for r in outcomes}):
        for path in sorted((root / cohort).glob("r*-k*.jsonl")):
            for line in path.read_text().splitlines():
                r = json.loads(line)
                if r["task"] != "humanevalfix":
                    continue
                key = cohort, r["qid"], r["rep"], r["k"], r["cap"]
                score = checked[key]
                if key in expected or any(r[h] != score[h] for h in ("text_sha256", "output_sha256")):
                    raise ValueError(f"Record mismatch: {key}")
                expected.add(key)
                r["pass"] = score["status"] == "pass"
                joined[cohort, r["k"]][r["qid"], r["rep"], r["cap"]] = r
    if expected != set(checked) or {key[1] for key in checked} != set(controls):
        raise ValueError("Score coverage mismatch")
    summary = {}
    for (cohort, k), assisted in sorted(joined.items()):
        if not k:
            continue
        baseline = joined[cohort, 0]
        if assisted.keys() != baseline.keys():
            raise ValueError(f"Unpaired requests in {cohort}")
        both_times = [0., 0.]
        by_rep = {}
        differing_text = 0
        timed = []
        for key, a in assisted.items():
            b = baseline[key]
            if b["prompt_sha256"] != a["prompt_sha256"]:
                raise ValueError(f"Prompt mismatch: {key}")
            timed.append(dict(a, base=b, equal=b["output_sha256"] == a["output_sha256"]))
            rep = str(a["rep"])
            counts = by_rep.setdefault(rep, Counter())
            counts["n"] += 1
            counts["baseline_pass"] += b["pass"]
            counts["assisted_pass"] += a["pass"]
            counts["baseline_at_cap"] += b["stop"] == "limit"
            counts["assisted_at_cap"] += a["stop"] == "limit"
            counts["both_pass"] += b["pass"] and a["pass"]
            counts["baseline_only"] += b["pass"] and not a["pass"]
            counts["assisted_only"] += a["pass"] and not b["pass"]
            differing_text += a["text_sha256"] != b["text_sha256"]
            if a["pass"] and b["pass"]:
                both_times[0] += b["wall_s"]
                both_times[1] += a["wall_s"]
        timing = summarize_timings(timed)
        summary[f"{cohort}/k{k}"] = {
            "full_speedup": timing["speed"], "speed_ci": timing["ci"],
            "exact_pairs": timing["exact"], "acceptance": timing["acceptance"],
            "by_rep": by_rep, "different_text_pairs": differing_text,
            "both_pass_baseline_s": both_times[0], "both_pass_assisted_s": both_times[1],
            "both_pass_speedup": both_times[0] / both_times[1] if both_times[1] else None}
    short = joined["llama-code", 0]
    long = joined["llama-code-long", 0]
    paired = [(s, long[q, rep, 512]) for (q, rep, cap), s in short.items()]
    if len(short) != 48 or len(long) != 48 or any(
            s["prompt_sha256"] != l["prompt_sha256"] for s, l in paired):
        raise ValueError("Llama cap check requires 24 identical prompts measured twice")
    cap_changes = {}
    for rep in (0, 1):
        group = [(s, l) for s, l in paired if s["rep"] == rep]
        cap_changes[rep] = {
            "newly_passing": sum(l["pass"] and not s["pass"] for s, l in group),
            "newly_failing": sum(s["pass"] and not l["pass"] for s, l in group),
            "short_eos": sum(s["stop"] == "eos" for s, l in group),
            "short_eos_same_tokens": sum(s["stop"] == "eos" and
                s["output_sha256"] == l["output_sha256"] for s, l in group)}
    return {"scored_requests": len(outcomes), "llama_baseline_cap_change_by_rep": cap_changes, "unique_problems": len(controls),
            "unique_problem_texts": len({(r["qid"], r["text_sha256"]) for r in outcomes}),
            "canonical_pass": sum(v["canonical_solution"] == "pass" for v in controls.values()),
            "original_bug_detected": sum(v["buggy_solution"] != "pass" for v in controls.values()),
            "comparisons": summary}


def write_table(summary, output):
    selected = [
        ("Qwen 4B", "code-holdout/k16", "16", "256"),
        ("Qwen 9B", "9b-code/k16", "16", "256"),
        ("Qwen 9B (new)", "9b-code-confirmation/k16", "16", "256"),
        ("Llama 8B", "llama-code/k8", "8", "256"),
        ("Llama 8B", "llama-code-long/k8", "8", "512"),
    ]
    lines = [r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{3pt}",
             r"\caption{Python repair accuracy and latency. Pass counts are per 24 questions "
             r"in the first timing pass. The final columns give "
             r"speedup on all requests and on pairs where both repairs passed, pooling both passes.}",
             r"\label{tab:quality}",
             r"\begin{tabular}{lrrrrrr}\toprule",
             r"Target & $K$ & Cap & Alone & Draft & All & Both pass \\ \midrule"]
    for label, key, k, cap in selected:
        row = summary["comparisons"][key]
        first = row["by_rep"]["0"]
        passed = f"{first['baseline_pass']} & {first['assisted_pass']}"
        lines.append(f"{label} & {k} & {cap} & {passed} & "
                     f"{row['full_speedup']:.3f} & {row['both_pass_speedup']:.3f} " + r"\\")
    lines.append(r"\bottomrule\end{tabular}\end{table}")
    output.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("--table", type=Path)
    args = p.parse_args()
    data = summarize(args.results)
    if args.table:
        write_table(data, args.table)
    print(json.dumps(data, indent=2, sort_keys=True))
