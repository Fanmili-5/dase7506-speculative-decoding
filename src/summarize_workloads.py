"""Verify and summarize fixed-cap translation and summarization comparisons."""
import argparse
import csv
import json
from pathlib import Path

from analyze import read_rows, speed, summarize
from matched_workloads import CAP


TASKS = ("translation", "summarization")
MODES = (0, 8)
PASSES = (0, 1)


def key(row):
    return row["qid"], row["rep"], row["k"]


def fixed_cap(path):
    return [row for row in read_rows(path) if row["cap"] == CAP and row["k"] in MODES]


def peak_memory(path):
    result = {}
    for k in MODES:
        measurements = []
        for rep in PASSES:
            file = path / f"r{rep}-k{k}.gpu.csv"
            with file.open(newline="") as trace:
                memory = [int(row[1]) for row in csv.reader(trace)
                          if len(row) == 5 and row[1].strip().isdigit()]
            if not memory:
                raise ValueError(f"Missing memory samples in {file}")
            measurements.append(max(memory))
        result[k] = measurements
    return result


def compare(results, archive):
    original = results / "raw"
    baseline = fixed_cap(original)
    template = {key(row): row for row in baseline}
    questions = {row["qid"] for row in baseline}
    expected = {(q, rep, k) for q in questions for rep in PASSES for k in MODES}
    if len(questions) != 32 or len(template) != len(baseline) or expected != template.keys():
        raise ValueError("Incomplete original four-block comparison")

    report = {}
    for family, path in (("qwen4", original), ("qwen9", archive / "qwen"), ("llama8", archive / "llama")):
        rows = fixed_cap(path)
        index = {key(row): row for row in rows}
        if len(index) != len(rows) or index.keys() != expected:
            raise ValueError(f"Incomplete or duplicate observations for {family}")
        if family != "qwen4":
            if not (path / "DONE").is_file() or len(read_rows(path)) != len(rows):
                raise ValueError(f"Unexpected run coverage for {family}")
            tags = [json.loads(line)["tag"] for line in (path / "commands.jsonl").read_text().splitlines()]
            last_starts = list(dict.fromkeys(reversed(tags)))[::-1]
            if last_starts != ["r0-k0", "r0-k8", "r1-k8", "r1-k0"]:
                raise ValueError(f"Unexpected server block order for {family}")
        for rep in PASSES:
            for k in MODES:
                within_block = [row["qid"] for row in rows if (row["rep"], row["k"]) == (rep, k)]
                original_block = [row["qid"] for row in baseline if (row["rep"], row["k"]) == (rep, k)]
                if within_block != original_block:
                    raise ValueError(f"Request order is different for {family}")

        for row in rows:
            base = index[row["qid"], row["rep"], 0]
            reference = template[key(row)]
            if (row["task"], row["band"]) != (reference["task"], reference["band"]):
                raise ValueError(f"Source prompt strata changed for {family}")
            if (row["prompt_sha256"] != base["prompt_sha256"] or row["prompt_n"] != row["input_tokens"]
                    or row["prompt_sha256"] != index[row["qid"], 0, 0]["prompt_sha256"]
                    or row["input_tokens"] != base["input_tokens"]):
                raise ValueError(f"Unmatched input or incomplete prefill for {family}")
            if (not 0 <= row["accepted"] <= row["proposed"] or (row["k"] == 0 and row["proposed"])
                    or row["wall_s"] < row["ttft_s"]
                    or row["ttft_s"] <= 0 or row["n_engine"] > CAP or row["n_engine"] <= 0):
                raise ValueError(f"Invalid timing or draft count for {family}")
            row["equal"] = row["output_sha256"] == base["output_sha256"]
            row["base"] = {"wall_s": base["wall_s"]}

        scores = {}
        for task in TASKS:
            plain, assisted = ([row for row in rows if row["k"] == k and row["task"] == task] for k in MODES)
            if len(plain) != 32 or len(assisted) != 32 or sum(row["proposed"] for row in assisted) == 0:
                raise ValueError(f"Missing task observations or drafts for {family} on {task}")
            scores[task] = {
                "ordinary": summarize(plain),
                "assisted": summarize(assisted),
                "speed_by_pass": [speed([row for row in assisted if row["rep"] == rep]) for rep in PASSES],
                "qwen4_matching_input_hashes": sum(
                    row["prompt_sha256"] == template[key(row)]["prompt_sha256"] for row in plain),
            }
        report[family] = {"tasks": scores, "peak_mib_by_pass": peak_memory(path)}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.results, args.archive), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
