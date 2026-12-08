"""Score transfer outputs and estimate paired quality differences by prompt."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
from statistics import mean
import string

from adaptive_quality import math_outcome
from adaptive_tree_summary import read_rows
from benchmark import digest
from score_repairs import code_block, score


def normalize_answer(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def squad_scores(prediction, answers):
    predicted = normalize_answer(prediction)
    f1_scores, exact_scores = [], []
    for answer in answers:
        reference = normalize_answer(answer)
        exact_scores.append(float(predicted == reference))
        left, right = predicted.split(), reference.split()
        overlap = sum((Counter(left) & Counter(right)).values())
        f1_scores.append(2 * overlap / (len(left) + len(right)) if left and right else float(left == right))
    return {"f1": max(f1_scores), "exact_match": max(exact_scores)}


def code_scores(candidate, row, worker):
    task = {"task_id": row["qid"], "entry_point": row["entry_point"], "test": row["tests"], "prompt": ""}
    outcome = score(candidate, task, worker)
    return {"unit_tests": float(outcome == "pass")}, outcome


def quality(example, text, scorer, worker):
    task = example["task"]
    if task == "mbpp":
        return code_scores(code_block(text), example, worker)
    if task == "svamp":
        outcome = math_outcome(text, example["gold"])
        return {"exact_number": float(outcome == "correct")}, outcome
    if task == "dialogsum":
        return {"rougeL": mean(scorer.score(ref, text)["rougeL"].fmeasure for ref in example["gold"])}, None
    return squad_scores(text, example["gold"]), None


def paired_scores(records, baselines, draws):
    prompts = defaultdict(lambda: defaultdict(list))
    for cell in records.values():
        for base in baselines:
            for policy, row in cell.items():
                for metric, value in row["scores"].items():
                    prompts[base, policy, row["task"], metric][row["qid"]].append((cell[base]["scores"][metric], value))
    table = {}
    for (base, policy, task, metric), groups in prompts.items():
        pairs = [(mean(x for x, _ in group), mean(y for _, y in group)) for group in groups.values()]
        rng = random.Random(629)
        samples = sorted(mean(y - x for x, y in rng.choices(pairs, k=len(pairs))) for _ in range(draws))
        values = [samples[int((draws - 1) * q)] for q in (0.025, 0.975)]
        table.setdefault(base, {}).setdefault(task, {}).setdefault(metric, {})[policy] = {
            "baseline": mean(x for x, _ in pairs), "score": mean(y for _, y in pairs),
            "difference": mean(y - x for x, y in pairs), "ci95": values, "prompts": len(pairs),
        }
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--native", required=True)
    parser.add_argument("--reference", default="ar", help="Reference policy recorded in the timing matrix")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from rouge_score.rouge_scorer import RougeScorer
    from tokenizers import Tokenizer

    methods, cells = read_rows(args.observations)
    baselines = tuple(dict.fromkeys((args.reference, args.native)))
    if not set(baselines) <= set(methods):
        parser.error("reference and native policies must be present in the timing matrix")
    raw = args.prompts.read_bytes()
    manifest = json.loads((args.observations.parent / "manifest.json").read_text())
    if hashlib.sha256(raw).hexdigest() != manifest["prompts_sha256"]:
        raise ValueError("prompt and scoring data differ from the timing manifest")
    examples = {(row["task"], row["qid"]): row for row in map(json.loads, raw.splitlines())}
    scorer = RougeScorer(["rougeL"], use_stemmer=True)
    worker = Path(__file__).with_name("repair_worker.py").read_text()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    controls = {qid: code_scores(row["canonical"], row, worker)[1]
                for (task, qid), row in examples.items() if task == "mbpp"}
    memo, records = {}, defaultdict(dict)
    for cell in cells:
        for policy, row in cell.items():
            task, qid, rep = row["task"], str(row["qid"]), row["rep"]
            sequence = row["tokens"]
            if digest(sequence) != row["token_sha256"] or len(sequence) != row["n"]:
                raise ValueError(f"corrupt token data: {task}/{qid}/{rep}/{policy}")
            key = task, qid, row["token_sha256"]
            if key not in memo:
                text = tokenizer.decode(sequence, skip_special_tokens=True)
                memo[key] = quality(examples[task, qid], text, scorer, worker)
            scores, label = memo[key]
            records[task, qid, rep][policy] = {"task": task, "qid": qid, "rep": rep, "policy": policy,
                                               "scores": scores, "outcome": label}
    result = {"code_reference_controls": controls, "quality": paired_scores(records, baselines, 4000),
              "request_scores": [row for cell in records.values() for row in cell.values()]}
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
