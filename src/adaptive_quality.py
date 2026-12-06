"""Score ability separately from token fidelity in the adaptive decoding runs."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import statistics
import sys

from benchmark import DATA_SHA
from extension import FINAL_NUMBER, load
from score_repairs import code_block, problem_set, read_rows, score


def math_outcome(text, answer):
    matches = FINAL_NUMBER.findall(text)
    if not matches:
        return "missing_final_line"
    return "correct" if Decimal(matches[-1].replace(",", "")) == Decimal(answer) else "incorrect"


def summary_references(data):
    raw = (data / "questions.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != DATA_SHA:
        raise ValueError("unexpected Spec-Bench revision")
    return {row["question_id"]: row["reference"][0] for row in map(json.loads, raw.splitlines())
            if row["category"] == "summarization"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True, nargs="+")
    for name in ("tokenizer", "data", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--score-code", action="store_true",
                        help="use the existing Linux seccomp worker and the official HumanEvalFix tests")
    parser.add_argument("--score-summaries", action="store_true",
                        help="score stemmed ROUGE-L against the pinned Spec-Bench references")
    args = parser.parse_args()
    if args.score_code and sys.platform != "linux":
        parser.error("functional code scoring requires Linux with libseccomp")

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.tokenizer / "tokenizer.json"))
    gold = {r["qid"]: r["gold"] for r in load(args.data, all_examples=True) if r["task"] == "gsm8k"}
    tasks = problem_set(args.data / "humanevalfix.jsonl") if args.score_code else {}
    worker = Path(__file__).with_name("repair_worker.py").read_text() if tasks else None
    references = {}
    if args.score_summaries:
        from rouge_score.rouge_scorer import RougeScorer

        scorer = RougeScorer(["rougeL"], use_stemmer=True)
        references = summary_references(args.data)
    memo, result = {}, {}
    for path in args.rows:
        policy_counts = defaultdict(Counter)
        summary_scores = defaultdict(dict)
        request_outcomes = []
        for row in read_rows(path):
            qid, task, method = row["qid"], row["task"], row["policy"]
            if not (task == "gsm8k" or (task == "humanevalfix" and qid in tasks)
                    or (task == "summarization" and qid in references)):
                continue
            key = task, qid, row["token_sha256"]
            if key not in memo:
                text = tokenizer.decode(row["tokens"], skip_special_tokens=True)
                if task == "gsm8k":
                    memo[key] = math_outcome(text, gold[qid])
                elif task == "summarization":
                    memo[key] = scorer.score(references[qid], text)["rougeL"].fmeasure
                else:
                    memo[key] = score(code_block(text), tasks[qid], worker)
            outcome = memo[key]
            record = {"task": task, "qid": qid, "policy": method, "rep": row["rep"]}
            if task == "summarization":
                summary_scores[method][qid, row["rep"]] = outcome
                record["rougeL_f1"] = outcome
            else:
                policy_counts[task, method][outcome] += 1
                record["outcome"] = outcome
            request_outcomes.append(record)
        result[path.parent.name] = {"counts": {"/".join(key): counts for key, counts in policy_counts.items()},
                                    "request_scores": request_outcomes}
        if summary_scores:
            ordinary = summary_scores.get("ar", {})
            aggregates = {}
            for method, scores in summary_scores.items():
                differences = [value - ordinary[key] for key, value in scores.items() if key in ordinary]
                aggregates[method] = {
                    "runs": len(scores), "mean": statistics.mean(scores.values()),
                    "paired_with_ar": len(differences),
                    "mean_delta_vs_ar": statistics.mean(differences) if differences else None,
                }
            result[path.parent.name]["summary_rougeL"] = aggregates
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
