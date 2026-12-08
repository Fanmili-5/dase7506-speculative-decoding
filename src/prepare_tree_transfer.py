"""Prepare frozen, dataset-disjoint request cohorts for the packed-tree study."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


SOURCES = {
    "mbpp.json": ("https://raw.githubusercontent.com/google-research/google-research/"
                  "f82046ba5aabbbb427dbfd38a254d26bff08b533/mbpp/sanitized-mbpp.json",
                  "ca95deaa9a01ef0a6f439f88bcf0dd3db3563d22f22aad6cae04ebb9a8d8c8e9"),
    "svamp.json": ("https://raw.githubusercontent.com/arkilpatel/SVAMP/"
                   "7827fb803c3f6b017086f75024515b15bf31900f/SVAMP.json",
                   "5be77703a6d891ae476d7c082787ad361392aa02453b132516cdd5f4e7934e3e"),
    "dialogsum.jsonl": ("https://raw.githubusercontent.com/cylnlp/dialogsum/"
                        "514112e9668ef16bc6997545f59c7b86e9ef5994/DialogSum_Data/dialogsum.test.jsonl",
                        "6de36eca7e7b9b10975fd5ea3f47391df172d8b3c15d03d84d763cbaab015fda"),
    "squad.json": ("https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/"
                   "240e165ab706d95bd4323653bb92421f446208cf/dataset/dev-v1.1.json",
                   "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9"),
}

SEED = "dase7506-transfer-v1"
N_CALIBRATION = 4
N_TEST = 50


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_source(root, name):
    source = root / name
    url, expected = SOURCES[name]
    if source.exists():
        raw = source.read_bytes()
    else:
        with urlopen(url, timeout=45) as response:
            raw = response.read()
        if sha(raw) == expected:
            source.write_bytes(raw)
    if sha(raw) != expected:
        raise ValueError(f"source content has changed: {name}")
    return raw


def example(task, qid, text, **scoring):
    return {"task": task, "qid": str(qid), "text": text, **scoring}


def matrix(root):
    mbpp = json.loads(read_source(root, "mbpp.json"))
    for row in mbpp:
        if 11 <= row["task_id"] <= 510:
            entry = next(node.name for node in ast.parse(row["code"]).body if isinstance(node, ast.FunctionDef))
            prompt = (f"{row['prompt']}\nThe required function name is {entry}.\n"
                      f"Example behavior: {row['test_list'][0]}\nReturn only Python code.")
            yield example("mbpp", row["task_id"], prompt, entry_point=entry,
                          tests="\n".join([*row["test_imports"], *row["test_list"]]), canonical=row["code"])
    for row in json.loads(read_source(root, "svamp.json")):
        prompt = (f"{row['Body']}\n{row['Question']}\nGive a brief solution. End with a separate line "
                  "in the format Final answer: NUMBER.")
        yield example("svamp", row["ID"], prompt, gold=str(row["Answer"]))
    for row in map(json.loads, read_source(root, "dialogsum.jsonl").splitlines()):
        prompt = f"Summarize the following dialogue in one or two sentences.\n\n{row['dialogue']}"
        yield example("dialogsum", row["fname"], prompt, gold=[row[f"summary{i}"] for i in range(1, 4)])
    for article in json.loads(read_source(root, "squad.json"))["data"]:
        for paragraph in article["paragraphs"]:
            context = paragraph["context"]
            # One question per paragraph avoids replicating the same input passage.
            row = min(paragraph["qas"], key=lambda q: rank("squad-question", q["id"]))
            prompt = (f"Passage:\n{context}\n\nQuestion: {row['question']}\n"
                      "Answer with only the shortest span from the passage that answers the question.")
            yield example("squad", row["id"], prompt, gold=[answer["text"] for answer in row["answers"]])


def rank(task, qid):
    return sha(f"{SEED}\0{task}\0{qid}".encode())


def render(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test-offset", type=int, default=0, help="Skip this many ranked test examples per task")
    parser.add_argument("--test-per-task", type=int, default=N_TEST)
    args = parser.parse_args()
    if args.test_offset < 0 or args.test_per_task < 1:
        parser.error("test offset must be nonnegative and test size must be positive")
    args.sources.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    groups = {task: [] for task in ("mbpp", "svamp", "dialogsum", "squad")}
    for row in matrix(args.sources):
        groups[row["task"]].append(row)
    cohorts = {"calibration": [], "test": []}
    start = N_CALIBRATION + args.test_offset
    end = start + args.test_per_task
    for task, rows in groups.items():
        rows.sort(key=lambda row: rank(task, row["qid"]))
        if len({row["qid"] for row in rows}) != len(rows) or len(rows) < end:
            raise ValueError(f"invalid candidate set for {task}")
        cohorts["calibration"].extend(rows[:N_CALIBRATION])
        cohorts["test"].extend(rows[start:end])
    manifest = {"seed": SEED, "sources": SOURCES, "eligible": {task: len(rows) for task, rows in groups.items()}}
    if args.test_offset or args.test_per_task != N_TEST:
        manifest["test_window"] = {"offset": args.test_offset, "per_task": args.test_per_task}
    for split, rows in cohorts.items():
        inputs = render(rows)
        (args.out / f"{split}.jsonl").write_bytes(inputs)
        manifest[split] = {"sha256": sha(inputs), "requests": len(rows),
                           "selected": [f"{row['task']}::{row['qid']}" for row in rows]}
    (args.out / "cohorts.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
