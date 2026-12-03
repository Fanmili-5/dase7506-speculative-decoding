"""Score archived HumanEvalFix responses against their pinned official Python tests."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import signal
import subprocess
import sys

from benchmark import digest
from extension import SOURCES

COHORTS = ("extension", "code-holdout", "9b-code", "9b-code-confirmation", "llama-code",
           "llama-code-long")
FENCE = re.compile(r"^[ \t]*```(?:python|py)?[ \t]*\r?$", re.I | re.M)
END = re.compile(r"^[ \t]*```[ \t]*\r?$", re.M)
OUTCOMES = ("pass", "no_function", "syntax_error", "failed_test", "runtime_error", "timeout")
FIELDS = ("cohort", "qid", "rep", "k", "cap", "text_sha256", "output_sha256", "status")


def code_block(text):
    opening = FENCE.search(text)
    if opening is None:
        return text
    rest = text[opening.end():].lstrip("\r\n")
    closing = END.search(rest)
    return rest[:closing.start()] if closing else rest


def vocabulary(model):
    from gguf import GGUFReader
    # Both checkpoint families serialize byte-level BPE pieces with this mapping.
    normal = [*range(33, 127), *range(161, 173), *range(174, 256)]
    inverse = {chr(b): b for b in normal}
    inverse.update({chr(256+i): b for i, b in enumerate(b for b in range(256) if b not in normal)})
    tokens = GGUFReader(model).fields["tokenizer.ggml.tokens"].contents()
    return [bytes(inverse[c] for c in t) if all(c in inverse for c in t)
            else t.encode("utf-8") for t in tokens]


def verified_text(row, ids, pieces):
    if row["output_sha256"] != digest(ids) or len(ids) != row["n_engine"]:
        raise ValueError(f"Token record mismatch for {row['qid']}")
    # The engine can include the final EOG ID while suppressing its rendered text.
    for sequence in ([ids, ids[:-1]] if row["stop"] == "eos" else [ids]):
        raw = b"".join(pieces[i] for i in sequence)
        if hashlib.sha256(raw).hexdigest() == row["text_sha256"]:
            return raw.decode("utf-8")
    raise ValueError(f"Could not reproduce the streamed text for {row['qid']}")


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def problem_set(source):
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCES["humanevalfix"]:
        raise ValueError("Unexpected HumanEvalFix source revision")
    return {r["task_id"]: r for r in read_rows(source)}


def score(code, task, worker, *, extended=False):
    payload = json.dumps([code, task["entry_point"], task["test"], task["prompt"]])
    prime = extended and task["task_id"] == "Python/39"
    extended_mode = "evalplus-prime" if prime else "evalplus"
    wall_limit = (80 if prime else 18) if extended else 5
    command = ([sys.executable, "-I", "-c", worker, extended_mode] if extended
               else [sys.executable, "-I", "-S", "-c", worker])
    env = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"} if extended else {}
    try:
        result = subprocess.run(command, input=payload,
                                text=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                env=env, cwd="/", timeout=wall_limit)
    except subprocess.TimeoutExpired:
        return "timeout"
    if result.returncode == -signal.SIGXCPU:
        return "timeout"
    if 20 <= result.returncode < 20+len(OUTCOMES):
        return OUTCOMES[result.returncode-20]
    raise RuntimeError(f"Scoring worker failed for {task['task_id']} ({result.returncode}): {result.stderr[:400]}")


def control_scores(task, worker):
    return {kind: score(task["prompt"] + task[kind], task, worker)
            for kind in ("canonical_solution", "buggy_solution")}


def replay(directory, tasks, worker):
    with (directory / "repairs.csv").open() as handle:
        scores = list(csv.DictReader(handle))
    reference = {}
    for r in scores:
        key = r["qid"], r["text_sha256"]
        if reference.setdefault(key, r["status"]) != r["status"]:
            raise ValueError(f"Inconsistent archived scores for {key}")
    for answer in read_rows(directory / "answers.jsonl"):
        key = answer["qid"], hashlib.sha256(answer["text"].encode()).hexdigest()
        if score(code_block(answer["text"]), tasks[key[0]], worker) != reference.pop(key):
            raise ValueError(f"Could not reproduce the unit-test outcome for {key}")
    if reference:
        raise ValueError("Incomplete answer archive")
    controls = json.loads((directory / "controls.json").read_text())
    if set(controls) != {r["qid"] for r in scores}:
        raise ValueError("Incomplete control coverage")
    for qid, archived in controls.items():
        if control_scores(tasks[qid], worker) != archived:
            raise ValueError(f"Control outcomes changed for {qid}")
    print(f"Verified all {len(scores)} scores and both controls for {len(controls)} problems.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--verify-archive", type=Path, help="Repeat scoring on released answers using CPU only")
    for name in ("runs", "models", "out"):
        p.add_argument("--"+name, type=Path)
    args = p.parse_args()
    tasks = problem_set(args.data / "humanevalfix.jsonl")
    worker = Path(__file__).with_name("repair_worker.py").read_text()
    if args.verify_archive:
        replay(args.verify_archive, tasks, worker)
        return
    if not all((args.runs, args.models, args.out)):
        p.error("pass --runs, --models and --out to score a fresh inference run")
    scores, controls, vocabs, rows = {}, {}, {}, []
    answers = {}
    for cohort in COHORTS:
        model = "Llama-3.1-8B-Instruct" if cohort.startswith("llama-") else (
            "Qwen3.5-9B" if cohort.startswith("9b-") else "Qwen3.5-4B")
        if model not in vocabs:
            vocabs[model] = vocabulary(args.models / (model+"-BF16.gguf"))
        files = sorted((args.runs/cohort).glob("r*-k*.jsonl"))
        if not files:
            raise FileNotFoundError(cohort)
        for path in files:
            private = read_rows(path.with_suffix(".tokens.private"))
            ids = {(r["qid"], r["rep"], r["k"], r["cap"]): r["ids"] for r in private}
            for r in read_rows(path):
                if r["task"] != "humanevalfix":
                    continue
                qid = r["qid"]
                text = verified_text(r, ids[qid, r["rep"], r["k"], r["cap"]], vocabs[model])
                task = tasks[qid]
                if qid not in controls:
                    controls[qid] = control_scores(task, worker)
                    if controls[qid]["canonical_solution"] != "pass":
                        raise RuntimeError(f"Canonical solution failed for {qid}: {controls[qid]}")
                key = (qid, r["text_sha256"])
                if key not in scores:
                    answers[key] = text
                    scores[key] = score(code_block(text), task, worker)
                rows.append({**{k: r[k] for k in FIELDS if k in r},
                             "cohort": cohort, "status": scores[key]})
        print(cohort, len(rows), "verified rows so far", flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "answers.jsonl").open("w") as handle:
        for (qid, _), text in sorted(answers.items()):
            handle.write(json.dumps({"qid": qid, "text": text}, ensure_ascii=True)+"\n")
    with (args.out / "repairs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "controls.json").write_text(json.dumps(controls, indent=2, sort_keys=True)+"\n")


if __name__ == "__main__":
    main()
