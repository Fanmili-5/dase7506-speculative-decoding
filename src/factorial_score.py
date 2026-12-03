"""Archive the factorial traces and replay official test verdicts on Linux/CPU."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil

from factorial import FAMILIES, MODES, deliver, entry
from score_repairs import code_block, control_scores, problem_set, read_rows, score


def dump(path, rows):
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True, separators=(",", ":"))+"\n")


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def docs(code, name):
    try:
        tree = ast.parse(code)
    except (ValueError, SyntaxError):
        return None, None, None
    f = entry(tree, name)
    if f is None:
        return None, None, None
    raw, clean = ast.get_docstring(f, clean=False), ast.get_docstring(f)
    if raw is not None:
        f.body.pop(0)
    return raw, clean, ast.dump(tree)


def evaluate(rows, answers, tasks, worker):
    cache, decoded, originals = {}, {}, {}
    out = []
    for r in rows:
        q = r["qid"]
        task = tasks[q]
        source = task["prompt"] + task["buggy_solution"]
        name = task["entry_point"]
        if q not in originals:
            originals[q] = docs(source, name)
        key = q, r["format"], r["text_sha256"]
        if key not in decoded:
            answer = answers[key[2]]
            if sha(answer) != key[2]:
                raise ValueError("Delivered answer text hash mismatch")
            before = code_block(answer)
            after = deliver(answer, source, name, r["format"])
            normalized = deliver(answer, source, name, "restore")
            check = []
            shapes = []
            for code in (before, after, normalized):
                h = sha(code)
                if (q, h) not in cache:
                    cache[q, h] = score(code, task, worker)
                doc, clean, shape = docs(code, name)
                reference, reference_clean, _ = originals[q]
                check.append((cache[q, h], doc == reference, clean == reference_clean))
                shapes.append(shape)
            if len(set(shapes)) != 1:
                raise ValueError(f"Restoration changed the executable AST on {q}")
            decoded[key] = sha(after), check
        code_hash, (b, a, fixed) = decoded[key]
        if code_hash != r["code_sha256"]:
            raise ValueError("Delivered program differs from timed artifact")
        out.append(dict(r, status=a[0], doc_exact=a[1], doc_clean=a[2],
                        before_status=b[0], before_doc_exact=b[1], before_doc_clean=b[2],
                        normalized_status=fixed[0], normalized_doc_exact=fixed[1]))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--runs", type=Path, help="Create a release from completed benchmark blocks")
    args = p.parse_args()
    tasks = problem_set(args.data/"humanevalfix.jsonl")
    worker = Path(__file__).with_name("repair_worker.py").read_text()
    archive = args.archive
    rows, answers = [], {}
    if args.runs:
        for family in FAMILIES:
            root = args.runs/family
            if not (root/"DONE").exists():
                raise RuntimeError(f"Incomplete family: {family}")
            for rep in (0, 1):
                for mode in MODES:
                    block = read_rows(root/f"r{rep}-{mode}.jsonl")
                    if len(block) != 64:
                        raise ValueError("Incomplete block")
                    for r in block:
                        text = r.pop("answer")
                        if sha(text) != r["text_sha256"]:
                            raise ValueError("Unexpected streamed answer text")
                        answers[r["text_sha256"]] = text
                        rows.append(r)
    else:
        rows = read_rows(archive/"timings.jsonl")
        answers = {r["sha256"]: r["text"] for r in read_rows(archive/"answers.jsonl")}
    verdicts = evaluate(rows, answers, tasks, worker)
    controls = {q: control_scores(tasks[q], worker) for q in sorted({r["qid"] for r in rows})}
    fields = ["family","rep","mode","format","qid","text_sha256","status","doc_exact","doc_clean",
              "before_status","before_doc_exact","before_doc_clean","normalized_status","normalized_doc_exact"]
    scores = [{k: r[k] for k in fields} for r in verdicts]
    if args.runs:
        archive.mkdir(exist_ok=True, parents=True)
        for family in FAMILIES:
            source = args.runs/family
            dest = archive/"telemetry"/family
            dest.mkdir(parents=True,exist_ok=True)
            for pth in [source/"commands.jsonl", *sorted(source.glob("r*-*.gpu.csv"))]:
                shutil.copyfile(pth, dest/pth.name)
        dump(archive/"timings.jsonl", rows)
        dump(archive/"scores.jsonl", scores)
        dump(archive/"answers.jsonl", [dict(sha256=h, text=text) for h,text in sorted(answers.items())])
        (archive/"controls.json").write_text(json.dumps(controls, indent=2, sort_keys=True)+"\n")
    elif scores != read_rows(archive/"scores.jsonl") or controls != json.loads((archive/"controls.json").read_text()):
        raise ValueError("Replay changed at least one verdict")
    print(len(scores), "scored deliveries;", len(answers), "distinct responses;", len(controls), "control pairs")


if __name__ == "__main__":
    main()
