"""Run the official HumanEval+ OriginFmt tests on the same held-out delivered programs."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

from factorial import deliver
from factorial_score import dump, sha
from score_repairs import problem_set, read_rows, score

SHA = "daa7661c8189924068069b0872a440b491edb60f8bdf431d5957adc88d18bae5"


def run(archive, dataset, bundle):
    if hashlib.sha256(bundle.read_bytes()).hexdigest() != SHA:
        raise ValueError("Expected HumanEvalPlus-OriginFmt v0.1.10 at its pinned checksum")
    tasks = problem_set(dataset/"humanevalfix.jsonl")
    plus = {r["task_id"].replace("HumanEval/", "Python/"): r for r in
            map(json.loads, gzip.open(bundle, "rt", encoding="utf8"))}
    raw = read_rows(archive/"timings.jsonl")
    answers = {r["sha256"]: r["text"] for r in read_rows(archive/"answers.jsonl")}
    local = {(r["family"],r["format"],r["mode"],r["rep"],r["qid"]):r for r in read_rows(archive/"scores.jsonl")}
    worker = Path(__file__).with_name("repair_worker.py").read_text()
    cache, controls, records = {}, {}, []
    for r in raw:
        q, mode, fmt = r["qid"], r["mode"], r["format"]
        source = tasks[q]
        strong = plus[q]
        name = source["entry_point"]
        if strong["entry_point"] != name:
            raise ValueError(f"Entry point mismatch on {q}")
        task = dict(source, test=strong["test"]+"\ncheck("+name+")\n")
        if q not in controls:
            controls[q] = {k: score(source["prompt"]+source[k],task,worker,extended=True)
                           for k in ("canonical_solution","buggy_solution")}
            official = dict(task, prompt=strong["prompt"])
            controls[q]["evalplus_canonical"] = score(strong["prompt"] + strong["canonical_solution"],
                                                      official,worker,extended=True)
            # The released v0.1.10 OriginFmt find_zero test attempts to unpack a scalar root.
            # Keep these rows with an explicit abstention; never assign a model failure here.
            malformed_root_check = (name == "find_zero" and q == "Python/32"
                                    and "_poly(*candidate(*inp), inp)" in strong["test"]
                                    and controls[q]["evalplus_canonical"] == "runtime_error")
            if controls[q]["evalplus_canonical"] != "pass" and not malformed_root_check:
                raise ValueError(f"Expanded-suite reference failed for {q}: {controls[q]}")
        h = r["code_sha256"]
        if (q,h) not in cache:
            answer = answers[r["text_sha256"]]
            code = deliver(answer, source["prompt"]+source["buggy_solution"], name, fmt)
            if sha(code) != h:
                raise ValueError("Code hash mismatch")
            cache[q,h] = (score(code, task, worker, extended=True)
                          if controls[q]["evalplus_canonical"] == "pass" else "unscored_reference_failure")
        key = r["family"], fmt, mode, r["rep"], q
        records.append({**{k:r[k] for k in ("family","format","mode","rep","qid","code_sha256")},
                        "original": local[key]["status"], "expanded": cache[q,h],
                        "reference_compatible": controls[q]["canonical_solution"] == "pass"})
    return records, controls


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("archive","data","bundle"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    rows, ctrl=run(a.archive,a.data,a.bundle)
    scores_path=a.archive/"evalplus-scores.jsonl"
    control_path=a.archive/"evalplus-controls.json"
    if a.verify:
        stored=read_rows(scores_path)
        stored_ctrl=json.loads(control_path.read_text())
        if stored!=rows or stored_ctrl!=ctrl:
            changed=[(a["qid"],a["family"],a["format"],a["expanded"],b["expanded"])
                     for a,b in zip(stored,rows) if a!=b]
            changed_controls={q:(stored_ctrl.get(q),v) for q,v in ctrl.items() if stored_ctrl.get(q)!=v}
            raise ValueError(f"Expanded-test replay mismatch: {len(stored)}/{len(rows)} rows; "
                             f"{changed[:12]}; controls {changed_controls}")
    else:
        dump(scores_path,rows)
        control_path.write_text(json.dumps(ctrl,indent=2,sort_keys=True)+"\n")
    print(len(rows),"expanded-test scores;",len(ctrl),"pairs of controls")
