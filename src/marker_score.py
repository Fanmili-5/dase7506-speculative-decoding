"""Grade source-marker deliveries, or verify their published scores on CPU."""
import argparse
import json
from pathlib import Path
import shutil
from factorial_score import evaluate, dump, docs, sha
from score_repairs import code_block, control_scores, problem_set, read_rows
from source_marker import MARK, POLICY


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True,type=Path)
    p.add_argument("--archive",required=True,type=Path)
    p.add_argument("--runs",type=Path)
    a=p.parse_args(); d=a.archive
    tasks=problem_set(a.data/"humanevalfix.jsonl")
    worker=Path(__file__).with_name("repair_worker.py").read_text()
    if a.runs:
        raw=[]; answers={}
        for f,mode in POLICY.items():
            source=a.runs/f
            if not (source/"DONE").is_file():
                raise ValueError(f"Incomplete marker run for {f}")
            for rep in (0,1):
                block=read_rows(source/f"r{rep}-{mode}.jsonl")
                if len(block)!=72:
                    raise ValueError("Unexpected block length")
                for r in block:
                    answer=r.pop("answer")
                    if sha(answer)!=r["text_sha256"]:
                        raise ValueError("Answer hash mismatch")
                    answers[r["text_sha256"]]=answer
                    raw.append(r)
            where=d/"telemetry"/f
            where.mkdir(parents=True,exist_ok=True)
            for file in [source/"commands.jsonl",*sorted(source.glob("r*-*.gpu.csv"))]:
                shutil.copyfile(file,where/file.name)
    else:
        raw=read_rows(d/"timings.jsonl")
        answers={r["sha256"]:r["text"] for r in read_rows(d/"answers.jsonl")}
    checked=evaluate(raw,answers,tasks,worker)
    fields=("family","format","mode","qid","rep","text_sha256","status","doc_exact","doc_clean",
            "before_status","before_doc_exact","before_doc_clean")
    scores=[]
    for r in checked:
        code=code_block(answers[r["text_sha256"]])
        original_doc=docs(code,tasks[r["qid"]]["entry_point"])[0]
        scores.append(dict({k:r[k] for k in fields},marker_returned=original_doc==MARK,
                           generated_doc=original_doc is not None))
    controls={q:control_scores(tasks[q],worker) for q in sorted({r["qid"] for r in raw})}
    if a.runs:
        dump(d/"timings.jsonl",raw); dump(d/"scores.jsonl",scores)
        dump(d/"answers.jsonl",[dict(sha256=h,text=v) for h,v in sorted(answers.items())])
        (d/"controls.json").write_text(json.dumps(controls,indent=2,sort_keys=True)+"\n")
    elif scores!=read_rows(d/"scores.jsonl") or controls!=json.loads((d/"controls.json").read_text()):
        raise ValueError("Marker study score replay mismatch")
    print(len(raw),"marker-study deliveries;",len(answers),"distinct responses;",len(controls),"control pairs")


if __name__=="__main__":
    main()
