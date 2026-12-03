"""How much of the delivered, passing development code was a docstring literal?"""
import argparse
import ast
import csv
import hashlib
import statistics
from pathlib import Path
from factorial import entry
from score_repairs import code_block, problem_set, read_rows


def audit(data, earlier):
    tasks=problem_set(data/"humanevalfix.jsonl")
    with (earlier/"repairs.csv").open() as f:
        status={(r["qid"],r["text_sha256"]):r["status"] for r in csv.DictReader(f)}
    ratios=[]
    passed=exact=0
    for r in read_rows(earlier/"answers.jsonl"):
        q,answer=r["qid"],r["text"]
        if status[q,hashlib.sha256(answer.encode()).hexdigest()]!="pass":
            continue
        passed+=1
        code=code_block(answer)
        name=tasks[q]["entry_point"]
        f=entry(ast.parse(code), name)
        doc=ast.get_docstring(f,clean=False)
        if doc is not None:
            ratios.append(len(ast.get_source_segment(code,f.body[0]))/len(code))
            exact+=doc==ast.get_docstring(entry(ast.parse(tasks[q]["prompt"]),name),clean=False)
    return dict(distinct_passing=passed, with_docstring=len(ratios), exact=exact,
                median_literal_character_fraction=statistics.median(ratios))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path); p.add_argument("earlier",type=Path)
    a=p.parse_args(); print(audit(a.data,a.earlier))
