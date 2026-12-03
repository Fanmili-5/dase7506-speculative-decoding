"""Fresh three-arm evaluation of an explicit source docstring marker."""
import argparse
import ast
from pathlib import Path
import random
import time
from benchmark import append, digest, server, WARMUPS
from factorial import command, entry, FAMILIES, measure, prompts
from score_repairs import problem_set, read_rows

ARM = ("fullnorm","omit","anchor")
MARK = "__ORIGINAL_DOCSTRING__"
POLICY = {"llama":"hybrid","qwen":"lookup"}


def instruction(task, fmt):
    if fmt in ("fullnorm","omit"):
        return prompts(task)["full" if fmt=="fullnorm" else "restore"]
    buggy=task["prompt"]+task["buggy_solution"]
    f=entry(ast.parse(buggy),task["entry_point"])
    doc=ast.get_docstring(f,clean=False)
    if doc is None or MARK in buggy:
        raise ValueError("Expected a source docstring and an unused marker")
    node=f.body[0]
    b=buggy.encode()
    lines=b.splitlines(keepends=True)
    first=sum(map(len,lines[:node.lineno-1]))+node.col_offset
    last=sum(map(len,lines[:node.end_lineno-1]))+node.end_col_offset
    skeleton=(b[:first]+repr(MARK).encode()+b[last:]).decode()
    return ("Fix the bug in the Python function so that it satisfies the specification below. "
            "Return the complete corrected function and imports in one Python code block. Keep the "
            "short docstring marker exactly as written in the code; the client restores its original value.\n\n"
            "Specification:\n"+doc+"\n\nCode:\n"+skeleton)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("server","models","data","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--port",type=int,default=18742)
    a=p.parse_args(); root=a.out
    tasks=problem_set(a.data/"humanevalfix.jsonl")
    ids=sorted(tasks,key=lambda q:digest(["dase7506-extension-1",q]))[112:136]
    paired=[(q,fmt) for q in ids for fmt in ARM]
    random.Random(75062026).shuffle(paired)
    for family,(target,draft,k,template) in FAMILIES.items():
        mode=POLICY[family]
        a.target=a.models/(target+"-BF16.gguf"); a.draft=a.models/(draft+"-BF16.gguf")
        a.out=root/family
        a.out.mkdir(exist_ok=True,parents=True)
        for rep in (0,1):
            jobs=paired if rep==0 else paired[::-1]
            tag=f"r{rep}-{mode}"
            path=a.out/(tag+".jsonl")
            if path.exists():
                if [(r["qid"],r["format"]) for r in read_rows(path)]!=jobs:
                    raise ValueError("Archive incomplete block before retry")
                continue
            with server(a,0,tag,spec_args=command(mode,k,a.draft)) as client:
                for w in WARMUPS:
                    client.complete(client.tokenize(w,template),24,[])
                for q,fmt in jobs:
                    start=time.perf_counter()
                    text=instruction(tasks[q],fmt)
                    elapsed=time.perf_counter()-start
                    r=measure(client,tasks[q],q,fmt,family,mode,rep,template,prepared_text=text,prep_s=elapsed)
                    append(path,dict(r,prep_s=elapsed))
            print("source marker",family,tag,"complete",flush=True)
        (a.out/"DONE").write_text("complete\n")


if __name__=="__main__":
    main()
