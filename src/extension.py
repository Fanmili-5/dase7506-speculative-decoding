"""Cross-benchmark replication on public HumanEvalFix and GSM8K test questions."""
import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import random
import re
from benchmark import WARMUPS, append, chat, digest, server


SOURCES = {
    "humanevalfix": "b1376d72be4bd016a62ad043d9de3846edb8d63edf1222da802a31330c14c3a7",
    "gsm8k": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
}
FINAL_NUMBER = re.compile(r"^\s*Final answer:\s*\$?(-?[\d,]+(?:\.\d+)?)\s*\.?\s*$", re.I | re.M)


def llama_chat(text):
    return ("<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n" + text
            + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")


def load(data_dir, code_holdout=False, code_confirmation=False, *, all_examples=False):
    examples = []
    for task,sha in SOURCES.items():
        if (code_holdout or code_confirmation) and task != "humanevalfix":
            continue
        source=(data_dir/(task+".jsonl")).read_bytes()
        if hashlib.sha256(source).hexdigest()!=sha:
            raise ValueError(f"Unexpected {task} revision")
        rows=[]
        for i,line in enumerate(source.splitlines()):
            row=json.loads(line)
            if task=="gsm8k":
                qid=f"gsm8k:test:{i}"
                text=("Solve this math problem and briefly show the calculation. End with a separate line "
                      "in the form 'Final answer: NUMBER'.\n\n"+row["question"])
                gold=row["answer"].rsplit("####",1)[1].strip().replace(",","")
            else:
                qid=row["task_id"]
                text=("Fix the bug in the following Python function so that it satisfies its docstring. "
                      "Return the complete corrected function, including imports and its docstring, in one "
                      "Python code block.\n\n" + row["prompt"] + row["buggy_solution"])
                gold=None
            rows.append(dict(qid=qid,task=task,band="all",text=text,gold=gold))
        ordered = sorted(rows,key=lambda x:digest(["dase7506-extension-1",x["qid"]]))
        if all_examples:
            examples.extend(ordered)
        elif code_confirmation:
            examples.extend(ordered[56:80])
        else:
            examples.extend(ordered[32:56] if code_holdout else ordered[:32])
    return examples


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ["server","target","draft","data-dir","out"]:
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--port",type=int,default=18742)
    cohort=p.add_mutually_exclusive_group()
    cohort.add_argument("--code-holdout",action="store_true",
                   help="Test draft length 16 on 24 different Python repair prompts.")
    cohort.add_argument("--math-only",action="store_true",
                        help="Compare ordinary decoding and an eight-token draft on the original 32 math questions.")
    cohort.add_argument("--code-confirmation", action="store_true",
                        help="Compare ordinary decoding and a 16-token draft on a new 24-question cohort.")
    cohort.add_argument("--code-length-check", action="store_true",
                        help="Repeat the 24 held-out repairs at a 512-token cap, target alone and K=8.")
    p.add_argument("--chat-template", choices=("qwen", "llama"), default="qwen")
    p.add_argument("--smoke-test", action="store_true",
                   help="Check one prompt per setting in the first pass using a separate output directory.")
    args=p.parse_args()
    template = llama_chat if args.chat_template == "llama" else chat
    rows=load(args.data_dir,args.code_holdout or args.code_length_check,args.code_confirmation)
    cap = 512 if args.code_length_check else 256
    schedule = [[0,8,16],[16,8,0]] if args.code_holdout else [[0,4,8],[8,4,0]]
    if args.math_only:
        rows=[row for row in rows if row["task"]=="gsm8k"]
        schedule=[[0,8],[8,0]]
    if args.code_confirmation:
        schedule = [[0,16],[16,0]]
    if args.code_length_check:
        schedule = [[0,8],[8,0]]
    if args.smoke_test:
        rows = rows[:1]
        schedule = schedule[:1]
    args.out.mkdir(parents=True,exist_ok=True)
    for rep,order in enumerate(schedule):
        for k in order:
            tag=f"r{rep}-k{k}"
            dest=args.out/(tag+".jsonl")
            if dest.exists():
                existing=list(map(json.loads,dest.read_text().splitlines()))
                if len(existing)==len(rows) and all(e["cap"] == cap for e in existing) and {e["qid"] for e in existing}=={r["qid"] for r in rows}:
                    continue
                raise RuntimeError(f"Archive incomplete {tag} before restarting")
            with server(args,k,tag) as client:
                for w in WARMUPS:
                    client.complete(client.tokenize(w, template),24,[])
                prompts={r["qid"]:client.tokenize(r["text"], template) for r in rows}
                jobs=rows.copy()
                random.Random(701+rep).shuffle(jobs)
                for r in jobs:
                    token_ids=prompts[r["qid"]]
                    if len(token_ids)+cap>4096:
                        raise ValueError("Context budget exceeded")
                    content=[]
                    stats,answer=client.complete(token_ids,cap,content)
                    if r["task"]=="gsm8k":
                        matches=FINAL_NUMBER.findall("".join(content))
                        val=Decimal(matches[-1].replace(",","")) if matches else None
                        stats.update(parsed_answer=val is not None,correct_number=val==Decimal(r["gold"]))
                    key={"rep":rep,"k":k,"qid":r["qid"],"cap":cap}
                    append(args.out/(tag+".tokens.private"),{**key,"ids":answer})
                    append(dest,{**key,"task":r["task"],"band":"all","input_tokens":len(token_ids),
                                 "prompt_sha256":digest(token_ids),**stats})
                print(f"{tag} complete ({len(jobs)} requests)",flush=True)
    (args.out/"DONE").write_text("complete\n")


if __name__=="__main__":
    main()
