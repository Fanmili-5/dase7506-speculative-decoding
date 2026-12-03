"""One short-block timing replication for any family whose two primary passes disagree in direction."""
import argparse
import json
from pathlib import Path
from benchmark import append, digest, server, WARMUPS
from factorial import command, FAMILIES, measure
from score_repairs import problem_set, read_rows


def trigger(runs):
    values=[]
    for rep in (0,1):
        elapsed=[]
        for mode in ("lookup","hybrid"):
            rows=[r for r in read_rows(runs/f"r{rep}-{mode}.jsonl") if r["format"]=="full"]
            if len(rows)!=32:
                raise ValueError("Incomplete primary contrast")
            elapsed.append(sum(r["delivery_s"] for r in rows))
        values.append(elapsed[0]/elapsed[1])
    return values, (values[0]-1)*(values[1]-1)<0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("server","models","data","runs","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--port",type=int,default=18742)
    a=p.parse_args()
    tasks=problem_set(a.data/"humanevalfix.jsonl")
    qs=sorted(tasks,key=lambda q:digest(["dase7506-extension-1",q]))[80:112]
    qs.sort(key=lambda q:digest(["dase7506-short-blocks",q]))
    root=a.out
    for family,(target,draft,k,template) in FAMILIES.items():
        ratios,needed=trigger(a.runs/family)
        a.out=root/family
        a.out.mkdir(exist_ok=True,parents=True)
        (a.out/"selection.json").write_text(json.dumps(dict(pass_ratios=ratios,triggered=needed))+"\n")
        if not needed:
            continue
        a.target=a.models/(target+"-BF16.gguf")
        a.draft=a.models/(draft+"-BF16.gguf")
        for rep in (0,1):
            for block in (range(4) if rep==0 else reversed(range(4))):
                jobs=qs[8*block:8*block+8]
                if rep:
                    jobs=jobs[::-1]
                modes=("lookup","hybrid") if (rep+block)%2==0 else ("hybrid","lookup")
                for mode in modes:
                    tag=f"r{rep}-b{block}-{mode}"
                    path=a.out/(tag+".jsonl")
                    if path.exists():
                        if [r["qid"] for r in read_rows(path)]!=jobs:
                            raise ValueError(f"Incomplete {tag}; archive this partial block before retrying")
                        continue
                    with server(a,0,tag,spec_args=command(mode,k,a.draft)) as client:
                        for w in WARMUPS:
                            client.complete(client.tokenize(w,template),24,[])
                        for q in jobs:
                            r=measure(client,tasks[q],q,"full",family,mode,rep,template)
                            # The replication endpoint is timing. Only fingerprints are needed for fidelity.
                            r.pop("answer")
                            append(path, dict(r, block=block))
                print(family,rep,block,flush=True)
        (a.out/"DONE").write_text("complete\n")


if __name__=="__main__":
    main()
