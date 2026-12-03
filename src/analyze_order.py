"""Reduce new short-block timings without combining them with the triggering runs."""
import argparse
import json
from pathlib import Path
import random
from benchmark import digest
from factorial import FAMILIES
from score_repairs import read_rows


def analyze(order, primary):
    main = {(r["family"],r["qid"],r["rep"],r["mode"]):r for r in read_rows(primary/"timings.jsonl")
            if r["format"]=="full" and r["mode"] in ("lookup","hybrid")}
    reports = {}
    for family in FAMILIES:
        root=order/family
        selection=json.loads((root/"selection.json").read_text())
        qs=sorted({q for f,q,_,_ in main if f==family},key=lambda q:digest(["dase7506-short-blocks",q]))
        before=[sum(main[family,q,r,"lookup"]["delivery_s"] for q in qs)/
                sum(main[family,q,r,"hybrid"]["delivery_s"] for q in qs) for r in (0,1)]
        if len(qs)!=32 or max(abs(a-b) for a,b in zip(before,selection["pass_ratios"]))>1e-9 or (
                selection["triggered"] != ((before[0]-1)*(before[1]-1)<0)):
            raise ValueError("Unexpected trigger")
        if not selection["triggered"]:
            reports[family]=selection
            continue
        groups={}
        expected_order=[]
        for rep in (0,1):
            for block in (range(4) if not rep else reversed(range(4))):
                jobs=qs[8*block:8*block+8]
                if rep:
                    jobs=jobs[::-1]
                modes=("lookup","hybrid") if (rep+block)%2==0 else ("hybrid","lookup")
                for mode in modes:
                    tag=f"r{rep}-b{block}-{mode}"
                    expected_order.append(tag)
                    rows=read_rows(root/(tag+".jsonl"))
                    if [r["qid"] for r in rows]!=jobs:
                        raise ValueError("Unexpected order or coverage")
                    for r in rows:
                        q=r["qid"]
                        if (r["family"],r["mode"],r["rep"],r["block"],r["format"],r["cap"])!=(
                            family,mode,rep,block,"full",512) or r["prompt_sha256"]!=main[family,q,rep,mode]["prompt_sha256"]:
                            raise ValueError("Unmatched policy or prompt")
                        groups[q,rep,mode]=r
        if [r["tag"] for r in read_rows(root/"commands.jsonl")]!=expected_order:
            raise ValueError("Server block order mismatch")
        times={q:[sum(groups[q,r,m]["delivery_s"] for r in (0,1)) for m in ("lookup","hybrid")] for q in qs}
        def speed(sample):
            a,b=map(sum,zip(*(times[q] for q in sample)))
            return a/b
        rand=random.Random(7506)
        draws=sorted(speed(rand.choices(qs,k=len(qs))) for _ in range(10000))
        matches=[(q,r) for q in qs for r in (0,1)
                 if groups[q,r,"lookup"]["output_sha256"]==groups[q,r,"hybrid"]["output_sha256"]]
        reports[family]=dict(selection, additional_requests=len(groups), ratio=speed(qs), ci=[draws[250],draws[9750]],
             repeat_speed=[sum(groups[q,r,"lookup"]["delivery_s"] for q in qs)/
                           sum(groups[q,r,"hybrid"]["delivery_s"] for q in qs) for r in (0,1)],
             exact_pairs=len(matches),
             speed_identical_tokens=(sum(groups[q,r,"lookup"]["delivery_s"] for q,r in matches)/
                                     sum(groups[q,r,"hybrid"]["delivery_s"] for q,r in matches) if matches else None),
             same_output_as_primary=sum(v["output_sha256"]==main[family,q,r,m]["output_sha256"]
                                        for (q,r,m),v in groups.items()))
    return reports


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("order",type=Path); p.add_argument("primary",type=Path)
    args=p.parse_args()
    print(json.dumps(analyze(args.order,args.primary),indent=2))
