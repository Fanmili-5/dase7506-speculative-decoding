"""Compute the two frozen marker comparisons from the released deliveries."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import statistics
from analyze_factorial import contrast, signflip, by_pass, successful, documented, index, KEY
from benchmark import digest
from score_repairs import read_rows
from source_marker import ARM, POLICY


def analyze(p):
    raw=read_rows(p/"timings.jsonl")
    scores={index(r,KEY):r for r in read_rows(p/"scores.jsonl")}
    extra={index(r,KEY):r for r in read_rows(p/"evalplus-scores.jsonl")} if (p/"evalplus-scores.jsonl").exists() else {}
    if len(raw)!=288 or len(scores)!=288 or (extra and scores.keys()!=extra.keys()):
        raise ValueError("Incomplete study")
    cells=defaultdict(dict)
    for r in raw:
        k=index(r,KEY)
        if (r["text_sha256"]!=scores[k]["text_sha256"] or r["prompt_n"]!=r["input_tokens"]
                or r["cap"]!=512 or r["mode"]!=POLICY[r["family"]] or r["format"] not in ARM or
                abs(r["delivery_s"]-r["wall_s"]-r["post_s"]-r["prep_s"])>1e-8):
            raise ValueError("Unexpected prompt, policy, or timing")
        item=dict(r,**{key:v for key,v in scores[k].items() if key not in r})
        if extra:
            if extra[k]["code_sha256"]!=r["code_sha256"] or extra[k]["original"]!=item["status"]:
                raise ValueError("Expanded test mismatch")
            item.update(expanded=extra[k]["expanded"],compatible=extra[k]["reference_compatible"])
        cells[r["family"],r["format"]][r["qid"],r["rep"]]=item
    qs=sorted((f"Python/{i}" for i in range(164)),key=lambda q:digest(["dase7506-extension-1",q]))[112:136]
    expected={(q,r) for q in qs for r in (0,1)}
    stats,effects,ps={},{},{}
    for f in POLICY:
        for arm in ARM:
            group=cells[f,arm]
            if group.keys()!=expected or any(group[q,0]["prompt_sha256"]!=group[q,1]["prompt_sha256"] for q in qs):
                raise ValueError("Unexpected held-out IDs")
            rows=list(group.values())
            vals=dict(seconds=sum(r["delivery_s"] for r in rows),output_tokens=sum(r["n_engine"] for r in rows),
                      input_tokens=sum(r["input_tokens"] for r in rows),pass_count=by_pass(group,successful),
                      joint=by_pass(group,documented),marker=by_pass(group,lambda r:r["marker_returned"]),
                      raw_has_doc=by_pass(group,lambda r:r["generated_doc"]),doc=by_pass(group,lambda r:r["doc_exact"]),
                      capped=by_pass(group,lambda r:r["stop"]=="limit"),
                      median_cpu_ms=1000*statistics.median(r["prep_s"]+r["post_s"] for r in rows))
            proposals=sum(r["proposed"] for r in rows)
            accepted=sum(r["accepted"] for r in rows)
            vals.update(proposed=proposals, accepted=accepted, acceptance=accepted/proposals if proposals else None)
            if extra:
                vals.update(expanded_pass=by_pass(group,lambda r:r["expanded"]=="pass"),
                            expanded_n=by_pass(group,lambda r:r["expanded"]!="unscored_reference_failure"),
                            comparable_n=by_pass(group,lambda r:r["compatible"]),
                            comparable_pass=by_pass(group,lambda r:r["compatible"] and r["expanded"]=="pass"))
            stats[f+"/"+arm]=vals
        for left,right in (("fullnorm","anchor"),("omit","anchor"),("fullnorm","omit")):
            a,b=cells[f,left],cells[f,right]; key=f+"/"+left+"-to-"+right
            e=contrast(a,b);e.pop("identical_per_pass")
            if left=="fullnorm" and right=="anchor":
                ps[key]=signflip(a,b)
                if extra:
                    e["expanded_lost"]=[[q for q in qs if a[q,i]["expanded"]=="pass" and b[q,i]["expanded"]!="pass"] for i in (0,1)]
                    e["expanded_gained"]=[[q for q in qs if a[q,i]["expanded"]!="pass" and b[q,i]["expanded"]=="pass"] for i in (0,1)]
            effects[key]=e
    prev=0.
    for i,(key,pval) in enumerate(sorted(ps.items(),key=lambda pair:pair[1])):
        prev=max(prev,min(1,pval*(len(ps)-i))); effects[key].update(p=pval,holm_p=prev)
    return dict(cells=stats,contrasts=effects,rows=len(raw),questions=qs)


def table(s,path):
    lines=[r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{3pt}",
           r"\caption{Second holdout (24 new repairs). All arms use the same restorer. "
           r"Seconds and output tokens sum both passes. Original tests score all 24; Plus gives passes/scorable in the first pass.}",
           r"\label{tab:marker}\begin{tabular}{llrrrr}\toprule",
           r"Target & Format & Seconds & Tokens & Tests & Plus \\ \midrule"]
    for f,name in (("llama","Llama"),("qwen","Qwen")):
        for arm,label in (("fullnorm","Full"),("omit","Omit"),("anchor","Marker")):
            z=s["cells"][f+"/"+arm]
            plus=(f"{z['expanded_pass'][0]}/{z['expanded_n'][0]}" if "expanded_pass" in z else "--")
            lines.append(f"{name} & {label} & {z['seconds']:.1f} & {z['output_tokens']:,} & {z['pass_count'][0]} & {plus} "+r"\\")
    lines.append(r"\bottomrule\end{tabular}\end{table}")
    path.write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("archive",type=Path);p.add_argument("--table",type=Path)
    a=p.parse_args();s=analyze(a.archive)
    if a.table:
        table(s,a.table)
    print(json.dumps(s,sort_keys=True,indent=2))
