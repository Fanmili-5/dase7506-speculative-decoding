"""Validate pairing, estimate planned contrasts, and generate paper tables."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import random
import statistics

from benchmark import digest
from factorial import FAMILIES, FORMATS, MODES
from score_repairs import read_rows

CELL = ("family", "format", "mode")
KEY = (*CELL, "qid", "rep")
B = 10000


def index(row, fields):
    return tuple(row[k] for k in fields)


def ci(draws):
    v = sorted(draws)
    return [v[int(.025*len(v))], v[int(.975*len(v))]]


def successful(row):
    return row["status"] == "pass"


def documented(row):
    return successful(row) and row["doc_exact"]


def by_pass(cell, criterion):
    return [sum(criterion(r) for (_, k), r in cell.items() if k == rep) for rep in (0, 1)]


def contrast(a, b):
    qs = sorted({q for q, _ in a})
    totals = [(sum(a[q,rep]["delivery_s"] for rep in (0,1)),
               sum(b[q,rep]["delivery_s"] for rep in (0,1))) for q in qs]
    change = [(sum(successful(b[q,rep])-successful(a[q,rep]) for rep in (0,1)) / 2) for q in qs]
    both = [key for key in a if successful(a[key]) and successful(b[key])]
    rate = lambda v: sum(documented(r) for r in v.values())/sum(r["delivery_s"] for r in v.values())
    rng = random.Random(7506)
    speeds, gains = [], []
    for _ in range(B):
        picks = rng.choices(range(len(qs)), k=len(qs))
        speeds.append(sum(totals[i][0] for i in picks)/sum(totals[i][1] for i in picks))
        gains.append(sum(change[i] for i in picks)/len(qs))
    ta,tb = map(sum,zip(*totals))
    leave_one_out = [(ta-x)/(tb-y) for x,y in totals]
    return dict(ratio=ta/tb, ci=ci(speeds), leave_one_problem_out=[min(leave_one_out),max(leave_one_out)],
                median_problem_ratio=statistics.median(x/y for x,y in totals),
                both_passes_faster=sum(all(b[q,r]["delivery_s"]<a[q,r]["delivery_s"] for r in (0,1)) for q in qs),
                pass_delta=sum(change)/len(qs), pass_delta_ci=ci(gains),
                speed_by_pass=[sum(a[q,r]["delivery_s"] for q in qs)/sum(b[q,r]["delivery_s"] for q in qs)
                               for r in (0,1)],
                speed_both_pass=(sum(a[k]["delivery_s"] for k in both)/sum(b[k]["delivery_s"] for k in both)
                                 if both else None),
                identical_per_pass=[sum(a[q,r]["output_sha256"]==b[q,r]["output_sha256"] for q in qs)
                                    for r in (0,1)],
                pass_gained=[[q for q in qs if successful(b[q,r]) and not successful(a[q,r])] for r in (0,1)],
                pass_lost=[[q for q in qs if successful(a[q,r]) and not successful(b[q,r])] for r in (0,1)],
                documented_fixes_per_s_ratio=rate(b)/rate(a) if rate(a) else None)


def signflip(a, b):
    rng = random.Random(7506)
    ds = [sum(a[q,r]["delivery_s"] - b[q,r]["delivery_s"] for r in (0,1)) for q in sorted({q for q,_ in a})]
    obs = abs(sum(ds))
    hits = 0
    for _ in range(49999):
        trial = abs(sum(d if rng.getrandbits(1) else -d for d in ds))
        hits += trial >= obs-1e-12
    return (hits+1)/50000


def interaction(cells, family, fmt, qs):
    # A paired ratio of ratios compares neural speedup before and after enabling lookup.
    arms = [cells[family, fmt, m] for m in ("ordinary","neural","lookup","hybrid")]
    per_q = [tuple(sum(group[q,r]["delivery_s"] for r in (0,1)) for group in arms) for q in qs]
    def estimate(sample):
        a,b,c,d = map(sum, zip(*sample))
        return (a/b) / (c/d)
    rng = random.Random(7506)
    return {"ratio":estimate(per_q), "ci":ci([estimate(rng.choices(per_q,k=len(qs))) for _ in range(B)])}


def analyze(archive):
    raw = read_rows(archive/"timings.jsonl")
    scores = read_rows(archive/"scores.jsonl")
    score_index = {index(r, KEY):r for r in scores}
    if len(score_index)!=1024 or len(scores)!=len(raw) or len(raw)!=len({index(r,KEY) for r in raw}):
        raise ValueError("Incomplete or duplicate factorial blocks")
    cells = defaultdict(dict)
    for row in raw:
        scale = score_index[index(row,KEY)]
        if (row["text_sha256"] != scale["text_sha256"] or row["prompt_n"]!=row["input_tokens"]
                or row["cap"] != 512 or abs(row["delivery_s"]-row["wall_s"]-row["post_s"])>1e-8
                or not 0<=row["accepted"]<=row["proposed"]):
            raise ValueError("Invalid score or timing")
        cells[index(row,CELL)][row["qid"],row["rep"]] = dict(row, **{k:v for k,v in scale.items() if k not in row})
    qs = sorted({r["qid"] for r in raw})
    expected_ids = sorted((f"Python/{i}" for i in range(164)),
                          key=lambda q:digest(["dase7506-extension-1",q]))[80:112]
    if set(qs) != set(expected_ids):
        raise ValueError("Unexpected held-out question IDs")
    keys = {(q,r) for q in qs for r in (0,1)}
    stats, effects, primary = {}, {}, {}
    for family in FAMILIES:
        for fmt in FORMATS:
            plain = cells[family,fmt,"ordinary"]
            for mode in MODES:
                group = cells[family,fmt,mode]
                if len(qs)!=32 or group.keys()!=keys or any(group[k]["prompt_sha256"] != plain[k]["prompt_sha256"]
                    or group[k]["prompt_sha256"]!=plain[k[0],0]["prompt_sha256"] for k in keys):
                    raise ValueError(f"Unpaired prompts in {family}/{fmt}/{mode}")
                rows = list(group.values())
                prop = sum(r["proposed"] for r in rows)
                if (mode=="ordinary") != (prop==0):
                    raise ValueError(f"Unexpected proposal count for {mode}")
                seconds = sum(r["delivery_s"] for r in rows)
                stats[family,fmt,mode] = dict(seconds=seconds, tokens=sum(r["n_engine"] for r in rows),
                    fn=by_pass(group,successful), joint=by_pass(group,documented),
                    doc=by_pass(group,lambda r:r["doc_exact"]), clean=by_pass(group,lambda r:r["doc_clean"]),
                    raw_fn=by_pass(group,lambda r:r["before_status"]=="pass"),
                    raw_doc=by_pass(group,lambda r:r["before_doc_exact"]),
                    raw_joint=by_pass(group,lambda r:r["before_status"]=="pass" and r["before_doc_exact"]),
                    normalized_joint=by_pass(group,lambda r:r["normalized_status"]=="pass" and r["normalized_doc_exact"]),
                    cap_hits=by_pass(group,lambda r:r["stop"]=="limit"), median_post_ms=1000*statistics.median(r["post_s"] for r in rows),
                    joint_per_s=sum(documented(r) for r in rows)/seconds,
                    acceptance=sum(r["accepted"] for r in rows)/prop if prop else None)
        for fmt in FORMATS:
            for left,right in (("ordinary","neural"),("ordinary","lookup"),("ordinary","hybrid"),
                               ("lookup","hybrid"),("neural","hybrid"),("lookup","neural")):
                key=(family,fmt,left+"-to-"+right)
                a,b=(cells[family,fmt,s] for s in (left,right))
                effects[key]=contrast(a,b)
                matches=[key for key in a if a[key]["output_sha256"]==b[key]["output_sha256"]]
                effects[key]["speed_identical_tokens"]=(sum(a[k]["delivery_s"] for k in matches)/
                                                        sum(b[k]["delivery_s"] for k in matches)
                                                        if matches else None)
                if (fmt,left,right)==("full","lookup","hybrid"):
                    primary[key]=signflip(a,b)
        for mode in MODES:
            key=(family,"format",mode)
            a,b=(cells[family,f,mode] for f in FORMATS)
            effects[key]=contrast(a,b)
            effects[key].pop("identical_per_pass")
            if mode=="hybrid":
                primary[key]=signflip(a,b)
    prev=0
    for i,(key,p) in enumerate(sorted(primary.items(),key=lambda kv:kv[1])):
        prev=max(prev,min(1,p*(len(primary)-i)))
        effects[key].update(p=p,holm_p=prev)
    controls=json.loads((archive/"controls.json").read_text())
    if set(controls) != set(qs):
        raise ValueError("Missing control result")
    expanded = {}
    if (archive/"evalplus-scores.jsonl").exists():
        erows=read_rows(archive/"evalplus-scores.jsonl")
        indexed={index(r,KEY):r for r in erows}
        if indexed.keys()!=score_index.keys() or len(erows)!=len(indexed):
            raise ValueError("Expanded test coverage mismatch")
        for key, group in cells.items():
            vals={}
            for item,r in group.items():
                e=indexed[index(r,KEY)]
                if e["code_sha256"]!=r["code_sha256"] or e["original"]!=r["status"]:
                    raise ValueError("Expanded tests ran on a different program")
                vals[item]=dict(r, expanded=e["expanded"], reference_compatible=e["reference_compatible"])
            expanded["/".join(key)]={
                "pass":by_pass(vals,lambda r:r["expanded"]=="pass"),
                "comparable_n":by_pass(vals,lambda r:r["reference_compatible"]),
                "comparable_pass":by_pass(vals,lambda r:r["reference_compatible"] and r["expanded"]=="pass"),
                "joint":by_pass(vals,lambda r:r["expanded"]=="pass" and r["doc_exact"]),
                "newly_failing":by_pass(vals,lambda r:successful(r) and r["expanded"]!="pass"),
                "newly_passing":by_pass(vals,lambda r:not successful(r) and r["expanded"]=="pass")}
    memory={}
    for family in FAMILIES:
        for mode in MODES:
            per_pass=[]
            for rep in (0,1):
                path=archive/"telemetry"/family/f"r{rep}-{mode}.gpu.csv"
                if path.exists():
                    with path.open() as handle:
                        samples=[int(v[1].strip()) for v in csv.reader(handle)
                                 if len(v)==5 and v[1].strip().isdigit()]
                    if not samples:
                        raise ValueError(f"Empty device telemetry: {path}")
                    per_pass.append(max(samples))
            if per_pass:
                if len(per_pass)!=2:
                    raise ValueError("Incomplete telemetry pair")
                memory[f"{family}/{mode}"]=per_pass
    interactions={f"{f}/{fmt}":interaction(cells,f,fmt,qs) for f in FAMILIES for fmt in FORMATS}
    return {"peak_device_mib_by_pass":memory,"expanded":expanded,"interactions":interactions,"questions":qs, "rows":len(raw), "bootstrap_draws":B,
            "controls":{"canonical_pass":sum(z["canonical_solution"]=="pass" for z in controls.values()),
                        "original_detected":sum(z["buggy_solution"]!="pass" for z in controls.values())},
            "cells":{"/".join(k):v for k,v in stats.items()}, "contrasts":{"/".join(k):v for k,v in effects.items()}}


def tables(report, out):
    labels={"ordinary":"Target only", "neural":"Neural", "lookup":"Lookup", "hybrid":"Lookup + neural"}
    cells, eff = report["cells"],report["contrasts"]
    lines=[r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{3.5pt}",
           r"\caption{All four decoders on the same 32 new repairs. Time sums both passes (64 requests). "
           r"Pass counts give official tests passed in the first pass, out of 32.}",
           r"\label{tab:factorial}\begin{tabular}{lrrrr}\toprule",
           r"& \multicolumn{2}{c}{Delivery time (s)} & \multicolumn{2}{c}{Tests passed} \\",
           r"Decoder & Full & Restore & Full & Restore \\ \midrule"]
    for family,label in (("llama","Llama 1B $\\to$ 8B"),("qwen","Qwen 0.8B $\\to$ 9B")):
        lines.append(r"\multicolumn{5}{l}{"+label+r"} \\")
        for m in ("ordinary","neural","lookup","hybrid"):
            a,b=(cells[f"{family}/{fmt}/{m}"] for fmt in FORMATS)
            lines.append(f"{labels[m]} & {a['seconds']:.1f} & {b['seconds']:.1f} & {a['fn'][0]} & {b['fn'][0]} "+r"\\")
    lines+= [r"\bottomrule\end{tabular}\end{table}"]
    (out/"factorial-table.tex").write_text("\n".join(lines)+"\n")
    lines=[r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{3pt}",
           r"\caption{Four prespecified comparisons. Ratios above one favor adding the indicated component. "
           r"Intervals resample questions. $p_H$ adjusts four two-sided tests by Holm's method.}",
           r"\label{tab:contrasts}\begin{tabular}{llrrr}\toprule",
           r"Target & Addition & Ratio & 95\% interval & $p_H$ \\ \midrule"]
    for family,label in (("llama","Llama"),("qwen","Qwen")):
        for key,action in (("full/lookup-to-hybrid","Neural$^{a}$"),("format/hybrid","Restore$^{b}$")):
            e=eff[family+"/"+key]; lo,hi=e["ci"]; p=e["holm_p"]
            ps=r"$<0.001$" if p<.001 else f"{p:.3f}"
            lines.append(f"{label} & {action} & {e['ratio']:.3f} & {lo:.3f}--{hi:.3f} & {ps} "+r"\\")
    lines += [r"\bottomrule\end{tabular}\\[-1pt]",
              r"\footnotesize $^{a}$Full output, lookup already active. "
              r"$^{b}$Same hybrid decoder.\end{table}"]
    (out/"factorial-contrasts.tex").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--tables",type=Path)
    args=p.parse_args()
    report=analyze(args.archive)
    if args.tables:
        tables(report,args.tables)
    print(json.dumps(report,indent=2,sort_keys=True))
