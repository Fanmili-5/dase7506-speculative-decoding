"""Make the cross-benchmark report table and deduplicated answer-accuracy counts."""
import argparse
import csv
import json
from pathlib import Path


def summarize(analysis):
    s=json.loads((analysis/"summary.json").read_text())
    rows=list(csv.DictReader((analysis/"paired.csv").open()))
    result={}
    tasks={"humanevalfix":"HumanEvalFix", "gsm8k":"GSM8K"}
    lines=[r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{4pt}",
           r"\caption{Independent benchmark results. Each row contains 32 questions measured twice. Exact is the count of greedy outputs matching the paired target-only run.}",
           r"\label{tab:transfer}",r"\begin{tabular}{lrrrr}\toprule",
           r"Task & $K$ & Speed & Accepted & Exact \\ \midrule"]
    for task,title in tasks.items():
        result[task]={}
        for k in ["0","4","8"]:
            a=s["groups"]["task"][task][k]
            result[task][k]={key:a[key] for key in ["speed","ci","equal_speed","acceptance","wins","n","exact","decode_tps"]}
            rr=[r for r in rows if r["task"]==task and r["k"]==k]
            questions=sorted({r["qid"] for r in rr})
            result[task][k]["faster_in_both_passes"]=sum(
                all(float(r["paired_speed"])>1 for r in rr if r["qid"]==qid)
                for qid in questions)
            result[task][k]["faster_and_exact_in_both_passes"]=sum(
                all(float(r["paired_speed"])>1 and r["equal"]=="True" for r in rr if r["qid"]==qid)
                for qid in questions)
            if task=="gsm8k":
                for field in ["parsed_answer","correct_number"]:
                    result[task][k][field+"_per_pass"]=[
                        sum(r[field]=="True" for r in rr if int(r["rep"])==rep) for rep in s["reps"]]
            if k!="0":
                lines.append(f'{title} & {k} & {a["speed"]:.3f} & {100*a["acceptance"]:.1f}\\% & {a["exact"]}/{a["n"]} '+r'\\')
    lines.append(r"\bottomrule\end{tabular}\end{table}")
    return result,"\n".join(lines)+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("analysis",type=Path)
    p.add_argument("table",type=Path)
    p.add_argument("report",type=Path)
    a=p.parse_args()
    stats,table=summarize(a.analysis)
    a.table.write_text(table)
    a.report.write_text(json.dumps(stats,indent=2)+"\n")
