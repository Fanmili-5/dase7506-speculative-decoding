"""Summarize evidence for repeatable acceleration on unseen Python repair prompts."""
import csv
import json
import statistics
import sys
from pathlib import Path


def report(directory):
    summary=json.loads((directory/"summary.json").read_text())
    rows=list(csv.DictReader((directory/"paired.csv").open()))
    result={}
    lines=[r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{2.7pt}",
           r"\caption{Previously unmeasured Python repair prompts. CI is the paired 95\% prompt-bootstrap interval. Repeatable wins require faster completion in both passes on the same question.}",
           r"\label{tab:holdout}",r"\begin{tabular}{lrrr}\toprule",
           r"Draft & Speed (CI) & Acceptance & Repeatable wins \\ \midrule"]
    all_ids={r["qid"] for r in rows}
    for k,a in summary["overall"].items():
        if k=="0":
            continue
        byq={qid:[r for r in rows if r["qid"]==qid and r["k"]==k] for qid in all_ids}
        wins=sorted(qid for qid,rs in byq.items() if all(float(r["paired_speed"])>1 for r in rs))
        wins_exact=sorted(qid for qid in wins if all(r["equal"]=="True" for r in byq[qid]))
        speeds={qid:sum(float(r["wall_s"])*float(r["paired_speed"]) for r in rs)/sum(float(r["wall_s"]) for r in rs)
                for qid,rs in byq.items()}
        best=max(wins_exact,key=speeds.get) if wins_exact else None
        exact_speeds={qid:speeds[qid] for qid in wins_exact}
        accepts={qid:sum(int(r["accepted"]) for r in rs)/sum(int(r["proposed"]) for r in rs)
                 for qid,rs in byq.items()}
        other=[accepts[q] for q in all_ids if q not in wins_exact]
        result[k]={"faster_in_both":wins,"faster_and_exact_in_both":wins_exact,
                   "fastest_exact_win":best,"fastest_exact_speed":speeds[best] if best else None,
                   "exact_win_speedups":exact_speeds,
                   "speed":a["speed"],"ci":a["ci"],"acceptance":a["acceptance"],"exact":a["exact"],
                   "requests":a["n"],"equal_speed":a["equal_speed"],"individual_wins":a["wins"],
                   "median_acceptance_exact_wins":statistics.median(accepts[q] for q in wins_exact) if wins_exact else None,
                   "median_acceptance_other_questions":statistics.median(other) if other else None}
        lo,hi=a["ci"]
        lines.append(f'{k} & {a["speed"]:.3f} ({lo:.3f}--{hi:.3f}) & {a["acceptance"]*100:.1f}\\% & {len(wins)}/{len(all_ids)} '+r'\\')
    lines.append(r"\bottomrule\end{tabular}\end{table}")
    return result,"\n".join(lines)+"\n"


if __name__=="__main__":
    result,table=report(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(result,indent=2)+"\n")
    Path(sys.argv[3]).write_text(table)
