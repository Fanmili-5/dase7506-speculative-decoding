"""Aggregate paired completed benchmarks, with prompt-stratified bootstrap intervals."""
import argparse
import csv
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path


def read_rows(path):
    rows = []
    for f in sorted(path.glob("r*-k*.jsonl")):
        rows.extend(json.loads(line) for line in f.read_text().splitlines())
    return rows


def save_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def speed(rows):
    return sum(r["base"]["wall_s"] for r in rows)/sum(r["wall_s"] for r in rows)


def bootstrap(rows, draws=3000):
    per_prompt = defaultdict(list)
    groups = defaultdict(list)
    for r in rows:
        per_prompt[r["qid"]].append(r)
    for q, rr in per_prompt.items():
        groups[(rr[0]["task"], rr[0]["band"])].append(q)
    totals = {q: (sum(r["base"]["wall_s"] for r in rr), sum(r["wall_s"] for r in rr))
              for q, rr in per_prompt.items()}
    rand = random.Random(7506)
    stats = []
    for _ in range(draws):
        qs = [q for bucket in groups.values() for q in rand.choices(bucket, k=len(bucket))]
        stats.append(sum(totals[q][0] for q in qs)/sum(totals[q][1] for q in qs))
    stats.sort()
    return [stats[int(draws*.025)], stats[int(draws*.975)]]


def summarize(rows):
    if not rows:
        return {}
    exact = [r for r in rows if r["equal"]]
    props = sum(r["proposed"] for r in rows)
    decoded = sum(r["n_stream"] for r in rows)
    return dict(n=len(rows), prompts=len({r["qid"] for r in rows}), speed=speed(rows),
                ci=bootstrap(rows), exact=len(exact), equal_speed=speed(exact) if exact else None,
                tok=decoded, e2e_tps=decoded/sum(r["wall_s"] for r in rows),
                decode_tps=sum(r["n_stream"]-1 for r in rows)/sum(r["after_first_s"] for r in rows),
                median_ttft_ms=statistics.median(r["ttft_s"]*1000 for r in rows),
                wall_s=sum(r["wall_s"] for r in rows), proposed=props,
                accepted=sum(r["accepted"] for r in rows),
                acceptance=sum(r["accepted"] for r in rows)/props if props else None,
                wins=sum(r["wall_s"] < r["base"]["wall_s"] for r in rows))


def analyze(path, out):
    out.mkdir(exist_ok=True, parents=True)
    rows = read_rows(path)
    if not rows:
        raise ValueError("No per-request JSONL blocks found")
    index = {(r["k"],r["rep"],r["qid"],r["cap"]):r for r in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate condition")
    reps = sorted({r["rep"] for r in rows})
    ks = sorted({r["k"] for r in rows})
    caps = sorted({r["cap"] for r in rows})
    qs = sorted({r["qid"] for r in rows})
    if len(rows) != len(reps)*len(ks)*len(caps)*len(qs):
        raise ValueError("Incomplete factorial design")
    assert ks[0] == 0
    for r in rows:
        b = index[0,r["rep"],r["qid"],r["cap"]]
        assert r["input_tokens"] == b["input_tokens"] and r["prompt_sha256"] == b["prompt_sha256"]
        assert 0 <= r["accepted"] <= r["proposed"] and r["wall_s"] >= r["ttft_s"] > 0
        r["equal"] = b["output_sha256"] == r["output_sha256"]
        # Use a shallow scalar-only baseline copy to avoid self-referential records.
        r["base"] = {"wall_s": b["wall_s"]}
    overall = {k:summarize([r for r in rows if r["k"]==k]) for k in ks}
    if any(overall[k]["proposed"] == 0 for k in ks if k):
        raise ValueError("Speculative mode did not propose tokens")
    groups = {}
    for by in ["cap","task","band"]:
        groups[by] = {str(v):{k:summarize([r for r in rows if r["k"]==k and r[by]==v]) for k in ks}
                      for v in sorted({r[by] for r in rows})}
    per_cap_task = []
    for cap in caps:
        for task in sorted({r["task"] for r in rows}):
            for k in ks:
                s=summarize([r for r in rows if r["cap"]==cap and r["task"]==task and r["k"]==k])
                per_cap_task.append({"cap":cap,"task":task,"k":k,**s})
    save_csv(out/"task_cap.csv", per_cap_task)
    stability={}
    if len(reps) == 2:
        for k in ks:
            stability[k] = sum(index[k,reps[0],q,c]["output_sha256"] ==
                               index[k,reps[1],q,c]["output_sha256"] for q in qs for c in caps)
    mem = defaultdict(list)
    for f in sorted(path.glob("r*-k*.gpu.csv")):
        k = int(f.name.split("-k")[1].split(".")[0])
        data = list(csv.reader(f.open()))
        values=[float(z[1]) for z in data if len(z)==5 and z[1].strip().isdigit()]
        if values:
            mem[k].append(max(values))
    inputs = []
    for task in sorted({r["task"] for r in rows}):
        for band in ["short","long"]+sorted({r["band"] for r in rows}-{"short","long"}):
            rr=[r for r in rows if r["k"]==0 and r["rep"]==reps[0] and r["cap"]==caps[0]
                and r["band"]==band and r["task"]==task]
            if rr:
                ll=[r["input_tokens"] for r in rr]
                inputs.append(dict(task=task,band=band,n=len(ll),minimum=min(ll),
                                   maximum=max(ll),median=statistics.median(ll)))
    report=dict(total=len(rows), total_inputs=len(qs), caps=caps, reps=reps,
                overall=overall, groups=groups, same_across_repeats=stability, peak_mib=mem,
                input_groups=inputs,
                min_prompt_work_ratio=min(r["prompt_n"]/r["input_tokens"] for r in rows),
                max_prompt_work_ratio=max(r["prompt_n"]/r["input_tokens"] for r in rows))
    (out/"summary.json").write_text(json.dumps(report, indent=2)+"\n")
    save_csv(out/"paired.csv", [{k:v for k,v in r.items() if k!="base"} |
                               {"paired_speed":r["base"]["wall_s"]/r["wall_s"]} for r in rows])
    return report


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args=parser.parse_args()
    result=analyze(args.run,args.out)
    for k, stats in result["overall"].items():
        print(k, "speed",round(stats["speed"],3),"exact",stats["exact"],"/",stats["n"])
