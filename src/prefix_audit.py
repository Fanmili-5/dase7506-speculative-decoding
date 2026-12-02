"""Find the first differing emitted token without releasing generated text."""
import csv
import json
import sys
from pathlib import Path


def edit_distance(a, b):
    if a == b:
        return 0
    previous = list(range(len(b)+1))
    for i, token in enumerate(a, start=1):
        current = [i]
        for j, other in enumerate(b, start=1):
            current.append(min(current[-1]+1, previous[j]+1, previous[j-1]+(token != other)))
        previous = current
    return previous[-1]


def main(folder, output):
    runs = {}
    for path in sorted(folder.glob("r*-k*.tokens.private")):
        for line in path.read_text().splitlines():
            r=json.loads(line)
            runs[r["k"],r["rep"],r["qid"],r["cap"]]=r["ids"]
    if not runs:
        raise ValueError("No local token sequences found")
    with output.open("w",newline="") as f:
        writer=csv.writer(f, lineterminator="\n")
        writer.writerow(["k","rep","qid","cap","baseline_ids","assisted_ids","common_prefix","exact",
                         "token_edit_distance","token_edit_similarity"])
        for (k,rep,qid,cap),tokens in sorted(runs.items()):
            if k==0:
                continue
            baseline=runs[0,rep,qid,cap]
            prefix=next((i for i,(x,y) in enumerate(zip(baseline,tokens)) if x!=y),
                        min(len(baseline),len(tokens)))
            edits = edit_distance(baseline, tokens)
            writer.writerow([k,rep,qid,cap,len(baseline),len(tokens),prefix,int(tokens==baseline),
                             edits,1-edits/max(1,len(baseline),len(tokens))])


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
