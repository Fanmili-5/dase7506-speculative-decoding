"""Render a camera-ready vector plot from the paired timing table."""
import argparse
import json
import math
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor


def figure(summary, destination, diagnostic=None, extension=None):
    groups = [("All Spec-Bench", summary["overall"]),
              ("64-token cap", summary["groups"]["cap"]["64"]),
              ("256-token cap", summary["groups"]["cap"]["256"]),
              ("Translation", summary["groups"]["task"]["translation"]),
              ("Summarization", summary["groups"]["task"]["summarization"])]
    if extension:
        groups.extend([("HumanEvalFix", extension["groups"]["task"]["humanevalfix"]),
                       ("GSM8K", extension["groups"]["task"]["gsm8k"])])
    if diagnostic:
        groups.append(("Copy control", diagnostic["overall"]))
    colors = ["#225d85", "#bf6118", "#297060"]
    ks = ["2", "4", "8"]
    width, height = 306, 177 + 27 * (len(groups)-5)
    fig = Canvas(str(destination), pagesize=(width, height), invariant=1)
    left, right = 83, 293
    vals = [b for _,g in groups for k in ks if k in g for b in g[k]["ci"]]+[1]
    lo, hi = math.floor((min(vals)-.035)*10)/10, math.ceil((max(vals)+.035)*10)/10
    x = lambda v: left+(v-lo)/(hi-lo)*(right-left)
    fig.setFont("Helvetica", 7.5)
    for tick in range(round(10*lo), round(10*hi)+1):
        v=tick/10
        if hi-lo>1.2 and tick%2:
            continue
        fig.setStrokeColor(HexColor("#9ca9af" if tick==10 else "#e4e8e9"))
        fig.setLineWidth(1.05 if tick==10 else .45)
        fig.line(x(v),27,x(v),height-21)
        fig.setFillColor(HexColor("#28363d"))
        fig.drawCentredString(x(v),17,f"{v:.1f}")
    fig.setFillColor(HexColor("#28363d"))
    fig.drawCentredString((left+right)/2,5,"End-to-end speedup relative to target-only decoding")
    for i,(label,g) in enumerate(groups):
        y=height-32-27*i
        if (diagnostic and i == len(groups)-1) or (extension and i==5):
            fig.setStrokeColor(HexColor("#9ca9af"))
            fig.setLineWidth(.5); fig.setDash(2,2)
            fig.line(3,y+13,right,y+13); fig.setDash()
        fig.setFillColor(HexColor("#253840"))
        fig.drawRightString(left-5,y-2,label)
        for j,k in enumerate(ks):
            if k not in g:
                continue
            z=y+5*(1-j); val=g[k]
            fig.setStrokeColor(HexColor(colors[j]))
            fig.setFillColor(HexColor(colors[j]))
            fig.setLineWidth(.9)
            a,b=map(x,val["ci"])
            fig.line(a,z,b,z)
            fig.line(a,z-1.8,a,z+1.8)
            fig.line(b,z-1.8,b,z+1.8)
            fig.circle(x(val["speed"]),z,2.15,fill=1,stroke=0)
    for j,k in enumerate(ks):
        xpos=left+30+56*j
        fig.setFillColor(HexColor(colors[j]))
        fig.circle(xpos,height-9,2.4,fill=1,stroke=0)
        fig.setFillColor(HexColor("#28363d")); fig.drawString(xpos+5,height-11.5,"K = "+k)
    fig.showPage()
    fig.save()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary",type=Path)
    p.add_argument("destination",type=Path)
    p.add_argument("--diagnostic",type=Path)
    p.add_argument("--extension",type=Path)
    a=p.parse_args()
    diagnostic = json.loads(a.diagnostic.read_text()) if a.diagnostic else None
    extension = json.loads(a.extension.read_text()) if a.extension else None
    figure(json.loads(a.summary.read_text()),a.destination,diagnostic,extension)
