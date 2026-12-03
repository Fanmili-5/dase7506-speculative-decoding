"""Draw the marginal effect of the neural drafter with and without lookup."""
import argparse
import json
import math
from pathlib import Path
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas


def figure(data, path):
    effects = data["contrasts"]
    values = [effects[f"{family}/{fmt}/{compare}"] for family in ("llama","qwen")
              for fmt in ("full","restore") for compare in ("ordinary-to-neural","lookup-to-hybrid")]
    lower = min([1] + [v["ci"][0] for v in values])
    upper = max([1] + [v["ci"][1] for v in values])
    lo = math.floor((lower-.03)*4)/4
    hi = math.ceil((upper+.03)*4)/4
    left, right = 102, 292
    x = lambda ratio: left+(right-left)*(ratio-lo)/(hi-lo)
    fig = Canvas(str(path), pagesize=(300,165), invariant=1)
    dark, blue = HexColor("#303643"), HexColor("#2274A5")
    fig.setFont("Helvetica", 7.3)
    for i in range(round(4*lo),round(4*hi)+1):
        tick=i/4
        fig.setStrokeColor(HexColor("#687582") if tick==1 else HexColor("#e1e5e9"))
        fig.setLineWidth(.95 if tick==1 else .45)
        fig.line(x(tick),24,x(tick),146)
        if hi-lo <= 2.2 or i%2==0:
            fig.setFillColor(dark)
            fig.drawCentredString(x(tick),14,f"{tick:.2f}".rstrip("0").rstrip("."))
    fig.setFont("Helvetica",7.4)
    fig.drawCentredString((left+right)/2,3,"Speedup from adding the neural drafter")
    for i,(family,name) in enumerate((("llama","Llama 8B"),("qwen","Qwen 9B"))):
        for j,(fmt,label) in enumerate((("full","Full"),("restore","Restore"))):
            y=136-62*i-24*j
            fig.setFillColor(dark)
            fig.setFont("Helvetica",8)
            fig.drawRightString(left-6,y-2,name+" / "+label)
            for z,(compare,color) in enumerate((("ordinary-to-neural",blue),("lookup-to-hybrid",dark))):
                a=effects[f"{family}/{fmt}/{compare}"]; low,high=a["ci"]
                h=y+3-6*z
                fig.setStrokeColor(color)
                fig.setFillColor(color)
                fig.setLineWidth(.8)
                fig.line(x(low),h,x(high),h)
                fig.line(x(low),h-1.5,x(low),h+1.5)
                fig.line(x(high),h-1.5,x(high),h+1.5)
                if z:
                    fig.rect(x(a["ratio"])-2,h-2,4,4,stroke=0,fill=1)
                else:
                    fig.circle(x(a["ratio"]),h,2,stroke=0,fill=1)
    fig.setFont("Helvetica",7.2)
    fig.setFillColor(blue); fig.circle(109,157,2,stroke=0,fill=1)
    fig.setFillColor(dark); fig.drawString(115,154.5,"Without lookup")
    fig.rect(187,155,4,4,stroke=0,fill=1); fig.drawString(195,154.5,"With lookup")
    fig.save()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary",type=Path); p.add_argument("output",type=Path)
    args=p.parse_args()
    figure(json.loads(args.summary.read_text()),args.output)
