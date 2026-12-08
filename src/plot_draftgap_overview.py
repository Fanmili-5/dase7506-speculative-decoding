"""Draw the DraftGap routing rule, proposals, and packed verifier masks."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, Rectangle


INK = "#152B3B"
MUTED = "#425D70"
GRID = "#D9E3EB"
TEAL = "#08766C"
BLUE = "#325F9E"
AMBER = "#AE5218"
PURPLE = "#68558B"


def paper_font():
    installed = {font.name for font in font_manager.fontManager.ttflist}
    return next((name for name in ("Times New Roman", "TeX Gyre Termes") if name in installed),
                "DejaVu Serif")


def plot(results, output, preview):
    manifest = results / "tree-opttree" / "8b" / "test" / "manifest.json"
    route = json.loads(manifest.read_text())["route"]
    cutoff_low, cutoff_high = route["cutoffs"]
    labels = {"wide": "Early fork", "chain4": "Chain · 4", "chain6": "Chain · 6"}
    warm_actions = [labels[row[0]] for row in route["actions"]]

    plt.rcParams.update({"font.family": paper_font(), "mathtext.fontset": "stix",
                         "pdf.fonttype": 42, "text.color": INK})
    fig = plt.figure(figsize=(7.10, 1.98), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 504), ylim=(0, 148.32))
    ax.axis("off")

    def text(x, y, label, *, size=8.0, color=INK, weight="normal", align="left", rotation=0):
        ax.text(x, y, label, fontsize=size, color=color, fontweight=weight,
                ha=align, va="center", rotation=rotation)

    def line(xs, ys, color=GRID, width=0.85, style="-"):
        ax.plot(xs, ys, color=color, linewidth=width, linestyle=style,
                solid_capstyle="round", zorder=2)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=7.8, color=MUTED, linewidth=0.85))

    def node(x, y, color, marker="o"):
        ax.scatter(x, y, s=21, color=color, edgecolor="white", linewidth=0.55,
                   marker=marker, zorder=4)

    for center, title in ((78, "(a) First-step routing"),
                          (248, "(b) Draft proposal paths"),
                          (421, "(c) Packed verifier masks")):
        text(center, 138, title, size=8.8, weight="bold", align="center")

    text(5, 114, "Committed prefix", color=MUTED)
    arrow(69, 114, 89, 114)
    text(95, 114, "Qwen3-0.6B", weight="semibold")
    text(78, 91, r"First-step margin $\Delta=z_{(1)}-z_{(2)}$", size=8.7, align="center")
    text(5, 67, "8B lookup, warm cache", color=MUTED)
    for left, width, action, color in zip((5, 54, 103), (48, 48, 49), warm_actions,
                                          (AMBER, BLUE, BLUE)):
        fill = "#FBF1E8" if color == AMBER else "#EEF3F9"
        ax.add_patch(Rectangle((left + 0.45, 36), width - 0.9, 17, facecolor=fill,
                               edgecolor=color, linewidth=0.55))
        text(left + width / 2, 44.5, action, color=INK, align="center")
    text(54, 26, f"{cutoff_low:.2f}", align="center", color=MUTED)
    text(103, 26, f"{cutoff_high:.2f}", align="center", color=MUTED)
    text(5, 12, "Smaller margin", color=MUTED)
    text(152, 12, "Larger margin", color=MUTED, align="right")

    text(172, 111, "Six-token chain", weight="bold", color=BLUE)
    text(324, 111, "6 single-row calls", align="right", color=MUTED)
    xs = [179 + i * 23 for i in range(7)]
    line(xs, [88] * len(xs), BLUE, 1.3)
    for slot in xs[1:]:
        node(slot, 88, BLUE)
    node(xs[0], 88, INK, "s")
    line([172, 324], [72, 72])
    text(172, 60, "Early fork", weight="bold", color=AMBER)
    text(324, 60, "1 single + 2 two-row calls", align="right", color=MUTED)
    xs = [179, 228, 269, 310]
    for height, color, style in ((42, BLUE, "-"), (18, AMBER, "--")):
        line(xs, [30, height, height, height], color, 1.3, style)
        for slot in xs[1:]:
            node(slot, height, color)
    node(xs[0], 30, INK, "s")

    text(421, 114, "Root + six proposal rows (7 × 7)", align="center")
    masks = ((354, "Chain", (-1, 0, 1, 2, 3, 4, 5)),
             (434, "Early fork", (-1, 0, 1, 2, 0, 4, 5)))
    tile = 7.7
    for left, label, parents in masks:
        text(left + 3.5 * tile, 99, label, align="center", weight="semibold")
        for row in range(7):
            visible = {row}
            parent = parents[row]
            while parent >= 0:
                visible.add(parent)
                parent = parents[parent]
            for col in range(7):
                shade = (TEAL if col == 0 else BLUE if label == "Chain" or row < 4 else AMBER)
                ax.add_patch(Rectangle((left + col * tile, 89 - (row + 1) * tile), tile, tile,
                                       facecolor=shade if col in visible else "#EDF2F6",
                                       edgecolor="white", linewidth=0.65))
    text(346, 61, "Query row", align="center", rotation=90, color=MUTED)
    text(421, 24, "Key row", align="center", color=MUTED)
    text(421, 11, "Colored cells permit attention", align="center", color=MUTED)

    fig.savefig(output, metadata={"Title": "DraftGap: first-step routing and packed verification"})
    if preview is not None:
        fig.savefig(preview, dpi=250)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    plot(args.results, args.out, args.preview)


if __name__ == "__main__":
    main()
