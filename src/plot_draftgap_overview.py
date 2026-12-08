"""Draw the DraftGap routing rule, proposals, and packed verifier masks."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle


INK = "#152B3B"
MUTED = "#425D70"
GRID = "#D9E3EB"
TEAL = "#08766C"
BLUE = "#325F9E"
AMBER = "#AE5218"
PURPLE = "#68558B"


def plot(results, output, preview):
    manifest = results / "tree-opttree" / "8b" / "test" / "manifest.json"
    route = json.loads(manifest.read_text())["route"]
    cutoff_low, cutoff_high = route["cutoffs"]
    labels = {"wide": "Early fork", "chain4": "Chain · 4", "chain6": "Chain · 6"}
    warm_actions = [labels[row[0]] for row in route["actions"]]

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "text.color": INK})
    fig = plt.figure(figsize=(7, 2.06), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 504), ylim=(0, 148.32))
    ax.axis("off")

    def text(x, y, label, *, size=7.5, color=INK, weight="normal", align="left"):
        ax.text(x, y, label, fontsize=size, color=color, fontweight=weight,
                ha=align, va="center")

    def line(xs, ys, color=GRID, width=0.85, style="-"):
        ax.plot(xs, ys, color=color, linewidth=width, linestyle=style,
                solid_capstyle="round", zorder=2)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=7.8, color=MUTED, linewidth=0.85))

    def node(x, y, color, marker="o"):
        ax.scatter(x, y, s=21, color=color, edgecolor="white", linewidth=0.55,
                   marker=marker, zorder=4)

    for left, right, tag, title in ((5, 152, "A", "Read the first draft step"),
                                    (172, 324, "B", "Spend the proposal slots"),
                                    (344, 499, "C", "Verify in one target call")):
        line([left, right], [144, 144], TEAL, 1.7)
        text(left, 133, tag, size=8.6, weight="bold", color=TEAL)
        text(left + 16, 133, title, size=8.7, weight="bold")
    for x in (161, 334):
        line([x, x], [9, 136])

    text(5, 113, "Committed prefix", color=MUTED)
    arrow(74, 113, 92, 113)
    text(97, 113, "Qwen3-0.6B", size=7.2, weight="semibold")
    ax.add_patch(Rectangle((5, 77), 147, 24, facecolor="#E8F3F1", edgecolor="none"))
    text(12, 89, "DraftGap", color=TEAL, size=9.4, weight="bold")
    text(142, 89, r"$\Delta=z_{(1)}-z_{(2)}$", size=9.3, align="right")
    text(5, 66, "Frozen lookup · 8B, warm cache", size=7.3, color=MUTED)
    for left, width, action, color in zip((5, 54, 103), (48, 48, 49), warm_actions,
                                          (AMBER, BLUE, BLUE)):
        ax.add_patch(Rectangle((left, 36), width, 17, facecolor=color, linewidth=0))
        text(left + width / 2, 44.5, action, size=6.75, color="white", align="center", weight="bold")
    text(54, 26, f"{cutoff_low:.2f}", align="center", color=MUTED)
    text(103, 26, f"{cutoff_high:.2f}", align="center", color=MUTED)
    text(5, 12, "Smaller margin", size=7.0, color=MUTED)
    text(152, 12, "Larger margin", size=7.0, color=MUTED, align="right")

    text(172, 111, "Six-token chain", weight="bold", color=BLUE)
    text(324, 111, "6 single-row calls", size=7.2, align="right", color=MUTED)
    xs = [179 + i * 23 for i in range(7)]
    line(xs, [88] * len(xs), BLUE, 1.3)
    for slot in xs[1:]:
        node(slot, 88, BLUE)
    node(xs[0], 88, INK, "s")
    line([172, 324], [72, 72])
    text(172, 60, "Early fork", weight="bold", color=AMBER)
    text(324, 60, "1 single + 2 two-row calls", size=7.2, align="right", color=MUTED)
    xs = [179, 228, 269, 310]
    for height, color, style in ((42, BLUE, "-"), (18, AMBER, "--")):
        line(xs, [30, height, height, height], color, 1.3, style)
        for slot in xs[1:]:
            node(slot, height, color)
    node(xs[0], 30, INK, "s")

    text(344, 113, "Root + six proposal rows", weight="semibold")
    text(499, 113, "7 × 7", size=8.1, align="right", weight="bold", color=TEAL)
    masks = ((350, "Chain", (-1, 0, 1, 2, 3, 4, 5)),
             (430, "Early fork", (-1, 0, 1, 2, 0, 4, 5)))
    tile = 7.7
    for left, label, parents in masks:
        text(left + 3.5 * tile, 99, label, align="center", size=7.4, weight="semibold")
        for row in range(7):
            visible = {row}
            parent = parents[row]
            while parent >= 0:
                visible.add(parent)
                parent = parents[parent]
            for col in range(7):
                shade = (TEAL if col == 0 else BLUE if left == 350 or row < 4 else AMBER)
                ax.add_patch(Rectangle((left + col * tile, 89 - (row + 1) * tile), tile, tile,
                                       facecolor=shade if col in visible else "#EDF2F6",
                                       edgecolor="white", linewidth=0.65))
    text(420, 23, "Self and ancestor attention", align="center", size=7.4, color=MUTED)
    text(420, 10, "Commit along the target's path", align="center", size=7.4, weight="semibold")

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
