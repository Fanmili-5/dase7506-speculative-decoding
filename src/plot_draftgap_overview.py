"""Draw two DraftGap rounds and the measured costs behind the routing rule."""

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


def draw_mask(ax, left, center, parents):
    tile = 5.0
    top = center + 3.5 * tile
    for row in range(7):
        visible = {row}
        parent = parents[row]
        while parent >= 0:
            visible.add(parent)
            parent = parents[parent]
        for col in range(7):
            color = TEAL if col == 0 else MUTED
            ax.add_patch(Rectangle((left + col * tile, top - (row + 1) * tile), tile, tile,
                                   facecolor=color if col in visible else "#EAF0F3",
                                   edgecolor="white", linewidth=0.45))


def plot(results, output, preview):
    manifest = results / "tree-opttree" / "8b" / "test" / "manifest.json"
    route = json.loads(manifest.read_text())["route"]
    cutoff_low, cutoff_high = route["cutoffs"]
    if [row[0] for row in route["actions"]] != ["wide", "chain4", "chain6"]:
        raise ValueError("unexpected action sequence for the 8B warm-cache panel")
    low, _, high = (row[0]["cost_ms_token"] for row in route["cells"])

    plt.rcParams.update({"font.family": paper_font(), "mathtext.fontset": "stix",
                         "pdf.fonttype": 42, "text.color": INK})
    fig = plt.figure(figsize=(7.10, 2.29), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 510), ylim=(0, 164))
    ax.axis("off")

    def text(x, y, label, *, size=8, color=INK, weight="normal", align="left"):
        ax.text(x, y, label, fontsize=size, color=color, fontweight=weight,
                ha=align, va="center")

    def line(xs, ys, color=GRID, width=0.75, style="-"):
        ax.plot(xs, ys, color=color, linewidth=width, linestyle=style,
                solid_capstyle="round", zorder=2)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=7.8, color=MUTED, linewidth=0.85))

    def node(x, y, color, marker="o", size=26):
        ax.scatter(x, y, s=size, color=color, edgecolor="white", linewidth=0.55,
                   marker=marker, zorder=4)

    for x, label in ((6, "First draft prediction"), (134, "DraftGap selects a shape"),
                     (296, "Target verification"), (389, "Calibration cost (8B)")):
        text(x, 151, label, size=9, weight="bold")
    line((6, 504), (141, 141), "#8B9EAB", 0.8)
    line((6, 504), (82, 82), GRID, 0.65)

    # Both lanes reuse the same first forward for the margin and first proposals.
    for y, inequality, second_width, color in (
        (108, rf"Small margin $\Delta < {cutoff_low:.2f}$", 53, AMBER),
        (51, rf"Large margin $\Delta \geq {cutoff_high:.2f}$", 28, BLUE),
    ):
        text(6, y + 18, inequality, color=color, weight="bold")
        for offset, rank, width in ((4, 1, 64), (-8, 2, second_width)):
            text(9, y + offset, rf"$z_{{({rank})}}$", color=MUTED)
            ax.add_patch(Rectangle((31, y + offset - 3.1), width, 6.2,
                                   facecolor=color if rank == 1 else "#BCC9D3", linewidth=0))
        arrow(103, y - 2, 123, y - 2)
    text(6, 12, r"$\Delta=z_{(1)}-z_{(2)}$ (schematic logits)", size=7.7, color=MUTED)

    draft_x = (153, 176, 199, 222, 245, 268)
    for index, x in enumerate(draft_x, 1):
        line((x, x), (25, 116), "#E4EBF0", 0.65, (0, (2, 2)))
        text(x, 23, str(index), color=MUTED, align="center")
    text(211, 10, "Draft forward index", color=MUTED, align="center")

    text(134, 126, "Early fork", color=AMBER, weight="bold")
    text(276, 126, "1 single-row + 2 two-row", align="right", color=MUTED, size=7.7)
    for y, color, style in ((111, BLUE, "-"), (97, AMBER, "--")):
        line((133, *draft_x[:3]), (104, y, y, y), color, 1.18, style)
        for x in draft_x[:3]:
            node(x, y, color, "s" if color == AMBER else "o")
    node(133, 104, INK, "s", 23)
    arrow(219, 104, 290, 104)

    text(134, 69, "Six-token chain", color=BLUE, weight="bold")
    text(276, 69, "6 single-row forwards", align="right", color=MUTED, size=7.7)
    line((133, *draft_x), (48,) * 7, BLUE, 1.18)
    node(133, 48, INK, "s", 23)
    for x in draft_x:
        node(x, 48, BLUE)
    arrow(276, 48, 290, 48)

    for center, parents in ((104, (-1, 0, 1, 2, 0, 4, 5)), (48, (-1, 0, 1, 2, 3, 4, 5))):
        draw_mask(ax, 300, center, parents)
        text(341, center + 5, "7 packed", size=7.8)
        text(341, center - 6, "rows", size=7.8)
    text(329, 12, "One target call per case", align="center", size=7.7, color=MUTED)

    def cost_x(value):
        return 387 + (value - 14) * 5.52

    axis_end = cost_x(34.8)
    for tick in (15, 20, 25, 30):
        x = cost_x(tick)
        line((x, x), (26, 121), "#E4EBF0", 0.65)
        text(x, 20, str(tick), color=MUTED, align="center")
    line((cost_x(14), axis_end), (26, 26), "#8B9EAB", 0.7)
    text(445, 6.8, "Time per emitted token (ms)", align="center", color=MUTED, size=7.7)
    node(396, 128, AMBER, "s", 23)
    text(404, 128, "Early fork", size=7.6)
    node(452, 128, BLUE, "o", 23)
    text(460, 128, "Chain", size=7.6)
    for center, costs in ((104, low), (48, high)):
        for kind, y, color, marker in (("wide", center + 7, AMBER, "s"),
                                        ("chain6", center - 7, BLUE, "o")):
            value = costs[kind]
            x = cost_x(value)
            node(x, y, color, marker, 29)
            text(x + 6.5, y, f"{value:.1f}", size=8.1, color=color)

    fig.savefig(output, metadata={"Title": "DraftGap: one score, two draft schedules"})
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
