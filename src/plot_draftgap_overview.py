"""Draw the DraftGap decoding round and its held-out speed comparisons."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


INK = "#182C3C"
SECONDARY = "#3E5667"
BLUE = "#0072B2"
ORANGE = "#B94E11"
TEAL = "#096E66"


def draw_round(ax):
    ax.set(xlim=(0, 345), ylim=(0, 122))
    ax.axis("off")

    def box(x, y, width, height, fill, border):
        ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0,rounding_size=4",
                                    facecolor=fill, edgecolor=border, linewidth=0.85))

    def arrow(start, end, color=SECONDARY):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=7.5,
                                     color=color, linewidth=0.95, shrinkA=0, shrinkB=0))

    def center(x, y, label, size=7.4, weight="normal", color=INK):
        ax.text(x, y, label, ha="center", va="center", fontsize=size, fontweight=weight, color=color)

    ax.text(2, 114, "(a)  One decoding round", fontsize=9.6, fontweight="semibold", color=INK)
    box(3, 35, 74, 55, "#F0F5FA", "#B5CBDA")
    center(40, 100, "Committed prefix", color=SECONDARY)
    arrow((40, 95), (40, 90))
    center(40, 77, "First draft step", 7.8, "semibold")
    center(40, 64, "Qwen3-0.6B", color=SECONDARY)
    center(40, 48, r"$\Delta = z_{(1)} - z_{(2)}$", 8.7, color=BLUE)

    arrow((77, 62), (96, 62))
    box(96, 38, 66, 49, "#E5F4F0", TEAL)
    center(129, 72, "DraftGap", 9.6, "bold", TEAL)
    center(129, 54, "Frozen lookup", 7.3)
    center(129, 18, "Starting cache lag", color=SECONDARY)
    arrow((129, 24), (129, 38), TEAL)

    arrow((162, 64), (179, 83), BLUE)
    arrow((162, 57), (179, 37), ORANGE)
    box(179, 63, 91, 40, "#EEF5FB", "#B5CBDA")
    box(179, 13, 91, 41, "#FDF3EB", "#DFC1AD")
    center(224.5, 93, "Chain · 4 or 6", 7.6, "semibold", BLUE)
    center(224.5, 46, "Early fork · 2 × 3", 7.6, "semibold", ORANGE)

    chain = [191 + 11 * step for step in range(7)]
    ax.plot(chain, [75] * len(chain), color=BLUE, linewidth=1.1)
    ax.scatter(chain[1:], [75] * 6, s=13, color=BLUE, edgecolors="white", linewidths=0.45, zorder=3)
    ax.scatter([chain[0]], [75], s=15, color=INK, marker="s", zorder=3)

    fork = [197, 218, 234, 250]
    for height, color, style in ((36, BLUE, "-"), (23, ORANGE, "--")):
        ax.plot(fork, [29.5, height, height, height], color=color, linestyle=style, linewidth=1.05)
        ax.scatter(fork[1:], [height] * 3, s=13, color=color, edgecolors="white", linewidths=0.45, zorder=3)
    ax.scatter([fork[0]], [29.5], s=15, color=INK, marker="s", zorder=3)

    arrow((270, 83), (285, 72), BLUE)
    arrow((270, 34), (285, 55), ORANGE)
    box(285, 37, 57, 50, "#F0F3F5", "#B7C3CA")
    center(313.5, 71, "Target", 8.8, "semibold")
    center(313.5, 53, "7 packed rows", 7.1)
    arrow((313.5, 37), (313.5, 24))
    center(313.5, 18, "Commit tokens", 7.1, color=SECONDARY)


def comparison_rows(results, size):
    mixture = results / "tree-followup" / f"draft-mix-{size}" / "summary.json"
    rows = [json.loads(mixture.read_text())["comparison"]["all"]]
    for archive, selection in (("tree-opttree", "selected_opt_tree"), ("tree-svip", "selected_svip")):
        directory = results / archive / size / "test"
        baseline = json.loads((directory / "manifest.json").read_text())[selection]
        summary = json.loads((directory / "summary.json").read_text())
        rows.append(summary["comparisons"][baseline]["drafter"]["all"])
    return rows


def draw_speed(ax, results):
    levels = (2, 1, 0)
    styles = (("8b", "8B", BLUE, "o", 0.13), ("14b", "14B", ORANGE, "s", -0.13))
    for size, _, color, marker, offset in styles:
        for level, row in zip(levels, comparison_rows(results, size)):
            point = row["speedup"]
            lower, upper = row["ci95"]
            ax.errorbar(point, level + offset, xerr=[[point - lower], [upper - point]],
                        fmt=marker, color=color, markersize=3.8, linewidth=1.15, capsize=2, zorder=3)
    ax.axvline(1, color="#526776", linewidth=0.95, linestyle=(0, (3, 2)), zorder=2)
    ax.set(xlim=(0.958, 1.152), ylim=(-0.38, 2.42), xticks=(1, 1.05, 1.10, 1.15))
    ax.set_yticks(levels, ("Scored random", "OPT-Tree", "SVIP"))
    ax.set_xlabel("Request speedup", fontsize=7.3, labelpad=2)
    ax.tick_params(axis="y", length=0, pad=3, labelsize=7.3, labelcolor=INK)
    ax.tick_params(axis="x", length=2, pad=2, labelsize=6.9, colors=SECONDARY)
    ax.grid(axis="x", color="#DCE5EB", linewidth=0.65)
    for spine in ("left", "top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#9AACB8")
    handles = [Line2D([], [], color=color, marker=marker, markersize=4, linewidth=1, label=label)
               for _, label, color, marker, _ in styles]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.025), borderaxespad=0,
              frameon=False, ncol=2, fontsize=7.1, handlelength=1.35, columnspacing=1.15)


def plot(results, out, preview):
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "text.color": INK})
    fig = plt.figure(figsize=(7.0, 1.83), facecolor="white")
    draw_round(fig.add_axes([0.006, 0.045, 0.672, 0.94]))
    fig.add_artist(Line2D([0.687, 0.687], [0.10, 0.95], color="#D6E0E6", linewidth=0.85))
    fig.text(0.702, 0.925, "(b)  Held-out comparison", fontsize=9.6, fontweight="semibold")
    draw_speed(fig.add_axes([0.808, 0.235, 0.169, 0.53]), results)
    fig.savefig(out, metadata={"Title": "DraftGap: adaptive draft shapes and held-out speed"})
    if preview is not None:
        fig.savefig(preview, dpi=230)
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
