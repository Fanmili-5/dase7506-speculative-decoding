"""Draw the equal-budget draft topologies used in the target-controlled study."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def paths(stem, branch):
    shared = [(i, 0) for i in range(stem + 1)]
    if branch == 0:
        return shared, [], []
    upper = [(stem + i, 0.34) for i in range(1, branch + 1)]
    lower = [(stem + i, -0.34) for i in range(1, branch + 1)]
    return shared, [shared[-1], *upper], [shared[-1], *lower]


def plot(out):
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.7, 1.67), layout="constrained")
    primary, alt, common = "#0072B2", "#D55E00", "#607582"
    configurations = (("Chain", 1.9, 6, 0), ("Early fork", 0.95, 0, 3), ("Delayed fork", 0.0, 2, 2))
    for name, height, stem, branch in configurations:
        ax.text(-0.43, height, name, ha="right", va="center")
        shared, upper, lower = paths(stem, branch)
        for nodes, color, linestyle in ((shared, common, "-"), (upper, primary, "-"), (lower, alt, "--")):
            if not nodes:
                continue
            x = [point[0] for point in nodes]
            y = [height + point[1] for point in nodes]
            ax.plot(x, y, color=color, linestyle=linestyle, linewidth=1.1, zorder=1)
            ax.scatter(x[1:], y[1:], s=18, color=color, edgecolors="white", linewidths=0.4, zorder=2)
        ax.scatter([0], [height], s=24, marker="s", color="#253746", zorder=3)
    ax.set(xlim=(-2.34, 6.35), ylim=(-0.49, 2.23), xticks=range(7), yticks=[], xlabel="Logical depth")
    ax.tick_params(axis="x", length=2, pad=2)
    for key in ("left", "top", "right"):
        ax.spines[key].set_visible(False)
    ax.spines["bottom"].set_color("#A3ADB4")
    handles = [Line2D([], [], color="#253746", marker="s", linestyle="None", markersize=3.7, label="Root"),
               Line2D([], [], color=primary, marker="o", markersize=3.7, lw=1.1, label="Primary branch"),
               Line2D([], [], color=alt, marker="o", markersize=3.7, lw=1.1, ls="--", label="Alternative")]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1, 1.1), ncol=3, frameon=False,
              fontsize=7, handlelength=1.3, columnspacing=0.7)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    plot(parser.parse_args().out)


if __name__ == "__main__":
    main()
