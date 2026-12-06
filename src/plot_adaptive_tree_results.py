"""Plot the paired end-to-end comparison with each selected native chain."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


POLICIES = ("wide", "wide_late", "feedback", "feedback_locus", "target", "pooled", "drafter")
LABELS = ("Early fork", "Delayed fork", "Feedback", "Feedback + fork position", "Target-gap policy",
          "Cache-only policy", "Draft-gap policy")


def plot(configs, output):
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    fig, panels = plt.subplots(1, len(configs), figsize=(6.7, 2.55), sharey=True, sharex=True, layout="constrained")
    if len(configs) == 1:
        panels = [panels]
    colors = (("all", "All pairs", "#0072B2", "o", -0.13), ("exact", "Identical output", "#D55E00", "s", 0.13))
    for i, (axis, (title, baseline, summary_path)) in enumerate(zip(panels, configs)):
        summary = json.loads(Path(summary_path).read_text())["comparisons"][baseline]
        for j, policy in enumerate(POLICIES):
            for population, text, color, marker, offset in colors:
                row = summary[policy][population]
                if row is None:
                    continue
                point, (low, high) = row["speedup"], row["ci95"]
                interval = [[max(0, point - low)], [max(0, high - point)]]
                axis.errorbar(point, j + offset, xerr=interval, fmt=marker, color=color, linewidth=1.0,
                              markersize=3.6, capsize=1.7, label=text if j == 0 else None)
        axis.axvline(1, linestyle="--", linewidth=0.9, color="#545454")
        axis.set_title(f"{title} · fixed K={baseline.removeprefix('fixed')}", fontsize=8.5)
        axis.set_xlabel("Wall speedup")
        axis.xaxis.set_major_locator(MaxNLocator(5))
        axis.grid(axis="x", alpha=0.22)
        if i == 0:
            axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=7.4)
    panels[0].set_yticks(range(len(LABELS)), LABELS)
    panels[0].set_ylim(len(LABELS) - 0.48, -0.52)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", nargs=3, action="append", metavar=("TARGET", "BASELINE", "SUMMARY"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plot(args.block, args.out)


if __name__ == "__main__":
    main()
