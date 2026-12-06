"""Plot paired speedups and decode-time components for the draft-runtime crossover."""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from adaptive_summary import interval, read


METHODS = ("ar", "sd_eager", "sd")
GROUPS = (("all", "All"), ("humanevalfix", "Code repair"), ("gsm8k", "Math"),
          ("summarization", "Summary"))


def identical_crossover(path):
    grouped = defaultdict(dict)
    for row in read(path):
        key = row["task"], str(row["qid"]), row["rep"]
        grouped[key][row["policy"]] = row
    paired = []
    for methods in grouped.values():
        if not set(METHODS).issubset(methods):
            raise ValueError("incomplete crossover request")
        rows = [methods[name] for name in METHODS]
        if len({r["input_hash"] for r in rows}) != 1:
            raise ValueError("crossover inputs differ")
        if len({r["token_sha256"] for r in rows}) == 1:
            paired.append(methods)
    return paired


def speedup(pairs, method):
    grouped = defaultdict(lambda: [0.0, 0.0])
    for row in pairs:
        reference = row["ar"]
        pair = grouped[reference["task"], str(reference["qid"])]
        pair[0] += reference["wall_s"]
        pair[1] += row[method]["wall_s"]
    point = sum(a for a, _ in grouped.values()) / sum(b for _, b in grouped.values())
    return point, interval(grouped)


def plot(pairs, out):
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "savefig.dpi": 300,
    })
    fig, (speed, cost) = plt.subplots(1, 2, figsize=(6.75, 2.45), layout="constrained",
                                      gridspec_kw={"width_ratios": [1.15, 1]})
    for name, label, color, marker, offset in (
        ("sd_eager", "Eager draft", "#D55E00", "o", 0.13),
        ("sd", "CUDA Graph draft", "#0072B2", "s", -0.13),
    ):
        for index, (key, _) in enumerate(GROUPS):
            subset = [p for p in pairs if key == "all" or p["ar"]["task"] == key]
            if not subset:
                continue
            point, ci = speedup(subset, name)
            whiskers = [[max(0, point - ci[0])], [max(0, ci[1] - point)]] if ci else None
            speed.errorbar(point, index + offset, xerr=whiskers, fmt=marker, color=color,
                           capsize=2, markersize=4.4, linewidth=1.1, label=label if index == 0 else None)
    speed.axvline(1, color="#505050", linestyle="--", linewidth=0.9, zorder=0)
    speed.set_yticks(range(len(GROUPS)), [name for _, name in GROUPS])
    speed.set_ylim(len(GROUPS) - 0.6, -0.45)
    speed.set_xlabel("Wall speedup over target only")
    speed.xaxis.set_major_locator(MaxNLocator(6))
    speed.grid(axis="x", alpha=0.18)
    speed.text(0, 1.035, "(a)", transform=speed.transAxes, fontweight="bold")
    speed.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2, columnspacing=1.1)

    total_tokens = sum(p["ar"]["n"] for p in pairs)
    draft = [sum(p[method]["draft_ms"] for p in pairs) / total_tokens for method in METHODS]
    total = [1000 * sum(p[method]["decode_s"] for p in pairs) / total_tokens for method in METHODS]
    other = [duration - proposal for duration, proposal in zip(total, draft)]
    positions = range(len(METHODS))
    cost.bar(positions, other, width=0.58, color="#9A9A9A", label="Target and other", edgecolor="white")
    cost.bar(positions, draft, width=0.58, bottom=other, color="#56B4E9", label="Draft", edgecolor="white")
    for x, duration in enumerate(total):
        cost.text(x, duration + 0.6, f"{duration:.1f}", ha="center", va="bottom", fontsize=7.8)
    cost.set_xticks(positions, ["Target\nonly", "Eager\ndraft", "CUDA Graph\ndraft"])
    cost.set_ylabel("Decode time (ms / token)")
    cost.set_ylim(0, max(total) * 1.19)
    cost.yaxis.set_major_locator(MaxNLocator(5))
    cost.grid(axis="y", alpha=0.18)
    cost.text(0, 1.035, "(b)", transform=cost.transAxes, fontweight="bold")
    cost.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2, columnspacing=1.1)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--observations", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.out.suffix.lower() != ".pdf":
        cli.error("--out must have a .pdf extension")
    pairs = identical_crossover(args.observations)
    if not pairs:
        cli.error("the crossover has no token-identical request pairs")
    plot(pairs, args.out)


if __name__ == "__main__":
    main()
