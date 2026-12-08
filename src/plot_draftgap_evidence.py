"""Replot DraftGap calibration, controls, and baseline costs from archived runs."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from adaptive_tree_summary import read_rows
from analyze_matched_route import analyze
from plot_draftgap_overview import AMBER, BLUE, GRID, INK, MUTED, PURPLE, TEAL, paper_font


MODELS = (("8b", "8B", BLUE, "o"), ("14b", "14B", AMBER, "s"))
TASKS = (("mbpp", "MBPP"), ("svamp", "SVAMP"), ("dialogsum", "DialogSum"), ("squad", "SQuAD"))
FAMILIES = (("OPT-Tree", "tree-opttree", "selected_opt_tree"),
            ("SVIP", "tree-svip", "selected_svip"))


def load(path):
    return json.loads(path.read_text())


def apply_style():
    plt.rcParams.update({"font.family": paper_font(), "font.size": 8,
                         "axes.labelsize": 8, "axes.labelcolor": INK,
                         "text.color": INK, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.edgecolor": "#9AACB8"})


def title(fig, x, label):
    fig.text(x, 0.94, label, fontsize=8.8, fontweight="bold")


def finish(fig, output):
    fig.savefig(output)
    plt.close(fig)


def forest(ax, rows, labels, limits, ticks):
    for y, pair in zip(range(len(rows) - 1, -1, -1), rows):
        for offset, (size, _, color, marker) in zip((0.14, -0.14), MODELS):
            row = pair[size]
            point = 100 * (row["speedup"] - 1)
            low, high = (100 * (value - 1) for value in row["ci95"])
            ax.errorbar(point, y + offset, xerr=[[point - low], [high - point]],
                        fmt=marker, markersize=3.6, capsize=1.9, color=color, linewidth=1.2, zorder=3)
    ax.axvline(0, color=MUTED, ls=(0, (3, 2)), lw=0.8)
    ax.set(xlim=limits, ylim=(-0.42, len(rows) - 0.53), xticks=ticks)
    ax.set_yticks(range(len(rows) - 1, -1, -1), labels)
    ax.grid(axis="x", color=GRID, linewidth=0.55, zorder=0)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.tick_params(axis="x", length=2, pad=2)
    ax.spines["left"].set_visible(False)


def draw_signal(results, out):
    fig = plt.figure(figsize=(7, 2.10))
    axes = [fig.add_axes([x, 0.23, 0.162, 0.47]) for x in (0.10, 0.307)]
    title(fig, 0.005, "(a)  Warm-cache calibration")
    title(fig, 0.515, "(b)  Held-out controls")
    ax_control = fig.add_axes([0.746, 0.23, 0.237, 0.47])
    styles = (("wide", "Early fork", TEAL, "o", "-"),
              ("chain4", "Chain, 4 tokens", BLUE, "s", "--"),
              ("chain6", "Chain, 6 tokens", PURPLE, "^", "-"))
    fig.legend(handles=[Line2D([], [], color=c, marker=m, ls=s, lw=1.15, markersize=3.4, label=n)
                        for _, n, c, m, s in styles],
               loc="upper left", bbox_to_anchor=(0.005, 0.885), ncol=3, frameon=False,
               borderaxespad=0, handlelength=1.4, columnspacing=0.85, fontsize=8)
    fig.legend(handles=model_legend(), loc="upper left", bbox_to_anchor=(0.74, 0.88),
               ncol=2, frameon=False, borderaxespad=0, handlelength=1.4, fontsize=8)
    live = {}
    local = {}
    for ax, (size, label, _, _) in zip(axes, MODELS):
        route = load(results / "tree-opttree" / size / "test" / "manifest.json")["route"]
        # Calibration warm bin zero contains only synchronized-cache interventions.
        cells = [row[0]["cost_ms_token"] for row in route["cells"]]
        for key, _, color, marker, style in styles:
            ax.plot(range(3), [cell[key] for cell in cells], color=color, linestyle=style,
                    marker=marker, markersize=3.35, linewidth=1.12)
        chosen_cost = [cell[pick[0]] for cell, pick in zip(cells, route["actions"])]
        ax.scatter(range(3), chosen_cost, s=41, facecolors="none", edgecolors=INK,
                   linewidths=0.75, zorder=4)
        ax.set(xticks=(0, 1, 2), ylim=(14, 46.5), yticks=(15, 25, 35, 45))
        ax.set_xticklabels(("Low", "Mid", "High"))
        ax.set_title(label, fontsize=8, fontweight="semibold", pad=3)
        ax.grid(axis="y", color=GRID, linewidth=0.58)
        ax.tick_params(length=2, pad=2)
        if size == "8b":
            ax.set_ylabel("Round time (ms/token)")
        else:
            ax.tick_params(labelleft=False)
        live[size] = load(results / "tree-followup" / f"draft-mix-{size}" / "summary.json")["comparison"]["all"]
        prefix = results / "adaptive-tree" / f"tree-frozen-probe-{size}"
        local[size] = analyze(prefix, 4000, omit_seeded_long_lag=True)["comparisons"]["drafter"]
    fig.text(0.283, 0.065, "First-step margin bin", ha="center", fontsize=8)
    forest(ax_control, [live, local], ("Full requests\nvs scored random", "Fixed prefixes\nvs matched counts"),
           (-0.4, 7.05), (0, 2, 4, 6))
    ax_control.set_xlabel("Speed gain (%)", labelpad=2)
    finish(fig, out)


def model_legend():
    return [Line2D([], [], color=color, marker=marker, lw=1, markersize=4, label=label)
            for _, label, color, marker in MODELS]


def baseline_summary(results, size, family, choice):
    run = results / family / size / "test"
    name = load(run / "manifest.json")[choice]
    summary = load(run / "summary.json")["comparisons"][name]["drafter"]
    return run, name, summary


def baseline(results, size, family, choice):
    run, name, summary = baseline_summary(results, size, family, choice)
    _, rows = read_rows(run / "observations.jsonl")
    matching = [row for row in rows if row[name]["token_sha256"] == row["drafter"]["token_sha256"]]
    count = len(matching)
    if count != summary["exact"]["pairs"]:
        raise ValueError(f"different exact-output count in {run}")
    draft = sum(row["drafter"]["draft_ms"] - row[name]["draft_ms"] for row in matching) / count
    wall = 1000 * sum(row["drafter"]["wall_s"] - row[name]["wall_s"] for row in matching) / count
    return summary["all"], (count, draft, wall - draft, wall)


def absolute_reference_rows(results):
    rows = {}
    for size, _, _, _ in MODELS:
        run = results / "tree-followup" / f"draft-mix-{size}"
        runs = [("Scored random", run, "draft_mix")]
        for label, family, choice in FAMILIES:
            run, name, _ = baseline_summary(results, size, family, choice)
            runs.append((label, run, name))
        for label, run, name in runs:
            _, cells = read_rows(run / "observations.jsonl")
            if len(cells) != 240:
                raise ValueError(f"expected 240 paired timings in {run}")
            rows[size, label] = tuple(absolute_metrics(cells, method) for method in (name, "drafter"))
    return rows


def absolute_metrics(cells, method):
    rows = [cell[method] for cell in cells]
    wall = [row["wall_s"] for row in rows]
    return (sum(row["n"] for row in rows) / sum(wall), mean(wall),
            1000 * median(row["ttft_s"] for row in rows))


def write_absolute_rows(rows, output):
    lines = ["% Regenerate with python src/plot_draftgap_evidence.py --out-dir paper."]
    for (size, label), (reference, draftgap) in rows.items():
        if size == "14b" and label == "Scored random":
            lines.append(r"\midrule")
        values = [f"{value:.{places}f}" for places, pair in zip((2, 3, 1), zip(reference, draftgap))
                  for value in pair]
        lines.append(" & ".join([size.upper(), label, *values]) + r" \\")
    output.write_text("\n".join([*lines, r"\bottomrule"]) + "\n")


def draw_comparisons(results, absolute, out):
    fig = plt.figure(figsize=(7, 2.03))
    title(fig, 0.005, "(a)  Output throughput")
    title(fig, 0.472, "(b)  Where the time goes")
    ax_speed = fig.add_axes([0.192, 0.21, 0.218, 0.54])
    ax_cost = fig.add_axes([0.646, 0.21, 0.332, 0.54])
    fig.legend(handles=model_legend(), loc="upper left", bbox_to_anchor=(0.17, 0.887),
               ncol=2, frameon=False, borderaxespad=0, handlelength=1.3, fontsize=8)
    handles = [Patch(facecolor=color, label=label)
               for color, label in ((TEAL, "Draft path"), ("#B1BCCB", "Remaining wall time"))]
    handles.append(Line2D([], [], ls="", marker="D", color=INK, markersize=4.0, label="Net"))
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.99, 0.887), ncol=3,
               frameon=False, borderaxespad=0, handlelength=1.15, columnspacing=0.95, fontsize=8)
    cost_rows = []
    for label, family, choice in FAMILIES:
        for size, size_label, _, _ in MODELS:
            _, parts = baseline(results, size, family, choice)
            cost_rows.append((label, size_label, *parts))
    labels = ("Scored random", "OPT-Tree", "SVIP")
    for y, label in zip((2, 1, 0), labels):
        for offset, (size, _, color, marker) in zip((0.14, -0.14), MODELS):
            reference, draftgap = absolute[size, label]
            ax_speed.plot((reference[0], draftgap[0]), (y + offset,) * 2, color=color, lw=1.1)
            ax_speed.plot(reference[0], y + offset, marker=marker, markersize=4,
                          markerfacecolor="white", markeredgecolor=color)
            ax_speed.plot(draftgap[0], y + offset, marker=marker, markersize=3.3, color=color)
    ax_speed.set(xlim=(30, 42.5), ylim=(-0.4, 2.4), xticks=(30, 34, 38, 42))
    ax_speed.set_yticks((2, 1, 0), labels)
    ax_speed.set_xlabel("Output throughput (tokens/s)", labelpad=2)
    ax_speed.grid(axis="x", color=GRID, linewidth=0.55)
    ax_speed.tick_params(axis="y", length=0, pad=4)
    ax_speed.tick_params(axis="x", length=2, pad=2)
    ax_speed.spines["left"].set_visible(False)

    positions = (3.65, 2.7, 1.3, 0.35)
    ax_cost.axvline(0, color=MUTED, linewidth=0.85)
    for y, (_, _, _, draft, rest, net) in zip(positions, cost_rows):
        ax_cost.barh(y + 0.15, draft, height=0.27, color=TEAL, zorder=2)
        ax_cost.barh(y - 0.15, rest, height=0.27, color="#B1BCCB", zorder=2)
        ax_cost.scatter(net, y, marker="D", s=22, facecolors=INK, edgecolors="white", linewidths=0.45, zorder=4)
    ax_cost.set(ylim=(-0.1, 4.06), xlim=(-245, 155), xticks=(-200, -100, 0, 100))
    ax_cost.set_yticks(positions, [f"{name} · {model}" for name, model, *_ in cost_rows])
    ax_cost.set_xlabel("DraftGap − reference (ms/request)", labelpad=2)
    ax_cost.grid(axis="x", color=GRID, linewidth=0.58)
    ax_cost.spines["left"].set_visible(False)
    ax_cost.tick_params(axis="x", length=2, pad=2)
    ax_cost.tick_params(axis="y", length=0, pad=4)
    finish(fig, out)


def draw_action_share(results, out):
    fig = plt.figure(figsize=(3.44, 1.69))
    choices = (("wide", "Early fork", "#D89465"), ("chain4", "Chain, 4", "#A3B8D1"),
               ("chain6", "Chain, 6", BLUE))
    fig.legend(handles=[Patch(facecolor=color, label=label) for _, label, color in choices],
               loc="upper center", bbox_to_anchor=(0.60, 0.99), ncol=3, frameon=False,
               borderaxespad=0, handlelength=1.0, columnspacing=0.65, fontsize=8)
    positions = (3, 2, 1, 0)
    for index, (size, model, _, _) in enumerate(MODELS):
        ax = fig.add_axes([0.198 + 0.414 * index, 0.242, 0.355, 0.51])
        run = results / "tree-followup" / f"draft-mix-{size}" / "summary.json"
        counts = load(run)["action_counts_without_first_fork"]
        for level, (task, _) in zip(positions, TASKS):
            for policy, offset in (("drafter", 0.17), ("draft_mix", -0.17)):
                actions = counts[policy][task]
                total = sum(actions.values())
                left = 0.0
                for key, _, color in choices:
                    share = 100 * actions.get(key, 0) / total
                    ax.barh(level + offset, share, left=left, height=0.27,
                            color=color, edgecolor="white", linewidth=0.27, zorder=2)
                    left += share
                if abs(left - 100) > 1e-8:
                    raise ValueError(f"incomplete action shares for {size}/{task}/{policy}")
        ax.set(xlim=(0, 100), xticks=(0, 50, 100), ylim=(-0.42, 3.42))
        if index == 0:
            ax.set_yticks(positions, [label for _, label in TASKS])
        else:
            ax.set_yticks([])
        ax.set_title(model, fontsize=8, fontweight="semibold", pad=2)
        ax.grid(axis="x", color=GRID, linewidth=0.55)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="x", length=2, pad=2)
        ax.tick_params(axis="y", length=0, pad=4)
    fig.text(0.59, 0.06, "Draft action share (%)", ha="center")
    finish(fig, out)


def draw_tasks(results, out):
    fig = plt.figure(figsize=(7.10, 1.74))
    fig.legend(handles=model_legend(), loc="upper right", bbox_to_anchor=(0.985, 0.985),
               ncol=2, frameon=False, borderaxespad=0, handlelength=1.35, fontsize=8)
    for index, (label, family, choice) in enumerate(FAMILIES):
        summaries = {size: baseline_summary(results, size, family, choice)[2]["task"]
                     for size, _, _, _ in MODELS}
        rows = [{size: summaries[size][key] for size, _, _, _ in MODELS} for key, _ in TASKS]
        if any(row[size]["prompts"] != 30 or row[size]["pairs"] != 60
               for row in rows for size, _, _, _ in MODELS):
            raise ValueError(f"unexpected task cohort in {family}")
        left = 0.11 + index * 0.47
        ax = fig.add_axes([left, 0.245, 0.385, 0.52])
        forest(ax, rows, tuple(name if index == 0 else "" for _, name in TASKS),
               (-12.5, 40), (-10, 0, 10, 20, 30, 40))
        ax.set_title(f"({'ab'[index]}) Against {label}", fontsize=8.5, fontweight="semibold", pad=4)
    fig.text(0.54, 0.06, "Request speed gain (%)", ha="center")
    finish(fig, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    apply_style()
    draw_signal(args.results, args.out_dir / "draftgap-signal.pdf")
    draw_action_share(args.results, args.out_dir / "draftgap-action-share.pdf")
    absolute = absolute_reference_rows(args.results)
    draw_comparisons(args.results, absolute, args.out_dir / "draftgap-comparisons.pdf")
    write_absolute_rows(absolute, args.out_dir / "draftgap-absolute-rows.tex")
    draw_tasks(args.results, args.out_dir / "draftgap-task-comparisons.pdf")


if __name__ == "__main__":
    main()
