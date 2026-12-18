"""Build the report figures from the committed evaluation artifacts."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator


REPORT = Path(__file__).resolve().parent
RESULTS = REPORT.parent / "results"
EVALUATION = RESULTS / "final_evaluation"
SCENARIOS = (11, 12)
BUDGETS = (50, 100, 200)
POLICIES = (
    ("uncertainty", "Uncertainty", "#14646C", "o", "-"),
    ("random", "Random", "#565656", "s", "--"),
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.3,
    "axes.titlesize": 9,
    "axes.labelsize": 8.3,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#444444",
    "axes.axisbelow": True,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linewidth": 0.5,
    "pdf.fonttype": 42,
})


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def indexed_rows(filename):
    rows = read_rows(EVALUATION / filename)
    return {(int(row["scenario"]), row["strategy"], int(row["k"])): row for row in rows}


def save(fig, name):
    fig.savefig(REPORT / "figures" / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def plot_uncertainty():
    fig, ax = plt.subplots(figsize=(3.31, 1.82), layout="constrained")
    scores = np.linspace(0, 1, 101)
    ax.plot(scores, 1 - 2 * np.abs(scores - 0.5), color="#14646C", linewidth=2)
    ax.scatter([0, 0.5, 1], [0, 1, 0], color="#14646C", zorder=3, s=19)
    ax.annotate("Equal class scores", (0.5, 1), xytext=(0.52, 0.76), fontsize=8)
    ax.annotate("Favors Normal", (0, 0), xytext=(0.047, 0.055), fontsize=8)
    ax.annotate("Favors Botnet", (1, 0), xytext=(0.95, 0.055), ha="right", fontsize=8)
    ax.set(xlabel="RF Botnet score, p", ylabel="Review uncertainty, u", xlim=(-0.03, 1.03),
           ylim=(-0.04, 1.07), xticks=[0, 0.25, 0.5, 0.75, 1], yticks=[0, 0.5, 1])
    save(fig, "uncertainty")


def plot_coverage(coverage):
    fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.04), sharey=True, layout="constrained")
    positions = np.arange(len(BUDGETS))
    for ax, scenario in zip(axes, SCENARIOS):
        for offset, (policy, label, color, _, _) in zip((-0.17, 0.17), POLICIES):
            counts = [int(coverage[scenario, policy, k]["selected_false_negatives"])
                      for k in BUDGETS]
            bars = ax.bar(positions + offset, counts, width=0.32, color=color, label=label)
            ax.bar_label(bars, padding=2, fontsize=8)
        ax.set(title=f"Scenario {scenario}", xlabel="Review budget K (flows)",
               xticks=positions, xticklabels=BUDGETS, ylim=(0, 76))
        ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].set_ylabel("Baseline misses selected (flows)")
    axes[0].legend(frameon=False, loc="upper left")
    save(fig, "coverage")


def plot_miss_scores():
    fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.0), sharey=True, layout="constrained")
    bins = np.linspace(0, 0.5, 6)
    for ax, scenario in zip(axes, SCENARIOS):
        rows = read_rows(RESULTS / f"scenario_{scenario}" / "predictions.csv")
        scores = [float(row["ml_probability"]) for row in rows
                  if row["true_label"] == "1" and row["ml_prediction"] == "0"]
        counts, _ = np.histogram(scores, bins)
        bars = ax.bar(bins[:-1], 100 * counts / len(scores), width=0.09, align="edge",
                      color="#14646C")
        ax.bar_label(bars, labels=[str(count) for count in counts], padding=2, fontsize=8)
        ax.set(title=f"Scenario {scenario} (n = {len(scores):,} misses)",
               xlabel="RF Botnet score, p", xticks=bins,
               xlim=(-0.01, 0.51), ylim=(0, 52))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Share of baseline misses (%)")
    save(fig, "miss_scores")


def plot_policy_results(evaluation):
    fig, axes = plt.subplots(2, 2, figsize=(6.85, 3.45), sharex=True, layout="constrained")
    measures = (
        ("delta_f1", "F1 change (pp)", 100, (-3.7, 0.65)),
        ("net_errors_per_1000_tokens", "Net errors / 1,000 tokens", 1, (-2.8, 1.2)),
    )
    for row, (field, label, scale, limits) in enumerate(measures):
        for col, scenario in enumerate(SCENARIOS):
            ax = axes[row, col]
            ax.axhline(0, color="#151515", linewidth=0.75)
            for policy, name, color, marker, linestyle in POLICIES:
                values = [scale * float(evaluation[scenario, policy, k][field]) for k in BUDGETS]
                ax.plot(BUDGETS, values, color=color, marker=marker, linestyle=linestyle,
                        markersize=4, linewidth=1.35, label=name)
            ax.set(ylim=limits, xticks=BUDGETS)
            if row == 0:
                ax.set_title(f"Scenario {scenario}")
            else:
                ax.set_xlabel("Review budget K (flows)")
        axes[row, 0].set_ylabel(label)
    axes[0, 0].legend(frameon=False, loc="lower left", ncols=2)
    save(fig, "policy_results")


def plot_transitions(transitions):
    fig, axes = plt.subplots(1, 2, figsize=(6.85, 1.94), sharey=True, layout="constrained")
    positions = np.arange(2)
    for ax, scenario in zip(axes, SCENARIOS):
        rows = [transitions[scenario, policy, 200] for policy, *_ in POLICIES]
        for offset, label, keys, color in (
            (-0.16, "False negatives", ("fixed_false_negatives", "introduced_false_negatives"), "#14646C"),
            (0.16, "False positives", ("fixed_false_positives", "introduced_false_positives"), "#a66522"),
        ):
            for index, key in enumerate(keys):
                values = np.array([int(row[key]) for row in rows]) * (-1 if index else 1)
                ax.bar(positions + offset, values, width=0.30, color=color, hatch="///" if index else None,
                       edgecolor="#424242", linewidth=0.4, label=label if not index else None)
        ax.axhline(0, color="#151515", linewidth=0.75)
        ax.set(title=f"Scenario {scenario}", xticks=positions,
               xticklabels=[name for _, name, *_ in POLICIES], ylim=(-85, 40),
               yticks=[-75, -50, -25, 0, 25])
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Errors corrected or added (flows)")
    axes[0].legend(frameon=False, loc="lower left", fontsize=7.6)
    save(fig, "transitions")


if __name__ == "__main__":
    plot_uncertainty()
    plot_coverage(indexed_rows("selection_coverage.csv"))
    plot_miss_scores()
    plot_policy_results(indexed_rows("evaluation_summary.csv"))
    plot_transitions(indexed_rows("error_transitions.csv"))
