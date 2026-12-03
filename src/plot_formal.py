"""Plot formal Recall@10 results with across-split standard deviations."""

import json

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from src.plot_pilot import COLORS, GROUP_LABELS, LABELS, MUTED, NAVY
from src.prepare_data import GROUPS, ROOT
from src.methods import ORIGINAL_METHODS as METHODS
from src.run_baseline import load_rows
from src.run_formal import FORMAL_ROOT


def main():
    summary = [row for row in load_rows(FORMAL_ROOT / "summary.csv") if row["dataset"] == "facebook"]
    settings = json.loads((FORMAL_ROOT / "settings.json").read_text(encoding="utf-8"))
    records = {(row["degree_group"], row["method"]): row for row in summary}
    fig, ax = plt.subplots(figsize=(10, 6.25), facecolor="white")
    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.22, top=0.73)
    fig.text(0.11, 0.94, "When does a three-hop tiebreak help?",
             color=NAVY, fontsize=22, weight="bold", ha="left")
    fig.text(0.11, 0.887,
             f"SNAP Facebook  |  {len(settings["test_seeds"])} edge splits  |  All eligible users",
             color=MUTED, fontsize=12, ha="left")

    width = 0.23
    upper_bounds = []
    for j, method in enumerate(METHODS):
        positions = [index + (j - 1) * width for index in range(len(GROUPS))]
        values = [float(records[group, method]["mean_recall_at_10"]) for group in GROUPS]
        errors = [float(records[group, method]["sd_recall_at_10"]) for group in GROUPS]
        upper_bounds.extend(value + sd for value, sd in zip(values, errors))
        bars = ax.bar(
            positions, values, yerr=errors, width=width * 0.92,
            color=COLORS[j], label=LABELS[method], zorder=3,
            error_kw={"ecolor": NAVY, "capsize": 3, "elinewidth": 1, "capthick": 1},
        )
        ax.bar_label(bars, labels=[f"{value:.2%}" for value in values],
                     padding=4, color=NAVY, fontsize=10, zorder=4)

    tick_labels = []
    for label, group in zip(GROUP_LABELS, GROUPS):
        row = records[group, METHODS[0]]
        low, high = int(row["min_users"]), int(row["max_users"])
        tick_labels.append(f"{label}\n(n = {low:,}–{high:,})")
    ax.set_xticks(range(len(GROUPS)), tick_labels, fontsize=10.5)
    ax.set_ylim(0, max(0.75, max(upper_bounds) + 0.09))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_ylabel("Mean Recall@10", color=NAVY, fontsize=12)
    ax.set_xlabel("Known friends after hiding edges", color=NAVY, fontsize=11, labelpad=9)
    ax.grid(axis="y", color="#E1E8EF", linewidth=1, zorder=0)
    ax.tick_params(axis="both", length=0, colors=MUTED)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.045), ncol=3, frameon=False,
              fontsize=10.5, borderaxespad=0, handlelength=1.2, columnspacing=1.8)
    fig.text(0.11, 0.045, "Error bars show standard deviation across splits.",
             color=MUTED, fontsize=10, ha="left")

    output = ROOT / "figures" / "formal_recall_at10.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=270)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
