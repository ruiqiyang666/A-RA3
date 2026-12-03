"""Draw the single-split Facebook pilot Recall@10 figure for the poster."""

import json

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from src.prepare_data import DEFAULT_SEED, GROUPS, ROOT
from src.methods import ORIGINAL_METHODS as METHODS
from src.run_baseline import RESULTS_ROOT, load_rows


LABELS = {
    "common_neighbors": "Common neighbors",
    "popularity_tiebreak": "+ Popularity tiebreak",
    "three_hop_tiebreak": "+ Three-hop tiebreak",
}
COLORS = ("#8D9FB0", "#315A85", "#087569")
GROUP_LABELS = ("1 friend", "2–5 friends", "6+ friends")
NAVY = "#132744"
MUTED = "#47586B"


def main():
    run_path = RESULTS_ROOT / "pilot" / f"seed_{DEFAULT_SEED}"
    records = [row for row in load_rows(run_path / "summary.csv") if row["method"] in METHODS]
    metadata = json.loads((run_path / "run.json").read_text(encoding="utf-8"))
    lookup = {(row["degree_group"], row["method"]): row for row in records}
    fig, ax = plt.subplots(figsize=(10, 6.25), facecolor="white")
    fig.subplots_adjust(left=0.11, right=0.97, bottom=0.17, top=0.73)
    fig.text(0.11, 0.94, "Does a three-hop tiebreak recover more friends?",
             color=NAVY, fontsize=21, weight="bold", ha="left")
    fig.text(0.11, 0.885,
             f"SNAP Facebook pilot  |  {metadata['evaluation_users']} users  |  One 20% holdout split",
             color=MUTED, fontsize=12, ha="left")

    width = 0.23
    for j, method in enumerate(METHODS):
        positions = [i + (j - 1) * width for i in range(len(GROUPS))]
        values = [float(lookup[group, method]["mean_recall_at_10"]) for group in GROUPS]
        bars = ax.bar(positions, values, width=width * 0.92,
                      color=COLORS[j], label=LABELS[method], zorder=3)
        ax.bar_label(bars, labels=[f"{value:.2%}" for value in values],
                     padding=5, color=NAVY, fontsize=10, zorder=4)

    group_ticks = [
        f"{label}\n(n = {lookup[group, METHODS[0]]['users']})"
        for label, group in zip(GROUP_LABELS, GROUPS)
    ]
    ax.set_xticks(range(len(GROUPS)), group_ticks, fontsize=11)
    highest_value = max(float(row["mean_recall_at_10"]) for row in records)
    ax.set_ylim(bottom=0, top=min(1.1, max(0.8, highest_value + 0.1)))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_ylabel("Mean Recall@10", color=NAVY, fontsize=12)
    ax.set_xlabel("Known friends after hiding edges", color=NAVY, fontsize=11, labelpad=10)
    ax.grid(axis="y", color="#E1E8EF", linewidth=1, zorder=0)
    ax.tick_params(axis="both", length=0, colors=MUTED)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.045), ncol=3, frameon=False,
              fontsize=10.5, borderaxespad=0, handlelength=1.2, columnspacing=1.8)

    output = ROOT / "figures" / "pilot_recall_at10.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=270)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
