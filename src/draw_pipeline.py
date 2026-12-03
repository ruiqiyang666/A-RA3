"""Draw the editable four-step pipeline diagram for the poster."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "figures" / "poster_pipeline.png"

NAVY = "#132744"
MUTED = "#47586B"
BLUE = "#315A85"
TEAL = "#087569"
BACKGROUND = "#FFFFFF"

CARDS = (
    (0.38, 2.92, "Friendship graph", ("SNAP Facebook",)),
    (3.74, 2.72, "Hide 20% of edges", ("Visible graph",)),
    (6.90, 3.76, "Rank candidates", ("Common neighbors", "+ Popularity or three-hop")),
    (11.10, 3.52, "Evaluate Top 10", ("Recall@10 by group",)),
)
TITLE = "Friendship link recovery"
ANSWER_LABEL = "Hidden edges as the answer key"


def add_card(ax, x, width, title, lines, accent):
    bottom, height = 1.12, 1.46
    ax.add_patch(FancyBboxPatch(
        (x, bottom), width, height, boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor="#F4F8FC" if accent == BLUE else "#EEF8F5",
        edgecolor="#D4E0EB" if accent == BLUE else "#C9E1D9", linewidth=1.2,
    ))
    ax.text(x + 0.22, 2.13, title, fontsize=16, weight="bold", color=NAVY, va="center")
    for index, line in enumerate(lines):
        ax.text(x + 0.22, 1.74 - 0.30 * index, line, fontsize=12.5, color=MUTED, va="center")


def arrow(ax, start, end, color=BLUE, dashed=False):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=17, linewidth=1.7,
        color=color, linestyle="--" if dashed else "-", shrinkA=0, shrinkB=0, zorder=3,
    ))


def main():
    fig = plt.figure(figsize=(15, 3.52), facecolor=BACKGROUND)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 3.52)
    ax.axis("off")

    ax.text(0.38, 3.10, TITLE, color=NAVY, fontsize=25, weight="bold", va="center")
    for index, card in enumerate(CARDS):
        add_card(ax, *card, accent=TEAL if index == len(CARDS) - 1 else BLUE)
    for previous, following in zip(CARDS, CARDS[1:]):
        arrow(ax, (previous[0] + previous[1] + 0.06, 1.84), (following[0] - 0.06, 1.84))

    source = CARDS[1][0] + CARDS[1][1] / 2
    target = CARDS[-1][0] + CARDS[-1][1] / 2
    ax.plot([source, source, target], [1.04, 0.49, 0.49], linestyle="--",
            color=TEAL, linewidth=1.65)
    arrow(ax, (target, 0.49), (target, 1.04), color=TEAL, dashed=True)
    ax.text((source + target) / 2, 0.49, ANSWER_LABEL,
            color=TEAL, fontsize=11.5, weight="bold", va="center", ha="center",
            bbox={"facecolor": BACKGROUND, "edgecolor": "none", "pad": 5})

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=270, facecolor=BACKGROUND)
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
