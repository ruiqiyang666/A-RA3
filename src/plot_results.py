"""Poster figures for the multi-dataset results, all drawn from saved result tables."""

import json

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter

from src.methods import ABLATION_LADDER, PROPOSED
from src.prepare_data import COLD_START_KS, DATASETS, GROUPS, ROOT
from src.run_baseline import load_rows


FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"
NAVY, MUTED, GRID = "#132744", "#47586B", "#E1E8EF"
# One color per method in every figure (validated adjacent order; CN is the neutral reference).
MAIN = ("common_neighbors", "popularity_tiebreak", "three_hop_tiebreak", "resource_allocation", "ppr", PROPOSED)
COLOR = {
    "common_neighbors": "#8D9FB0", "popularity_tiebreak": "#EDA100", "three_hop_tiebreak": "#E87BA4",
    "resource_allocation": "#6250D6", "ppr": "#EB6834", PROPOSED: "#2A78D6",
}
MARKER = {"common_neighbors": "o", "popularity_tiebreak": "s", "three_hop_tiebreak": "^",
          "resource_allocation": "D", "ppr": "v", PROPOSED: "o"}
SHORT = {
    "common_neighbors": "CN", "popularity_tiebreak": "CN + popularity", "three_hop_tiebreak": "CN + raw 3-hop",
    "resource_allocation": "RA (2-hop)", "ppr": "Personalized PageRank", PROPOSED: "A-RA3 (ours)",
    f"{PROPOSED}_gated": "A-RA3 gated (k≤5)", "adamic_adar": "Adamic-Adar", "local_path": "Local Path",
}
LADDER_SHORT = {
    "three_hop_tiebreak": "raw\n3-hop", "ra3_tiebreak": "RA3\ntiebreak",
    "ra_ra3_fixed": "fixed-λ\nfusion", "ra_ra3_degree": "degree\nadaptive",
    "adaptive_ra3": "A-RA3\n(+clust.)",
}
NAMES = {"facebook": "Facebook (dense)", "lastfm": "LastFM Asia (sparse)", "grqc": "ca-GrQc (sparse)"}
GROUP_LABELS = {"1": "1 friend", "2-5": "2–5 friends", "6+": "6+ friends"}
GROUP_SHADES = {"1": "#9CC3EE", "2-5": "#2A78D6", "6+": "#0F3B70"}  # sequential: few -> many friends


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=1, zorder=0)
    ax.tick_params(axis="both", length=0, colors=MUTED, labelsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)


def header(fig, title, subtitle):
    fig.text(0.015, 0.965, title, color=NAVY, fontsize=19, weight="bold", ha="left", va="top")
    fig.text(0.015, 0.905, subtitle, color=MUTED, fontsize=11.5, ha="left", va="top")


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name, dpi=250, facecolor="white")
    plt.close(fig)
    print(FIGURES / name)


def best_or_tied_cells(summary, significance):
    """Cells (dataset x group) where no method is significantly better than A-RA3 on NDCG@10."""
    worse = {(r["dataset"], r["degree_group"]) for r in significance
             if r["metric"] == "ndcg_at_10" and float(r["mean_difference"]) < 0 and float(r["p_holm"]) < 0.05}
    cells = {(r["dataset"], r["degree_group"]) for r in summary}
    return len(cells - worse), len(cells)


def main_figure():
    summary = load_rows(RESULTS / "formal" / "summary.csv")
    significance = load_rows(RESULTS / "formal" / "significance.csv")
    lookup = {(r["dataset"], r["degree_group"], r["method"]): r for r in summary}
    good, total = best_or_tied_cells(summary, significance)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), facecolor="white")
    fig.subplots_adjust(left=0.05, right=0.99, top=0.70, bottom=0.14, wspace=0.16)
    header(fig, "A-RA3 is never significantly beaten in %d of %d dataset × degree cells" % (good, total),
           "Mean NDCG@10 over 10 random 20% edge splits per graph; error bars = SD across splits; "
           "hyperparameters fixed on a separate validation split")
    width = 0.8 / len(MAIN)
    for ax, dataset in zip(axes, DATASETS):
        for j, method in enumerate(MAIN):
            xs = [g + (j - (len(MAIN) - 1) / 2) * width for g in range(len(GROUPS))]
            ys = [float(lookup[dataset, g, method]["mean_ndcg_at_10"]) for g in GROUPS]
            sd = [float(lookup[dataset, g, method]["sd_ndcg_at_10"]) for g in GROUPS]
            ax.bar(xs, ys, width * 0.86, yerr=sd, color=COLOR[method], label=SHORT[method], zorder=3,
                   error_kw={"ecolor": NAVY, "elinewidth": 0.8, "capsize": 2})
            if method == PROPOSED:
                for x, y, e in zip(xs, ys, sd):
                    ax.text(x, y + e + 0.012, f"{y:.2f}", ha="center", color=NAVY, fontsize=9, weight="bold")
        users = [lookup[dataset, g, PROPOSED] for g in GROUPS]
        ax.set_xticks(range(len(GROUPS)), [
            f"{GROUP_LABELS[g]}\nn = {int(r['min_users']):,}–{int(r['max_users']):,}" for g, r in zip(GROUPS, users)
        ], fontsize=10, color=MUTED)
        ax.set_title(NAMES[dataset], color=NAVY, fontsize=13, weight="bold", loc="left")
        ax.set_ylim(0, max(float(r["mean_ndcg_at_10"]) for r in summary if r["dataset"] == dataset) * 1.18)
        style(ax)
    axes[0].set_ylabel("NDCG@10", color=NAVY, fontsize=12)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.1), ncol=6, frameon=False, fontsize=10.5,
                   handlelength=1.2, columnspacing=1.6, borderaxespad=0)
    save(fig, "main_ndcg_by_dataset.png")


def cold_start_figure():
    summary = load_rows(RESULTS / "cold_start" / "summary.csv")
    significance = load_rows(RESULTS / "cold_start" / "significance.csv")
    lookup = {(r["dataset"], int(r["k"]), r["method"]): float(r["mean_ndcg_at_10"]) for r in summary}
    gains = {(r["dataset"], int(r["k"]), r["baseline"]): r for r in significance if r["metric"] == "ndcg_at_10"}
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.4), facecolor="white",
                             gridspec_kw={"height_ratios": [1.5, 1]})
    fig.subplots_adjust(left=0.06, right=0.99, top=0.76, bottom=0.08, wspace=0.18, hspace=0.28)
    header(fig, "Controlled cold start: the same users, seen with k known friends",
           "Users with ≥15 true friends keep k of them visible; the rest are the answers. "
           "Top: NDCG@10. Bottom: gain of A-RA3 over two-hop RA (95% bootstrap CI over users)")
    for col, dataset in enumerate(DATASETS):
        ax = axes[0, col]
        for method in MAIN:
            ax.plot(COLD_START_KS, [lookup[dataset, k, method] for k in COLD_START_KS], color=COLOR[method],
                    marker=MARKER[method], markersize=7 if method == PROPOSED else 6, label=SHORT[method],
                    linewidth=2.6 if method == PROPOSED else 1.8, zorder=4 if method == PROPOSED else 3,
                    markeredgecolor="white", markeredgewidth=1)
        ax.set_title(NAMES[dataset], color=NAVY, fontsize=13, weight="bold", loc="left")
        ax.set_xscale("log")
        ax.set_xticks(COLD_START_KS, [str(k) for k in COLD_START_KS])
        ax.minorticks_off()
        style(ax)
        ax = axes[1, col]
        rows = [gains[dataset, k, "resource_allocation"] for k in COLD_START_KS]
        mean_gain = [100 * float(r["mean_difference"]) for r in rows]
        ax.fill_between(COLD_START_KS, [100 * float(r["ci95_low"]) for r in rows],
                        [100 * float(r["ci95_high"]) for r in rows], color=COLOR[PROPOSED], alpha=0.18, linewidth=0)
        ax.plot(COLD_START_KS, mean_gain, color=COLOR[PROPOSED], marker="o", linewidth=2.2,
                markeredgecolor="white")
        for k, g in zip(COLD_START_KS, mean_gain):
            ax.annotate(f"{g:+.1f}", (k, g), textcoords="offset points", xytext=(0, 8), ha="center",
                        fontsize=9, color=NAVY)
        ax.axhline(0, color=MUTED, linewidth=1)
        ax.set_xscale("log")
        ax.set_xticks(COLD_START_KS, [str(k) for k in COLD_START_KS])
        ax.minorticks_off()
        ax.set_xlabel("Known friends k", color=NAVY, fontsize=11)
        ax.set_ylim(min(-2, min(mean_gain) - 2), max(mean_gain) * 1.3 + 1)
        style(ax)
    axes[0, 0].set_ylabel("NDCG@10", color=NAVY, fontsize=12)
    axes[1, 0].set_ylabel("Gain over RA (pp)", color=NAVY, fontsize=12)
    axes[0, 0].legend(loc="lower left", bbox_to_anchor=(0, 1.09), ncol=6, frameon=False, fontsize=10.5,
                      handlelength=1.8, columnspacing=1.6, borderaxespad=0)
    save(fig, "cold_start_curve.png")


def cn0_figure():
    rows = load_rows(RESULTS / "analysis" / "cn0_decomposition.csv")
    lookup = {(r["dataset"], r["degree_group"], r["method"]): r for r in rows}
    methods = ("three_hop_tiebreak", "ppr", PROPOSED)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), facecolor="white", sharey=True)
    fig.subplots_adjust(left=0.11, right=0.99, top=0.76, bottom=0.15, wspace=0.08)
    header(fig, "For 1-friend users, most extra hits come from candidates with zero common friends",
           "Extra correct Top-10 recommendations over CN + popularity, summed over 10 splits, as % of that "
           "baseline's hits. Solid: hit has CN = 0 (pure three-hop completion); light: CN > 0 (better ordering)")
    limit = 0
    for ax, dataset in zip(axes, DATASETS):
        base = int(lookup[dataset, "1", "popularity_tiebreak"]["hits"])
        for y, method in enumerate(methods):
            r = lookup[dataset, "1", method]
            cn0 = 100 * int(r["extra_from_cn0"]) / base
            other = 100 * int(r["extra_from_cn_positive"]) / base
            ax.barh(y, cn0, color=COLOR[method], height=0.6, zorder=3)
            ax.barh(y, other, left=cn0 if other >= 0 else 0, color=COLOR[method], alpha=0.35, height=0.6,
                    zorder=3, edgecolor="white", linewidth=2)
            ax.text(cn0 + max(other, 0) + 0.6, y, f"+{cn0 + other:.1f}%  (CN=0: +{cn0:.1f})",
                    va="center", fontsize=10, color=NAVY)
            limit = max(limit, cn0 + max(other, 0))
        ax.axvline(0, color=MUTED, linewidth=1)
        ax.set_title(f"{NAMES[dataset]} · base = {base:,} hits", color=NAVY, fontsize=12, weight="bold", loc="left")
        ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.grid(axis="x", color=GRID, zorder=0)
        ax.tick_params(length=0, colors=MUTED)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel("Extra hits, % of the popularity baseline", color=NAVY, fontsize=10.5)
    for ax in axes:
        ax.set_xlim(-2, limit * 1.6)
    axes[0].set_yticks(range(len(methods)), [SHORT[m] for m in methods], fontsize=10.5, color=NAVY)
    save(fig, "cn0_decomposition.png")


def hub_figure():
    rows = load_rows(RESULTS / "analysis" / "hub_degree.csv")
    lookup = {(r["dataset"], r["degree_group"], r["method"]): float(r["degree_ratio"]) for r in rows}
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), facecolor="white", sharey=True)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.70, bottom=0.12, wspace=0.08)
    header(fig, "Hub bias: how popular are the recommended users compared with the true friends?",
           "Mean visible degree of the Top-10 ÷ mean degree of the hidden true friends (1 = no bias, log scale)")
    width = 0.8 / len(MAIN)
    for ax, dataset in zip(axes, DATASETS):
        for j, method in enumerate(MAIN):
            xs = [g + (j - (len(MAIN) - 1) / 2) * width for g in range(len(GROUPS))]
            ratios = [lookup[dataset, g, method] for g in GROUPS]
            ax.bar(xs, [r - 1 for r in ratios], width * 0.86, bottom=1, color=COLOR[method],
                   label=SHORT[method], zorder=3)
        ax.axhline(1, color=NAVY, linewidth=1.2, linestyle="--", zorder=4)
        ax.set_yscale("log")
        ax.set_yticks([0.25, 0.5, 1, 2, 4, 8], ["¼×", "½×", "1×", "2×", "4×", "8×"])
        ax.minorticks_off()
        ax.set_xticks(range(len(GROUPS)), [GROUP_LABELS[g] for g in GROUPS], color=MUTED)
        ax.set_title(NAMES[dataset], color=NAVY, fontsize=13, weight="bold", loc="left")
        style(ax)
    axes[0].set_ylabel("Recommended ÷ true-friend degree", color=NAVY, fontsize=11.5)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.1), ncol=6, frameon=False, fontsize=10.5,
                   handlelength=1.2, columnspacing=1.6, borderaxespad=0)
    save(fig, "hub_degree_ratio.png")


def ablation_figure():
    summary = load_rows(RESULTS / "formal" / "summary.csv")
    lookup = {(r["dataset"], r["degree_group"], r["method"]): float(r["mean_ndcg_at_10"]) for r in summary}
    grid = load_rows(RESULTS / "validation" / "grid.csv")
    selected = json.loads((RESULTS / "validation" / "selected_params.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 4, figsize=(17, 5.0), facecolor="white",
                             gridspec_kw={"width_ratios": [1.25, 1.25, 1.25, 1]})
    fig.subplots_adjust(left=0.05, right=0.99, top=0.72, bottom=0.2, wspace=0.25)
    header(fig, "Ablation: what each design step adds (test splits) and β sensitivity (validation split)",
           "Change in NDCG@10 against the original CN + raw 3-hop tiebreak, in percentage points; "
           "β is chosen once on the validation split and shared by all graphs")
    xs = range(len(ABLATION_LADDER))
    for ax, dataset in zip(axes, DATASETS):
        for group in GROUPS:
            base = lookup[dataset, group, ABLATION_LADDER[0]]
            ys = [100 * (lookup[dataset, group, m] - base) for m in ABLATION_LADDER]
            ax.plot(xs, ys, marker="o", color=GROUP_SHADES[group], linewidth=2, label=GROUP_LABELS[group],
                    markeredgecolor="white")
            ax.annotate(f"{ys[-1]:+.1f}", (xs[-1], ys[-1]), textcoords="offset points", xytext=(6, 0),
                        va="center", fontsize=9, color=NAVY)
        ax.axhline(0, color=MUTED, linewidth=1)
        ax.set_xticks(list(xs), [LADDER_SHORT[m] for m in ABLATION_LADDER], fontsize=8.8, color=MUTED)
        ax.set_xlim(-0.3, len(ABLATION_LADDER) - 0.4)
        ax.set_title(NAMES[dataset], color=NAVY, fontsize=12.5, weight="bold", loc="left")
        style(ax)
    axes[0].set_ylabel("Δ NDCG@10 (pp)", color=NAVY, fontsize=11.5)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=3, frameon=False, fontsize=10.5,
                   borderaxespad=0)
    ax = axes[3]
    shades = {"facebook": "#2A78D6", "lastfm": "#EB6834", "grqc": "#6250D6"}
    chosen = selected["facebook"]["beta"]
    for dataset in DATASETS:
        points = {}
        for r in grid:
            if r["dataset"] == dataset and r["parameter"] == "beta":
                points.setdefault(float(r["value"]), []).append(float(r["mean_ndcg_at_10"]))
        betas = sorted(points)
        macro = [sum(points[b]) / len(points[b]) for b in betas]
        ref = macro[betas.index(chosen)]
        ax.plot(betas, [100 * (m - ref) for m in macro], marker="o", color=shades[dataset], linewidth=2,
                label=NAMES[dataset].split(" (")[0], markeredgecolor="white")
    ax.axvline(chosen, color=NAVY, linestyle="--", linewidth=1)
    ax.text(chosen * 1.08, 0.25, f"chosen β = {chosen:g}", color=NAVY, fontsize=9.5)
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_xscale("log")
    ax.set_xticks(betas, [f"{b:g}" for b in betas])
    ax.minorticks_off()
    ax.set_xlabel("β (validation split)", color=NAVY, fontsize=10.5)
    ax.set_ylabel("Δ macro NDCG@10 vs chosen β (pp)", color=NAVY, fontsize=10.5)
    ax.set_title("β sensitivity", color=NAVY, fontsize=12.5, weight="bold", loc="left")
    ax.legend(loc="lower left", frameon=False, fontsize=9.5)
    style(ax)
    save(fig, "ablation_sensitivity.png")


LABEL_OFFSET = {  # keeps labels of nearly coincident points apart
    PROPOSED: (8, 6, "left"), f"{PROPOSED}_gated": (9, -13, "left"), "resource_allocation": (-9, -12, "right"),
    "ppr": (0, 9, "center"), "three_hop_tiebreak": (8, 2, "left"), "common_neighbors": (-8, 2, "right"),
}


def runtime_figure():
    rows = load_rows(RESULTS / "analysis" / "runtime.csv")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), facecolor="white")
    fig.subplots_adjust(left=0.06, right=0.98, top=0.76, bottom=0.15, wspace=0.22)
    header(fig, "Accuracy versus cost: three hops match PPR accuracy at 1/11 to 1/20 of its cost",
           "Ranking time per user (single process, one test split) against NDCG@10 over all evaluated users")
    color = {**COLOR, f"{PROPOSED}_gated": "#2A78D6"}
    for ax, dataset in zip(axes, DATASETS):
        subset = [r for r in rows if r["dataset"] == dataset]
        for r in subset:
            name = r["variant"]
            ax.scatter(float(r["ms_per_user"]), float(r["ndcg_at_10_all"]), s=90, zorder=3,
                       color=color[name], marker="D" if name.endswith("gated") else MARKER.get(name, "o"),
                       edgecolor="white", linewidth=1.5, facecolor="white" if name.endswith("gated") else None)
            if name.endswith("gated"):
                ax.scatter(float(r["ms_per_user"]), float(r["ndcg_at_10_all"]), s=90, zorder=3, marker="D",
                           facecolor="white", edgecolor=color[name], linewidth=2)
            dx, dy, ha = LABEL_OFFSET.get(name, (7, 4, "left"))
            ax.annotate(SHORT[name], (float(r["ms_per_user"]), float(r["ndcg_at_10_all"])), fontsize=9,
                        color=NAVY, textcoords="offset points", xytext=(dx, dy), ha=ha)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g} ms"))
        values = [float(r["ndcg_at_10_all"]) for r in subset]
        ax.set_ylim(min(values) - 0.01, max(values) + 0.012)
        ax.set_xlim(0.04, 15)
        ax.set_title(NAMES[dataset], color=NAVY, fontsize=13, weight="bold", loc="left")
        ax.set_xlabel("Time per user (log scale)", color=NAVY, fontsize=10.5)
        style(ax)
        ax.grid(axis="x", color=GRID, zorder=0)
    axes[0].set_ylabel("NDCG@10 (all users)", color=NAVY, fontsize=11.5)
    save(fig, "runtime_tradeoff.png")


def main():
    main_figure()
    cold_start_figure()
    cn0_figure()
    hub_figure()
    ablation_figure()
    runtime_figure()


if __name__ == "__main__":
    main()
