"""Run the 10 test splits on every dataset and aggregate them with paired tests.

Hyperparameters come from results/validation/selected_params.json (seed 42), so the
test splits (seeds 52-61) are never used for tuning.
"""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import numpy as np
from scipy import stats

from src.methods import METHOD_NAMES, PROPOSED, TOP_K
from src.prepare_data import DATASETS, GROUPS, HOLDOUT_FRACTION, ROOT, TEST_SEEDS, prepare_split, split_root, write_csv
from src.run_baseline import METRICS, load_rows, results_root, run_experiment


SEEDS = TEST_SEEDS
FORMAL_ROOT = ROOT / "results" / "formal"
SELECTED_PARAMS = ROOT / "results" / "validation" / "selected_params.json"
COMPARED = tuple(m for m in METHOD_NAMES if m != PROPOSED)
BY_SPLIT_FIELDS = ("dataset", "seed", "degree_group", "method", "users", *METRICS)
SUMMARY_FIELDS = (
    "dataset", "degree_group", "method", "splits", "min_users", "max_users",
    *(f"{kind}_{m}" for m in METRICS for kind in ("mean", "sd")),
)
SIGNIFICANCE_FIELDS = (
    "dataset", "degree_group", "metric", "baseline", "splits", "mean_difference", "sd_difference",
    "ci95_low", "ci95_high", "t_statistic", "p_ttest", "p_wilcoxon", "p_holm", "wins", "ties", "losses",
)


def load_params():
    if not SELECTED_PARAMS.exists():
        raise FileNotFoundError("Run `python -B -m src.run_validation` first")
    return json.loads(SELECTED_PARAMS.read_text(encoding="utf-8"))


def run_split(dataset, seed, params):
    split = split_root(dataset) / f"seed_{seed}"
    prepare_split(dataset, split, seed)
    rows = run_experiment(dataset, split, results_root(dataset) / "formal" / f"seed_{seed}", seed,
                          cohort="all", params=params)
    return [(dataset, seed, *row) for row in rows]


def paired_test(differences):
    """Paired t-test and Wilcoxon signed-rank test on per-split differences."""
    differences = np.asarray(differences, dtype=np.float64)
    n = len(differences)
    sd = float(np.std(differences, ddof=1))
    half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    if sd == 0:
        t_stat, p_t = (0.0, 1.0) if differences.mean() == 0 else (np.inf * np.sign(differences.mean()), 0.0)
    else:
        t_stat, p_t = stats.ttest_rel(differences, np.zeros(n))
    nonzero = differences[np.abs(differences) > 1e-12]
    p_w = float(stats.wilcoxon(nonzero).pvalue) if len(nonzero) else 1.0
    return float(differences.mean()), sd, float(differences.mean() - half), float(differences.mean() + half), \
        float(t_stat), float(p_t), p_w


def holm(p_values):
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def aggregate(rows, methods=METHOD_NAMES, proposed=PROPOSED):
    lookup = {(d, s, g, m): (users, *values) for d, s, g, m, users, *values in rows}
    datasets = sorted({row[0] for row in rows}, key=lambda d: list(DATASETS).index(d) if d in DATASETS else 0)
    seeds = sorted({row[1] for row in rows})
    summary, significance = [], []
    for dataset in datasets:
        for group in GROUPS:
            if (dataset, seeds[0], group, methods[0]) not in lookup:
                continue
            records = {m: [lookup[dataset, s, group, m] for s in seeds] for m in methods}
            for method in methods:
                counts = [r[0] for r in records[method]]
                cells = []
                for index in range(len(METRICS)):
                    values = [r[index + 1] for r in records[method]]
                    cells += [mean(values), stdev(values)]
                summary.append((dataset, group, method, len(seeds), min(counts), max(counts), *cells))
            for index, metric in enumerate(METRICS):
                family = []
                for baseline in (m for m in methods if m != proposed):
                    if [r[0] for r in records[baseline]] != [r[0] for r in records[proposed]]:
                        raise ValueError(f"Unequal group sizes for {dataset} {group}")
                    differences = [a[index + 1] - b[index + 1]
                                   for a, b in zip(records[proposed], records[baseline])]
                    wins = sum(d > 1e-12 for d in differences)
                    losses = sum(d < -1e-12 for d in differences)
                    family.append([dataset, group, metric, baseline, len(seeds), *paired_test(differences),
                                   wins, len(seeds) - wins - losses, losses])
                adjusted = holm([row[10] for row in family])
                for row, p_adj in zip(family, adjusted):
                    significance.append((*row[:12], float(p_adj), *row[12:]))
    return summary, significance


def write_tables(rows, summary, significance, params):
    FORMAL_ROOT.mkdir(parents=True, exist_ok=True)
    settings = {
        "datasets": {d: DATASETS[d].label for d in sorted({r[0] for r in rows})},
        "test_seeds": SEEDS,
        "validation_seed": params["_protocol"]["validation_seed"],
        "holdout_fraction_target": HOLDOUT_FRACTION,
        "top_k": TOP_K,
        "methods": METHOD_NAMES,
        "proposed": PROPOSED,
        "params": {d: params[d] for d in DATASETS},
        "aggregation": "Mean of split-level macro metrics; sample SD across splits",
        "tests": "Paired over the 10 splits: t-test, Wilcoxon signed-rank; Holm correction over "
                 "the compared methods within each dataset x group x metric",
    }
    tables = (
        ("by_split.csv", BY_SPLIT_FIELDS, rows),
        ("summary.csv", SUMMARY_FIELDS, summary),
        ("significance.csv", SIGNIFICANCE_FIELDS, significance),
    )
    with TemporaryDirectory(dir=FORMAL_ROOT) as directory:
        staging = Path(directory)
        for name, fields, records in tables:
            write_csv(staging / name, fields, records)
            (staging / name).replace(FORMAL_ROOT / name)
        (staging / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
        (staging / "settings.json").replace(FORMAL_ROOT / "settings.json")


def collect_saved_rows():
    rows = []
    for dataset in DATASETS:
        for seed in SEEDS:
            for row in load_rows(results_root(dataset) / "formal" / f"seed_{seed}" / "summary.csv"):
                rows.append((dataset, seed, row["degree_group"], row["method"], int(row["users"]),
                             *(float(row[f"mean_{m}"]) for m in METRICS)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--aggregate-only", action="store_true", help="re-aggregate saved split results")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    params = load_params()
    if not args.aggregate_only:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            pending = {executor.submit(run_split, d, s, params[d]): (d, s) for d in DATASETS for s in SEEDS}
            for job in as_completed(pending):
                dataset, seed = pending[job]
                job.result()
                print(f"{dataset} seed {seed} complete", flush=True)
    rows = collect_saved_rows()
    summary, significance = aggregate(rows)
    write_tables(rows, summary, significance, params)
    ndcg = SUMMARY_FIELDS.index("mean_ndcg_at_10")
    for row in summary:
        if row[2] in ("popularity_tiebreak", "resource_allocation", "ppr", PROPOSED):
            print(f"{row[0]},{row[1]},{row[2]},NDCG@10={row[ndcg]:.4f}")


if __name__ == "__main__":
    main()
