"""Controlled cold start: the same well-connected users seen with k = 1, 2, 3, 5, 10 friends.

For each target user and each k, only the first k friends in a fixed random order
stay visible; the user's other friendships are hidden and form the answer key; the
rest of the graph is unchanged. The graph-level clustering C used by A-RA3 is
measured on the graph with every target's hidden edges removed, so it never sees
an answer edge.
"""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from statistics import mean, stdev

import numpy as np
from scipy import sparse, stats

from src.methods import METHOD_NAMES, PROPOSED, Graph, adjacency, make_priority, rank_users
from src.prepare_data import (
    COLD_START_KS, COLD_START_SEEDS, DATASETS, ROOT, cold_root, load_dataset_edges, prepare_cold_start,
    write_csv,
)
from src.run_baseline import METRICS, evaluate_lists, load_rows, write_gzip_csv
from src.run_formal import holm, load_params


COLD_ROOT = ROOT / "results" / "cold_start"
PER_USER_FIELDS = (
    "user_id", "k", "heldout_friends", "method", "hits_at_10", *METRICS,
    "hits_cn0_at_10", "rec_mean_degree", "answer_mean_degree",
)
SUMMARY_FIELDS = ("dataset", "k", "method", "seeds", "instances",
                  *(f"{kind}_{m}" for m in METRICS for kind in ("mean", "sd")))
SIGNIFICANCE_FIELDS = ("dataset", "k", "metric", "baseline", "users", "mean_difference",
                       "ci95_low", "ci95_high", "p_wilcoxon", "p_holm", "wins", "ties", "losses")


def edge_matrix(n_users, pairs):
    return adjacency(n_users, pairs) if pairs else sparse.csr_matrix((n_users, n_users))


def run_seed(dataset, seed, params, methods=METHOD_NAMES):
    destination = cold_root(dataset) / f"seed_{seed}"
    prepare_cold_start(dataset, destination, seed)
    edges = load_dataset_edges(dataset)
    n_users = DATASETS[dataset].nodes
    full = adjacency(n_users, edges)
    order = defaultdict(list)
    for row in load_rows(destination / "friend_order.csv"):
        order[int(row["user_id"])].append(int(row["friend_id"]))
    priority = make_priority(n_users, seed)
    rows, clustering = [], {}
    for k in COLD_START_KS:
        hidden = {user: friends[k:] for user, friends in order.items()}
        all_hidden = edge_matrix(n_users, [(u, f) for u, fs in hidden.items() for f in fs])
        clustering[k] = Graph((full - all_hidden.minimum(full)).maximum(0)).clustering
        for user, answers in hidden.items():
            graph = Graph((full - edge_matrix(n_users, [(user, f) for f in answers])).maximum(0))
            graph._clustering = clustering[k]
            if graph.degree[user] != k or set(graph.neighbors(user)) != set(order[user][:k]):
                raise ValueError(f"Visible friends of {user} do not match k={k}")
            ranked, common = rank_users(graph, [user], methods, priority, params)
            answer_set = set(answers)  # read only for scoring the finished lists
            for method in methods:
                rows.append({
                    "user_id": user, "k": k, "heldout_friends": len(answer_set), "method": method,
                    **evaluate_lists(ranked[method][0], common[method][0], answer_set, graph.degree),
                })
    output = COLD_ROOT / dataset / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=True)
    write_gzip_csv(output / "per_user_metrics.csv.gz", PER_USER_FIELDS, rows)
    (output / "run.json").write_text(json.dumps({
        "dataset": dataset, "seed": seed, "targets": len(order), "ks": COLD_START_KS,
        "visible_clustering_by_k": clustering, "params": params, "methods": list(methods),
    }, indent=2) + "\n", encoding="utf-8")
    return dataset, seed


def bootstrap_ci(values, seed=0, draws=2000):
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    means = values[rng.integers(0, len(values), (draws, len(values)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def aggregate(datasets=DATASETS, seeds=COLD_START_SEEDS, methods=METHOD_NAMES):
    summary, significance = [], []
    for dataset in datasets:
        per_seed = defaultdict(list)       # (k, method, seed) -> metric dicts
        per_user = defaultdict(list)       # (k, method, user) -> metric dicts over seeds
        for seed in seeds:
            for row in load_rows(COLD_ROOT / dataset / f"seed_{seed}" / "per_user_metrics.csv.gz"):
                values = {m: float(row[m]) for m in METRICS}
                key = (int(row["k"]), row["method"])
                per_seed[(*key, seed)].append(values)
                per_user[(*key, int(row["user_id"]))].append(values)
        for k in COLD_START_KS:
            for method in methods:
                cells = []
                for metric in METRICS:
                    split_means = [mean(v[metric] for v in per_seed[k, method, s]) for s in seeds]
                    cells += [mean(split_means), stdev(split_means)]
                instances = sum(len(per_seed[k, method, s]) for s in seeds)
                summary.append((dataset, k, method, len(seeds), instances, *cells))
            users = sorted({u for (kk, m, u) in per_user if kk == k and m == PROPOSED})
            for metric in METRICS:
                ours = np.array([mean(v[metric] for v in per_user[k, PROPOSED, u]) for u in users])
                family = []
                for baseline in (m for m in methods if m != PROPOSED):
                    other = np.array([mean(v[metric] for v in per_user[k, baseline, u]) for u in users])
                    diff = ours - other
                    nonzero = diff[np.abs(diff) > 1e-12]
                    p = float(stats.wilcoxon(nonzero).pvalue) if len(nonzero) else 1.0
                    family.append([dataset, k, metric, baseline, len(users), float(diff.mean()),
                                   *bootstrap_ci(diff), p, int((diff > 1e-12).sum()),
                                   int((np.abs(diff) <= 1e-12).sum()), int((diff < -1e-12).sum())])
                for row, p_adj in zip(family, holm([r[8] for r in family])):
                    significance.append((*row[:9], float(p_adj), *row[9:]))
    write_csv(COLD_ROOT / "summary.csv", SUMMARY_FIELDS, summary)
    write_csv(COLD_ROOT / "significance.csv", SIGNIFICANCE_FIELDS, significance)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    params = load_params()
    if not args.aggregate_only:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            jobs = [executor.submit(run_seed, d, s, params[d]) for d in DATASETS for s in COLD_START_SEEDS]
            for job in as_completed(jobs):
                print("%s seed %d complete" % job.result(), flush=True)
    ndcg = SUMMARY_FIELDS.index("mean_ndcg_at_10")
    for row in aggregate():
        if row[2] in ("popularity_tiebreak", "resource_allocation", "ppr", PROPOSED):
            print(f"{row[0]},k={row[1]},{row[2]},NDCG@10={row[ndcg]:.4f}")


if __name__ == "__main__":
    main()
