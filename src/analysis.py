"""Mechanism analyses on the saved test splits, plus a runtime benchmark.

* cn0_decomposition.csv - where the extra hits come from: candidates that share a
  friend with the user (CN > 0) versus pure three-hop completions (CN = 0).
* hub_degree.csv - mean visible degree of recommended candidates against the mean
  degree of the true hidden friends (a ratio above 1 means a pull towards hubs).
* runtime.csv - ranking time per user, including A-RA3 gated to low-degree users.
"""

import json
import time
from collections import defaultdict
from statistics import mean

import numpy as np

from src.methods import DEFAULT_PARAMS, METHOD_NAMES, PROPOSED, Graph, make_priority, rank_users
from src.prepare_data import DATASETS, GROUPS, ROOT, split_root, write_csv
from src.run_baseline import load_edges, load_rows, neighbor_sets, evaluate_lists, results_root
from src.run_formal import SEEDS, load_params


ANALYSIS_ROOT = ROOT / "results" / "analysis"
REFERENCE = "popularity_tiebreak"
RUNTIME_SEED = SEEDS[0]
GATE_DEGREE = 5
TIMED = ("common_neighbors", "resource_allocation", "three_hop_tiebreak", PROPOSED, "ppr")


def per_user_rows(dataset):
    for seed in SEEDS:
        yield from load_rows(results_root(dataset) / "formal" / f"seed_{seed}" / "per_user_metrics.csv.gz")


def decomposition_and_degrees():
    cn0_rows, hub_rows = [], []
    for dataset in DATASETS:
        hits = defaultdict(lambda: [0, 0])          # (group, method) -> [all hits, CN=0 hits]
        degrees = defaultdict(lambda: [[], []])      # (group, method) -> [recommended, answers]
        for row in per_user_rows(dataset):
            key = (row["degree_group"], row["method"])
            hits[key][0] += int(row["hits_at_10"])
            hits[key][1] += int(row["hits_cn0_at_10"])
            degrees[key][0].append(float(row["rec_mean_degree"]))
            degrees[key][1].append(float(row["answer_mean_degree"]))
        for group in GROUPS:
            ref_all, ref_cn0 = hits[group, REFERENCE]
            for method in METHOD_NAMES:
                total, cn0 = hits[group, method]
                cn0_rows.append((dataset, group, method, total, cn0, total - cn0,
                                 cn0 / total if total else 0.0, total - ref_all, cn0 - ref_cn0,
                                 (total - cn0) - (ref_all - ref_cn0)))
                rec, answers = degrees[group, method]
                hub_rows.append((dataset, group, method, mean(rec), mean(answers), mean(rec) / mean(answers)))
    write_csv(ANALYSIS_ROOT / "cn0_decomposition.csv", (
        "dataset", "degree_group", "method", "hits", "hits_cn0", "hits_cn_positive", "share_cn0",
        f"extra_hits_vs_{REFERENCE}", "extra_from_cn0", "extra_from_cn_positive",
    ), cn0_rows)
    write_csv(ANALYSIS_ROOT / "hub_degree.csv", (
        "dataset", "degree_group", "method", "recommended_mean_degree", "true_friend_mean_degree",
        "degree_ratio",
    ), hub_rows)


def timed_ranking(graph, users, method, priority, params):
    start = time.perf_counter()
    ranked, common = rank_users(graph, users, [method], priority, params)
    return time.perf_counter() - start, ranked[method], common[method]


def runtime():
    rows = []
    selected = load_params()
    for dataset in DATASETS:
        split = split_root(dataset) / f"seed_{RUNTIME_SEED}"
        n_users = len(load_rows(split / "users.csv"))
        graph = Graph.from_edges(n_users, load_edges(split / "visible_edges.csv"))
        graph.clustering  # graph statistic computed once, outside the timed region
        eligible = load_rows(split / "eligible_users.csv")
        users = np.array(sorted((int(r["user_id"]) for r in eligible), key=lambda u: graph.degree[u]))
        priority = make_priority(n_users, RUNTIME_SEED)
        params = {**DEFAULT_PARAMS, **selected[dataset]}
        answers = neighbor_sets(n_users, load_edges(split / "heldout_edges.csv"))
        variants = [(m, m, params) for m in TIMED]
        variants.append((f"{PROPOSED}_gated", PROPOSED, {**params, "gate_degree": GATE_DEGREE}))
        for name, method, variant_params in variants:
            seconds, ranked, common = timed_ranking(graph, users, method, priority, variant_params)
            ndcg = [evaluate_lists(r, c, answers[u], graph.degree)["ndcg_at_10"]
                    for u, r, c in zip(users, ranked, common)]
            low = graph.degree[users] <= GATE_DEGREE
            rows.append((dataset, name, len(users), seconds, 1000 * seconds / len(users),
                         float(np.mean(ndcg)), float(np.mean(np.asarray(ndcg)[low])),
                         float(np.mean(np.asarray(ndcg)[~low]))))
            print(dataset, name, f"{1000 * seconds / len(users):.2f} ms/user", flush=True)
    write_csv(ANALYSIS_ROOT / "runtime.csv", (
        "dataset", "variant", "users", "seconds", "ms_per_user", "ndcg_at_10_all",
        f"ndcg_at_10_degree_le_{GATE_DEGREE}", f"ndcg_at_10_degree_gt_{GATE_DEGREE}",
    ), rows)


def main():
    ANALYSIS_ROOT.mkdir(parents=True, exist_ok=True)
    decomposition_and_degrees()
    runtime()
    (ANALYSIS_ROOT / "settings.json").write_text(json.dumps({
        "splits": SEEDS, "reference_for_extra_hits": REFERENCE, "runtime_split_seed": RUNTIME_SEED,
        "gate_degree": GATE_DEGREE,
        "runtime_note": "single process, block size 512, time includes scoring and top-20 selection",
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
