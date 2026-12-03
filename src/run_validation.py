"""Select hyperparameters on the validation split (seed 42) before any test split is run.

Objective: macro NDCG@10, i.e. the plain average over the three degree groups, so
the small low-degree groups weigh as much as the large 6+ group.

* Baselines (Local Path epsilon, PPR restart) are tuned per dataset, which is the
  favourable setting for them.
* The three-hop weights of the ablations and of A-RA3 use one global value, the
  one with the best objective averaged over the three datasets.
"""

import json
from collections import defaultdict
from statistics import mean

import numpy as np

from src.methods import (
    DEFAULT_PARAMS, TOP_K, Features, Graph, make_priority, method_keys, ranking_metrics, top_k_row,
)
from src.prepare_data import DATASETS, GROUPS, ROOT, VALIDATION_SEED, prepare_split, split_root, write_csv
from src.run_baseline import load_edges, load_rows, neighbor_sets


VALIDATION_ROOT = ROOT / "results" / "validation"
GRID = (
    # (method, parameter, values, scope)
    ("local_path", "lp_epsilon", (0.001, 0.01, 0.1), "dataset"),
    ("ppr", "ppr_restart", (0.05, 0.15, 0.3, 0.5), "dataset"),
    ("ra_ra3_fixed", "fixed_lambda", (0.1, 0.3, 1.0, 3.0), "global"),
    ("ra_ra3_degree", "degree_beta", (0.3, 1.0, 3.0, 10.0), "global"),
    ("adaptive_ra3", "beta", (0.3, 1.0, 2.0, 3.0, 5.0, 10.0), "global"),
)
GRID_FIELDS = ("dataset", "method", "parameter", "value", "degree_group", "users",
               "mean_recall_at_10", "mean_ndcg_at_10")


def grid_scores(dataset, block_size=512):
    split = split_root(dataset) / f"seed_{VALIDATION_SEED}"
    if not (split / "manifest.json").exists():
        prepare_split(dataset, split, VALIDATION_SEED)
    n_users = len(load_rows(split / "users.csv"))
    graph = Graph.from_edges(n_users, load_edges(split / "visible_edges.csv"))
    eligible = load_rows(split / "eligible_users.csv")
    users = np.array([int(row["user_id"]) for row in eligible])
    groups = [row["degree_group"] for row in eligible]
    priority = make_priority(n_users, VALIDATION_SEED)
    variants = [(m, key, v) for m, key, values, _ in GRID for v in values]
    lists = {variant: [] for variant in variants}
    for start in range(0, len(users), block_size):
        block = users[start:start + block_size]
        features = Features(graph, block)
        for method, key, value in variants:
            primary, secondary = method_keys(features, method, {**DEFAULT_PARAMS, key: value})
            for row, user in enumerate(block):
                blocked = np.append(graph.neighbors(user), user)
                lists[method, key, value].append(top_k_row(
                    np.array(primary[row], dtype=np.float64),
                    None if secondary is None else secondary[row], priority, blocked, TOP_K,
                ))
    # Answer edges are read only after every list has been produced.
    answers = neighbor_sets(n_users, load_edges(split / "heldout_edges.csv"))
    rows = []
    for (method, key, value), ranked in lists.items():
        by_group = defaultdict(list)
        for user, group, ranking in zip(users, groups, ranked):
            by_group[group].append(ranking_metrics(ranking, answers[user]))
        for group in GROUPS:
            metrics = by_group[group]
            rows.append((dataset, method, key, value, group, len(metrics),
                         mean(m["recall"] for m in metrics), mean(m["ndcg"] for m in metrics)))
    return rows


def select(rows):
    objective = defaultdict(list)  # (dataset, key, value) -> per-group NDCG
    for dataset, _, key, value, _, _, _, ndcg in rows:
        objective[dataset, key, value].append(ndcg)
    selected = {dataset: dict(DEFAULT_PARAMS) for dataset in DATASETS}
    table = {}
    for _, key, values, scope in GRID:
        per_dataset = {d: {v: mean(objective[d, key, v]) for v in values} for d in DATASETS}
        if scope == "dataset":
            for dataset, scores in per_dataset.items():
                selected[dataset][key] = max(values, key=lambda v: (scores[v], -values.index(v)))
        else:
            overall = {v: mean(per_dataset[d][v] for d in DATASETS) for v in values}
            best = max(values, key=lambda v: (overall[v], -values.index(v)))
            for dataset in DATASETS:
                selected[dataset][key] = best
        table[key] = per_dataset
    return selected, table


def main():
    rows = [row for dataset in DATASETS for row in grid_scores(dataset)]
    selected, table = select(rows)
    VALIDATION_ROOT.mkdir(parents=True, exist_ok=True)
    write_csv(VALIDATION_ROOT / "grid.csv", GRID_FIELDS, rows)
    payload = {
        **selected,
        "_protocol": {
            "validation_seed": VALIDATION_SEED,
            "objective": "macro NDCG@10 over degree groups 1, 2-5, 6+",
            "per_dataset_parameters": [key for _, key, _, scope in GRID if scope == "dataset"],
            "global_parameters": [key for _, key, _, scope in GRID if scope == "global"],
            "objective_by_value": table,
        },
    }
    (VALIDATION_ROOT / "selected_params.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    for dataset in DATASETS:
        print(dataset, {key: selected[dataset][key] for _, key, _, _ in GRID})


if __name__ == "__main__":
    main()
