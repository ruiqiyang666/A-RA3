"""Rank friend candidates on the visible graph of one split, then evaluate hidden friendships."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np

from src.methods import (
    DEFAULT_PARAMS, LIST_LENGTH, METHOD_NAMES, TOP_K, Graph, make_priority, rank_users,
    ranking_metrics,
)
from src.prepare_data import DEFAULT_SEED, GROUPS, ROOT, split_root, write_csv


RESULTS_ROOT = ROOT / "results" / "facebook"  # kept for the original pilot scripts
METRICS = ("recall_at_10", "ndcg_at_10", "hit_at_10", "mrr_at_10", "recall_at_20")
PER_USER_FIELDS = (
    "user_id", "degree_group", "visible_friends", "heldout_friends", "method",
    "hits_at_10", *METRICS, "hits_cn0_at_10", "rec_mean_degree", "answer_mean_degree",
)
SUMMARY_FIELDS = ("degree_group", "method", "users", *(f"mean_{m}" for m in METRICS))
RECOMMENDATION_FIELDS = (
    "user_id", "method", "rank", "candidate_id", "common_neighbors",
    "candidate_visible_friends", "three_hop_paths",
)


def results_root(dataset):
    return ROOT / "results" / dataset


def load_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def load_edges(path):
    return [(int(row["source"]), int(row["target"])) for row in load_rows(path)]


def neighbor_sets(n_users, edges):
    friends = [set() for _ in range(n_users)]
    for left, right in edges:
        friends[left].add(right)
        friends[right].add(left)
    return friends


def evaluate_lists(ranked, common, answers, degree):
    """Per-user metric dictionary for one ranked list (length LIST_LENGTH)."""
    top = ranked[:TOP_K]
    at_10 = ranking_metrics(ranked, answers, TOP_K)
    at_20 = ranking_metrics(ranked, answers, LIST_LENGTH)
    hit_mask = np.fromiter((c in answers for c in top), bool, count=len(top))
    return {
        "hits_at_10": at_10["hits"],
        "recall_at_10": at_10["recall"],
        "ndcg_at_10": at_10["ndcg"],
        "hit_at_10": at_10["hit"],
        "mrr_at_10": at_10["mrr"],
        "recall_at_20": at_20["recall"],
        "hits_cn0_at_10": int((hit_mask & (common[:TOP_K] == 0)).sum()),
        "rec_mean_degree": float(degree[top].mean()),
        "answer_mean_degree": float(degree[list(answers)].mean()),
    }


def summarize(per_user, methods):
    """Macro average per degree group and method (each user counts once)."""
    groups = defaultdict(list)
    for row in per_user:
        groups[row["degree_group"], row["method"]].append(row)
    summary = []
    for group in GROUPS:
        for method in methods:
            rows = groups.get((group, method))
            if rows:
                summary.append((group, method, len(rows), *(mean(r[m] for r in rows) for m in METRICS)))
    return summary


def evaluate_split(split_directory, seed, methods, params, cohort="all"):
    """Rank every target on the visible graph; only afterwards read the answer key."""
    n_users = len(load_rows(split_directory / "users.csv"))
    visible = load_edges(split_directory / "visible_edges.csv")
    graph = Graph.from_edges(n_users, visible)
    targets = load_rows(split_directory / ("pilot_users.csv" if cohort == "pilot" else "eligible_users.csv"))
    users = np.array([int(row["user_id"]) for row in targets], dtype=np.int64)
    for row in targets:
        if graph.degree[int(row["user_id"])] != int(row["visible_friends"]):
            raise ValueError(f"Visible degree mismatch for user {row['user_id']}")
    ranked, common = rank_users(graph, users, methods, make_priority(n_users, seed), params)

    # The ranking input contains no held-out edges. Read them after ranking is complete.
    heldout = load_edges(split_directory / "heldout_edges.csv")
    if set(visible) & set(heldout):
        raise ValueError("Visible friendships and held-out friendships overlap")
    answers = neighbor_sets(n_users, heldout)
    per_user = []
    for index, target in enumerate(targets):
        user = int(target["user_id"])
        if not answers[user]:
            raise ValueError(f"Evaluation user {user} has no held-out friendships")
        for method in methods:
            per_user.append({
                "user_id": user, "degree_group": target["degree_group"],
                "visible_friends": int(target["visible_friends"]),
                "heldout_friends": len(answers[user]), "method": method,
                **evaluate_lists(ranked[method][index], common[method][index], answers[user], graph.degree),
            })
    return graph, users, ranked, per_user


def recommendation_rows(graph, users, ranked, methods):
    """Top-10 lists with the visible-graph features behind each recommendation."""
    rows = []
    for index, user in enumerate(users):
        friends = graph.neighbors(user)
        two_hop = np.asarray(graph.A[friends].sum(axis=0)).ravel()
        three_hop = np.asarray(two_hop @ graph.A).ravel()
        for method in methods:
            for rank, candidate in enumerate(ranked[method][index][:TOP_K], start=1):
                rows.append((
                    int(user), method, rank, int(candidate), int(two_hop[candidate]),
                    int(graph.degree[candidate]), int(three_hop[candidate]),
                ))
    return rows


def write_gzip_csv(path, fields, rows):
    with gzip.open(path, "wt", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_experiment(dataset, split_directory, destination, seed, cohort="all", params=None,
                   methods=METHOD_NAMES):
    params = {**DEFAULT_PARAMS, **(params or {})}
    graph, users, ranked, per_user = evaluate_split(split_directory, seed, methods, params, cohort)
    summary = summarize(per_user, methods)
    split = json.loads((split_directory / "manifest.json").read_text(encoding="utf-8"))
    metadata = {
        "dataset": dataset,
        "cohort": cohort,
        "split_seed": seed,
        "top_k": TOP_K,
        "methods": list(methods),
        "params": params,
        "visible_clustering": graph.clustering,
        "evaluation_users": len(users),
        "visible_friendships": split["visible_friendships"],
        "heldout_friendships": split["heldout_friendships"],
        "source_sha256": split["archive_sha256"],
        "split_file_sha256": split["split_file_sha256"],
    }
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as directory:
        staging = Path(directory)
        names = ["per_user_metrics.csv.gz", "summary.csv", "run.json"]
        write_gzip_csv(staging / names[0], PER_USER_FIELDS, per_user)
        write_csv(staging / names[1], SUMMARY_FIELDS, summary)
        (staging / names[2]).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        if cohort == "pilot":
            names.append("recommendations.csv")
            write_csv(staging / names[-1], RECOMMENDATION_FIELDS,
                      recommendation_rows(graph, users, ranked, methods))
        for name in names:
            (staging / name).replace(destination / name)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="facebook")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--cohort", choices=("pilot", "all"), default="pilot")
    args = parser.parse_args()
    split = split_root(args.dataset) / f"seed_{args.seed}"
    destination = results_root(args.dataset) / args.cohort / f"seed_{args.seed}"
    selected = ROOT / "results" / "validation" / "selected_params.json"
    params = json.loads(selected.read_text(encoding="utf-8"))[args.dataset] if selected.exists() else None
    print(",".join(SUMMARY_FIELDS))
    for row in run_experiment(args.dataset, split, destination, args.seed, args.cohort, params):
        print(",".join(str(round(v, 6)) if isinstance(v, float) else str(v) for v in row))


if __name__ == "__main__":
    main()
