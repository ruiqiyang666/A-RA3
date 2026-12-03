"""Verify the saved 240-user Facebook pilot against the visible graph and answer key."""

import unittest
from collections import defaultdict
from statistics import mean

from src.methods import METHOD_NAMES
from src.prepare_data import DEFAULT_SEED, GROUPS, SPLIT_ROOT
from src.run_baseline import RESULTS_ROOT, load_edges, load_rows, neighbor_sets


class PilotOutputTests(unittest.TestCase):
    def test_saved_rankings_and_metrics_match_the_split(self):
        split = SPLIT_ROOT / f"seed_{DEFAULT_SEED}"
        result = RESULTS_ROOT / "pilot" / f"seed_{DEFAULT_SEED}"
        n_users = len(load_rows(split / "users.csv"))
        graph = neighbor_sets(n_users, load_edges(split / "visible_edges.csv"))
        answers = neighbor_sets(n_users, load_edges(split / "heldout_edges.csv"))
        pilot = {int(row["user_id"]): row["degree_group"] for row in load_rows(split / "pilot_users.csv")}
        rankings = defaultdict(list)
        for row in load_rows(result / "recommendations.csv"):
            user, candidate = int(row["user_id"]), int(row["candidate_id"])
            self.assertNotEqual(user, candidate)
            self.assertNotIn(candidate, graph[user])
            self.assertEqual(int(row["common_neighbors"]), len(graph[user] & graph[candidate]))
            self.assertEqual(int(row["candidate_visible_friends"]), len(graph[candidate]))
            paths = sum(len(graph[first] & graph[candidate]) for first in graph[user])
            self.assertEqual(int(row["three_hop_paths"]), paths)
            ranking = rankings[user, row["method"]]
            self.assertEqual(int(row["rank"]), len(ranking) + 1)
            ranking.append(candidate)

        keys = {(user, method) for user in pilot for method in METHOD_NAMES}
        self.assertEqual(set(rankings), keys)
        metrics = {(int(r["user_id"]), r["method"]): r for r in load_rows(result / "per_user_metrics.csv.gz")}
        self.assertEqual(set(metrics), keys)
        recall_groups = defaultdict(list)
        for (user, method), ranked in rankings.items():
            self.assertEqual(len(set(ranked)), 10)
            row = metrics[user, method]
            matches = len(answers[user].intersection(ranked))
            self.assertEqual(row["degree_group"], pilot[user])
            self.assertEqual(int(row["heldout_friends"]), len(answers[user]))
            self.assertEqual(int(row["hits_at_10"]), matches)
            self.assertAlmostEqual(float(row["recall_at_10"]), matches / len(answers[user]))
            cn0 = sum(c in answers[user] and not graph[user] & graph[c] for c in ranked)
            self.assertEqual(int(row["hits_cn0_at_10"]), cn0)
            recall_groups[pilot[user], method].append(matches / len(answers[user]))

        summary = load_rows(result / "summary.csv")
        self.assertEqual({(r["degree_group"], r["method"]) for r in summary},
                         {(g, m) for g in GROUPS for m in METHOD_NAMES})
        for row in summary:
            group = recall_groups[row["degree_group"], row["method"]]
            self.assertEqual(int(row["users"]), len(group))
            self.assertAlmostEqual(float(row["mean_recall_at_10"]), mean(group))
