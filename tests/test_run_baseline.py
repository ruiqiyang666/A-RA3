"""Check every score against a brute-force definition on small random graphs."""

import itertools
import math
import random
import unittest

import numpy as np

from src.methods import (
    DEFAULT_PARAMS, METHOD_NAMES, Features, Graph, make_priority, method_keys, rank_block, ranking_metrics,
    top_k_row,
)
from src.run_baseline import summarize


def random_graph(n=30, p=0.15, seed=0):
    rng = random.Random(seed)
    edges = [(a, b) for a, b in itertools.combinations(range(n), 2) if rng.random() < p]
    friends = {u: set() for u in range(n)}
    for a, b in edges:
        friends[a].add(b)
        friends[b].add(a)
    return Graph.from_edges(n, edges), friends


def brute_scores(friends, u, v):
    k = {x: len(f) for x, f in friends.items()}
    common = friends[u] & friends[v]
    paths3 = [(x, y) for x in friends[u] for y in friends[x] if v in friends[y]]
    return {
        "cn": len(common),
        "aa": sum(1 / math.log(k[z]) for z in common),
        "ra": sum(1 / k[z] for z in common),
        "p3": len(paths3),
        "ra3": sum(1 / (k[x] * k[y]) for x, y in paths3),
    }


class ScoreTests(unittest.TestCase):
    def test_vectorised_scores_match_brute_force(self):
        graph, friends = random_graph()
        users = [u for u in friends if friends[u]]
        features = Features(graph, users)
        for row, u in enumerate(users):
            for v in range(graph.n):
                if v == u or v in friends[u]:
                    continue
                expected = brute_scores(friends, u, v)
                for name, value in expected.items():
                    self.assertAlmostEqual(features.get(name)[row, v], value, places=10, msg=(name, u, v))

    def test_combined_scores_follow_their_formulas(self):
        graph, friends = random_graph(seed=1)
        users = [u for u in friends if friends[u]]
        features = Features(graph, users)
        params = dict(DEFAULT_PARAMS)
        lp, _ = method_keys(features, "local_path", params)
        ours, _ = method_keys(features, "adaptive_ra3", params)
        fixed, _ = method_keys(features, "ra_ra3_fixed", params)
        clustering = graph.clustering
        for row, u in enumerate(users):
            for v in range(graph.n):
                if v == u or v in friends[u]:
                    continue
                s = brute_scores(friends, u, v)
                self.assertAlmostEqual(lp[row, v], s["cn"] + params["lp_epsilon"] * s["p3"])
                self.assertAlmostEqual(fixed[row, v], s["ra"] + params["fixed_lambda"] * s["ra3"])
                weight = params["beta"] / (1 + clustering * len(friends[u]))
                self.assertAlmostEqual(ours[row, v], s["ra"] + weight * s["ra3"])

    def test_clustering_is_the_average_local_coefficient(self):
        graph, friends = random_graph(seed=2)
        local = []
        for u, f in friends.items():
            if len(f) > 1:
                links = sum(b in friends[a] for a, b in itertools.combinations(f, 2))
                local.append(links / (len(f) * (len(f) - 1) / 2))
        self.assertAlmostEqual(graph.clustering, sum(local) / len(local))

    def test_ppr_matches_the_closed_form(self):
        graph, _ = random_graph(n=20, p=0.25, seed=3)
        users = [u for u in range(graph.n) if graph.degree[u]]
        params = {**DEFAULT_PARAMS, "ppr_iterations": 300}
        scores, _ = method_keys(Features(graph, users), "ppr", params)
        alpha = params["ppr_restart"]
        P = graph.P.toarray()
        exact = alpha * np.linalg.inv(np.eye(graph.n) - (1 - alpha) * P)
        np.testing.assert_allclose(scores, exact[users], atol=1e-10)

    def test_gate_turns_off_the_three_hop_term_for_high_degree_users(self):
        graph, friends = random_graph(seed=4)
        users = [u for u in friends if friends[u]]
        features = Features(graph, users)
        gated, _ = method_keys(features, "adaptive_ra3", {**DEFAULT_PARAMS, "gate_degree": 3})
        ra = features.get("ra")
        for row, u in enumerate(users):
            if len(friends[u]) > 3:
                np.testing.assert_allclose(gated[row], ra[row])


class RankingTests(unittest.TestCase):
    def test_priority_matches_the_original_pure_python_order(self):
        order = list(range(50))
        random.Random(42).shuffle(order)
        expected = {user: position for position, user in enumerate(order)}
        priority = make_priority(50, 42)
        self.assertEqual({u: int(priority[u]) for u in range(50)}, expected)

    def test_top_k_is_lexicographic_and_excludes_known_friends(self):
        primary = np.array([5, 3, 3, 3, 1, 0, 9], dtype=float)
        secondary = np.array([0, 1, 2, 2, 0, 0, 0], dtype=float)
        priority = np.array([0, 6, 5, 4, 3, 2, 1])
        ranked = top_k_row(primary.copy(), secondary, priority, np.array([6]), k=4)
        self.assertEqual(list(ranked), [0, 2, 3, 1])  # 6 is blocked; ties on secondary go to priority

    def test_rankings_are_deterministic_unique_and_skip_friends(self):
        graph, friends = random_graph(seed=5)
        users = np.array([u for u in friends if friends[u]])
        priority = make_priority(graph.n, 7)
        first, _ = rank_block(graph, users, METHOD_NAMES, priority, k=10)
        second, _ = rank_block(graph, users, METHOD_NAMES, priority, k=10)
        for method in METHOD_NAMES:
            np.testing.assert_array_equal(first[method], second[method])
            for row, u in enumerate(users):
                ranked = set(first[method][row])
                self.assertEqual(len(ranked), 10)
                self.assertFalse(ranked & (friends[u] | {u}))

    def test_two_hop_candidates_precede_others_for_the_tiebreak_methods(self):
        graph = Graph.from_edges(5, [(0, 1), (1, 2), (2, 3), (2, 4)])
        ranked, _ = rank_block(graph, [0], METHOD_NAMES, make_priority(5, 42), k=3)
        for method in ("common_neighbors", "popularity_tiebreak", "three_hop_tiebreak", "resource_allocation"):
            self.assertEqual(ranked[method][0][0], 2)
            self.assertCountEqual(ranked[method][0], [2, 3, 4])

    def test_three_hop_reaches_a_candidate_without_common_friends(self):
        graph = Graph.from_edges(4, [(0, 1), (1, 2), (2, 3)])
        features = Features(graph, [0])
        self.assertEqual(features.get("cn")[0, 3], 0)
        self.assertEqual(features.get("p3")[0, 3], 1)
        self.assertGreater(method_keys(features, "adaptive_ra3")[0][0, 3], 0)


class MetricTests(unittest.TestCase):
    def test_metrics_on_a_hand_computed_list(self):
        ranked = np.array([7, 4, 9, 5, 1, 2, 3, 8, 10, 11])
        metrics = ranking_metrics(ranked, {4, 5, 6})
        self.assertEqual(metrics["hits"], 2)
        self.assertAlmostEqual(metrics["recall"], 2 / 3)
        self.assertEqual(metrics["hit"], 1.0)
        self.assertAlmostEqual(metrics["mrr"], 1 / 2)
        dcg = 1 / math.log2(3) + 1 / math.log2(5)
        ideal = 1 + 1 / math.log2(3) + 1 / math.log2(4)
        self.assertAlmostEqual(metrics["ndcg"], dcg / ideal)
        self.assertEqual(ranking_metrics(ranked, {99})["mrr"], 0.0)

    def test_summary_averages_each_user_equally(self):
        base = {"recall_at_20": 0, "ndcg_at_10": 0, "hit_at_10": 0, "mrr_at_10": 0}
        rows = [
            {"degree_group": "1", "method": "common_neighbors", "recall_at_10": 0.25, **base},
            {"degree_group": "1", "method": "common_neighbors", "recall_at_10": 1.0, **base},
        ]
        summary = summarize(rows, ["common_neighbors"])
        self.assertEqual(summary[0][:4], ("1", "common_neighbors", 2, 0.625))


if __name__ == "__main__":
    unittest.main()
