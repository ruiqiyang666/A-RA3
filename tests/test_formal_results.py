"""Check that the saved test-split, cold-start and validation results are complete and recompute."""

import json
import unittest
from collections import defaultdict
from statistics import mean, stdev

from scipy import stats

from src.methods import METHOD_NAMES, PROPOSED
from src.prepare_data import COLD_START_KS, COLD_START_SEEDS, DATASETS, GROUPS, VALIDATION_SEED, cold_root, split_root
from src.run_baseline import METRICS, load_rows, results_root
from src.run_cold_start import COLD_ROOT
from src.run_formal import FORMAL_ROOT, SEEDS, SELECTED_PARAMS, aggregate, holm
from src.run_validation import GRID, VALIDATION_ROOT, select


class AggregationUnitTests(unittest.TestCase):
    def test_paired_tests_count_wins_ties_and_losses(self):
        rows = []
        for seed, delta in enumerate((0.25, 0.0, -0.25, 0.1, 0.2), start=1):
            for method in ("a", "b"):
                value = 0.5 + (delta if method == "b" else 0.0)
                rows.append(("toy", seed, "1", method, 12, *([value] * len(METRICS))))
        _, significance = aggregate(rows, methods=("a", "b"), proposed="b")
        row = significance[0]
        self.assertAlmostEqual(row[5], mean([0.25, 0.0, -0.25, 0.1, 0.2]))
        self.assertEqual(row[-3:], (3, 1, 1))

    def test_holm_adjustment(self):
        self.assertEqual(list(holm([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])


class FormalResultTests(unittest.TestCase):
    def test_every_split_is_distinct_complete_and_tuned_only_on_validation(self):
        selected = json.loads(SELECTED_PARAMS.read_text(encoding="utf-8"))
        for dataset in DATASETS:
            fingerprints = set()
            for seed in SEEDS:
                self.assertNotEqual(seed, VALIDATION_SEED)
                split = split_root(dataset) / f"seed_{seed}"
                result = results_root(dataset) / "formal" / f"seed_{seed}"
                manifest = json.loads((split / "manifest.json").read_text(encoding="utf-8"))
                run = json.loads((result / "run.json").read_text(encoding="utf-8"))
                self.assertEqual((run["dataset"], run["split_seed"], run["cohort"]), (dataset, seed, "all"))
                self.assertEqual(run["split_file_sha256"], manifest["split_file_sha256"])
                for key, value in selected[dataset].items():
                    self.assertEqual(run["params"][key], value)
                fingerprints.add(run["split_file_sha256"]["heldout_edges.csv"])
                eligible = {int(r["user_id"]): r["degree_group"] for r in load_rows(split / "eligible_users.csv")}
                metrics = load_rows(result / "per_user_metrics.csv.gz")
                self.assertEqual({(int(r["user_id"]), r["method"]) for r in metrics},
                                 {(u, m) for u in eligible for m in METHOD_NAMES})
                groups = defaultdict(list)
                for row in metrics:
                    self.assertEqual(row["degree_group"], eligible[int(row["user_id"])])
                    self.assertAlmostEqual(float(row["recall_at_10"]),
                                           int(row["hits_at_10"]) / int(row["heldout_friends"]))
                    self.assertLessEqual(int(row["hits_cn0_at_10"]), int(row["hits_at_10"]))
                    groups[row["degree_group"], row["method"]].append(row)
                for row in load_rows(result / "summary.csv"):
                    users = groups[row["degree_group"], row["method"]]
                    self.assertEqual(int(row["users"]), len(users))
                    for metric in METRICS:
                        self.assertAlmostEqual(float(row[f"mean_{metric}"]), mean(float(u[metric]) for u in users))
            self.assertEqual(len(fingerprints), len(SEEDS))

    def test_aggregates_and_tests_recompute_from_split_summaries(self):
        observed = {}
        for dataset in DATASETS:
            for seed in SEEDS:
                for row in load_rows(results_root(dataset) / "formal" / f"seed_{seed}" / "summary.csv"):
                    observed[dataset, seed, row["degree_group"], row["method"]] = row
        by_split = load_rows(FORMAL_ROOT / "by_split.csv")
        self.assertEqual(len(by_split), len(observed))
        for row in by_split:
            source = observed[row["dataset"], int(row["seed"]), row["degree_group"], row["method"]]
            self.assertEqual(row["users"], source["users"])
            for metric in METRICS:
                self.assertAlmostEqual(float(row[metric]), float(source[f"mean_{metric}"]))
        summary = load_rows(FORMAL_ROOT / "summary.csv")
        self.assertEqual(len(summary), len(DATASETS) * len(GROUPS) * len(METHOD_NAMES))
        for row in summary:
            values = [float(observed[row["dataset"], s, row["degree_group"], row["method"]]["mean_ndcg_at_10"])
                      for s in SEEDS]
            self.assertAlmostEqual(float(row["mean_ndcg_at_10"]), mean(values))
            self.assertAlmostEqual(float(row["sd_ndcg_at_10"]), stdev(values))
        significance = load_rows(FORMAL_ROOT / "significance.csv")
        self.assertEqual(len(significance), len(DATASETS) * len(GROUPS) * len(METRICS) * (len(METHOD_NAMES) - 1))
        for row in significance:
            metric = f"mean_{row['metric']}"
            diffs = [float(observed[row["dataset"], s, row["degree_group"], PROPOSED][metric])
                     - float(observed[row["dataset"], s, row["degree_group"], row["baseline"]][metric]) for s in SEEDS]
            self.assertAlmostEqual(float(row["mean_difference"]), mean(diffs))
            if stdev(diffs) > 0:
                self.assertAlmostEqual(float(row["p_ttest"]), stats.ttest_1samp(diffs, 0).pvalue)
            self.assertGreaterEqual(float(row["p_holm"]) + 1e-12, float(row["p_ttest"]))


class ColdStartTests(unittest.TestCase):
    def test_every_target_is_seen_at_every_k_with_the_rest_hidden(self):
        for dataset in DATASETS:
            for seed in COLD_START_SEEDS:
                order = defaultdict(list)
                for row in load_rows(cold_root(dataset) / f"seed_{seed}" / "friend_order.csv"):
                    order[int(row["user_id"])].append(int(row["friend_id"]))
                rows = load_rows(COLD_ROOT / dataset / f"seed_{seed}" / "per_user_metrics.csv.gz")
                self.assertEqual(len(rows), len(order) * len(COLD_START_KS) * len(METHOD_NAMES))
                for row in rows:
                    friends = order[int(row["user_id"])]
                    self.assertGreaterEqual(len(friends), 15)
                    self.assertEqual(int(row["heldout_friends"]), len(friends) - int(row["k"]))

    def test_cold_start_summary_recomputes(self):
        summary = load_rows(COLD_ROOT / "summary.csv")
        self.assertEqual(len(summary), len(DATASETS) * len(COLD_START_KS) * len(METHOD_NAMES))
        dataset = next(iter(DATASETS))
        per_seed = defaultdict(list)
        for seed in COLD_START_SEEDS:
            for row in load_rows(COLD_ROOT / dataset / f"seed_{seed}" / "per_user_metrics.csv.gz"):
                per_seed[int(row["k"]), row["method"], seed].append(float(row["ndcg_at_10"]))
        for row in summary:
            if row["dataset"] == dataset:
                means = [mean(per_seed[int(row["k"]), row["method"], s]) for s in COLD_START_SEEDS]
                self.assertAlmostEqual(float(row["mean_ndcg_at_10"]), mean(means))


class ValidationTests(unittest.TestCase):
    def test_selected_parameters_are_the_validation_optimum(self):
        rows = [(r["dataset"], r["method"], r["parameter"], float(r["value"]), r["degree_group"], int(r["users"]),
                 float(r["mean_recall_at_10"]), float(r["mean_ndcg_at_10"]))
                for r in load_rows(VALIDATION_ROOT / "grid.csv")]
        self.assertEqual(len(rows), len(DATASETS) * len(GROUPS) * sum(len(v) for _, _, v, _ in GRID))
        selected, _ = select(rows)
        saved = json.loads(SELECTED_PARAMS.read_text(encoding="utf-8"))
        for dataset in DATASETS:
            self.assertEqual(saved[dataset], selected[dataset])
        self.assertEqual(saved["_protocol"]["validation_seed"], VALIDATION_SEED)


if __name__ == "__main__":
    unittest.main()
