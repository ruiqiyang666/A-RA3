"""Checks for edge normalization, split integrity, and pilot sampling."""

import csv
import gzip
import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.prepare_data import (
    COLD_START_SEEDS,
    DATASETS,
    GROUPS,
    cold_root,
    cold_start_targets,
    load_dataset_edges,
    PILOT_LIMIT,
    SOURCE_ARCHIVE,
    SPLIT_ROOT,
    count_friends,
    eligible_users,
    read_edges,
    sample_pilot_users,
    split_edges,
)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


class PreparationTests(unittest.TestCase):
    def test_normalizes_undirected_edges(self):
        with TemporaryDirectory() as directory:
            archive = Path(directory) / "toy.txt.gz"
            with gzip.open(archive, "wt", encoding="ascii") as output:
                output.write("# undirected friendships\n1 2\n2 1\n1 2\n2 2\n3 2\n\n")
            self.assertEqual(read_edges(archive), [(1, 2), (2, 3)])

    def test_split_is_disjoint_complete_and_reproducible(self):
        edges = [(i, i + 1) for i in range(10)]
        visible, heldout = split_edges(edges, seed=42)
        self.assertEqual(len(heldout), 2)
        self.assertFalse(set(visible) & set(heldout))
        self.assertEqual(set(visible) | set(heldout), set(edges))
        self.assertEqual(split_edges(edges, seed=42), (visible, heldout))

    def test_groups_depend_on_visible_friend_count(self):
        visible = [(1, 2), (1, 3), (2, 3), (4, 7)] + [(8, u) for u in range(9, 15)]
        heldout = [(1, 4), (4, 5), (6, 8)]
        self.assertEqual(eligible_users(visible, heldout), [
            (1, 2, "2-5", 1),
            (4, 1, "1", 2),
            (8, 6, "6+", 1),
        ])

    def test_sampling_keeps_small_groups_and_caps_large_groups(self):
        rows = [(1, 1, "1", 2), (2, 1, "1", 1)] + [
            (user, 2, "2-5", 1) for user in range(3, 10)
        ]
        sample = sample_pilot_users(rows, seed=42, limit=3)
        self.assertEqual(sample[:2], [(1, 1, "1"), (2, 1, "1")])
        self.assertEqual(len(sample), 5)
        self.assertEqual(sample, sample_pilot_users(rows, seed=42, limit=3))

    def test_saved_facebook_split_matches_the_official_archive(self):
        directory = SPLIT_ROOT / "seed_42"
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        for filename, expected in manifest["split_file_sha256"].items():
            self.assertEqual(hashlib.sha256((directory / filename).read_bytes()).hexdigest(), expected)
        self.assertEqual(hashlib.sha256(SOURCE_ARCHIVE.read_bytes()).hexdigest(), manifest["archive_sha256"])
        raw = read_edges(SOURCE_ARCHIVE)

        def load_edges(filename):
            return [(int(row["source"]), int(row["target"])) for row in read_csv(directory / filename)]

        visible = load_edges("visible_edges.csv")
        heldout = load_edges("heldout_edges.csv")
        self.assertEqual(len(count_friends(raw)), 4039)
        self.assertEqual(len(raw), 88234)
        self.assertEqual(len(heldout), len(raw) // 5)
        self.assertEqual(len(raw), len(visible) + len(heldout))
        self.assertFalse(set(visible) & set(heldout))
        self.assertEqual(set(raw), set(visible) | set(heldout))
        self.assertEqual((visible, heldout), split_edges(raw, seed=42))

    def test_saved_pilot_uses_eligible_users_and_no_answers_column(self):
        directory = SPLIT_ROOT / "seed_42"
        eligible = read_csv(directory / "eligible_users.csv")
        pilot = read_csv(directory / "pilot_users.csv")
        eligible_keys = {row["user_id"]: row for row in eligible}
        self.assertEqual(len(eligible), len(eligible_keys))
        self.assertEqual(len(pilot), len({row["user_id"] for row in pilot}))
        for row in pilot:
            self.assertEqual(set(row), {"user_id", "visible_friends", "degree_group"})
            expected = eligible_keys[row["user_id"]]
            self.assertTrue(all(expected[key] == value for key, value in row.items()))
            self.assertGreaterEqual(int(expected["heldout_friends"]), 1)
        for group in GROUPS:
            self.assertEqual(
                sum(row["degree_group"] == group for row in pilot),
                min(PILOT_LIMIT, sum(row["degree_group"] == group for row in eligible)),
            )

    def test_all_datasets_load_with_contiguous_ids(self):
        for name, spec in DATASETS.items():
            edges = load_dataset_edges(name)
            self.assertEqual(len(edges), spec.edges)
            self.assertEqual(set(count_friends(edges)), set(range(spec.nodes)))
            self.assertTrue(all(a < b for a, b in edges))
        self.assertEqual(load_dataset_edges("facebook"), read_edges(SOURCE_ARCHIVE))

    def test_cold_start_keeps_a_full_random_order_of_each_targets_friends(self):
        edges = [(0, f) for f in range(1, 20)] + [(1, 2), (3, 4)]
        pool, chosen, rows = cold_start_targets(edges, seed=1, min_degree=15, limit=5)
        self.assertEqual((pool, chosen), ([0], [0]))
        order = [friend for user, _, friend in rows if user == 0]
        self.assertCountEqual(order, range(1, 20))
        self.assertEqual(rows, cold_start_targets(edges, seed=1, min_degree=15, limit=5)[2])

    def test_saved_cold_start_orders_match_the_graph(self):
        for name in DATASETS:
            friends = {}
            for a, b in load_dataset_edges(name):
                friends.setdefault(a, set()).add(b)
                friends.setdefault(b, set()).add(a)
            for seed in COLD_START_SEEDS:
                order = {}
                for row in read_csv(cold_root(name) / f"seed_{seed}" / "friend_order.csv"):
                    order.setdefault(int(row["user_id"]), []).append(int(row["friend_id"]))
                for user, listed in order.items():
                    self.assertEqual(set(listed), friends[user])
                    self.assertEqual(len(listed), len(set(listed)))


if __name__ == "__main__":
    unittest.main()
