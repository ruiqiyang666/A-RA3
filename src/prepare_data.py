"""Prepare reproducible friendship splits for the three SNAP graphs.

Two kinds of split are produced:

* random split: hide 20% of all edges (``data/baseline/<dataset>/seed_<s>``);
* controlled cold start: pick users with many true friends, keep only k of them
  visible and hide the rest (``data/cold_start/<dataset>/seed_<s>``).
"""

import argparse
import csv
import gzip
import hashlib
import io
import json
import random
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple


ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = ROOT / "data" / "raw"
DEFAULT_SEED = 42
VALIDATION_SEED = 42
TEST_SEEDS = tuple(range(52, 62))
PILOT_LIMIT = 100
HOLDOUT_FRACTION = 0.2
GROUPS = ("1", "2-5", "6+")
COLD_START_KS = (1, 2, 3, 5, 10)
COLD_START_MIN_DEGREE = 15
COLD_START_MAX_USERS = 400
COLD_START_SEEDS = (52, 53, 54)
EDGE_FIELDS = ("source", "target")
USER_FIELDS = ("user_id", "visible_friends", "degree_group")
ELIGIBLE_FIELDS = (*USER_FIELDS, "heldout_friends")


class Dataset(NamedTuple):
    label: str
    page: str
    url: str
    archive: str
    member: str  # CSV inside a zip archive; empty for whitespace-separated .txt.gz
    nodes: int
    edges: int


DATASETS = {
    "facebook": Dataset(
        "SNAP Facebook (ego networks)", "https://snap.stanford.edu/data/ego-Facebook.html",
        "https://snap.stanford.edu/data/facebook_combined.txt.gz", "facebook_combined.txt.gz",
        "", 4039, 88234,
    ),
    "lastfm": Dataset(
        "SNAP LastFM Asia (social)", "https://snap.stanford.edu/data/feather-lastfm-social.html",
        "https://snap.stanford.edu/data/lastfm_asia.zip", "lastfm_asia.zip",
        "lasftm_asia/lastfm_asia_edges.csv", 7624, 27806,
    ),
    "grqc": Dataset(
        "SNAP ca-GrQc (co-authorship)", "https://snap.stanford.edu/data/ca-GrQc.html",
        "https://snap.stanford.edu/data/ca-GrQc.txt.gz", "ca-GrQc.txt.gz",
        "", 5241, 14484,
    ),
}
# Kept for the original single-dataset scripts and tests.
SOURCE_PAGE = DATASETS["facebook"].page
SOURCE_URL = DATASETS["facebook"].url
SOURCE_ARCHIVE = RAW_ROOT / DATASETS["facebook"].archive


def split_root(dataset):
    return ROOT / "data" / "baseline" / dataset


def cold_root(dataset):
    return ROOT / "data" / "cold_start" / dataset


SPLIT_ROOT = split_root("facebook")


def archive_path(dataset):
    return RAW_ROOT / DATASETS[dataset].archive


def download_source(path, url=SOURCE_URL):
    """Keep the official archive in the local cache."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as response:
        payload = response.read()
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary_file = Path(directory) / path.name
        temporary_file.write_bytes(payload)
        temporary_file.replace(path)


def _normalize(pairs):
    edges = set()
    for left, right in pairs:
        if left != right:
            edges.add((min(left, right), max(left, right)))
    return edges


def read_edges(path, member=""):
    """Normalize each undirected friendship to a unique pair of distinct IDs."""
    if member:
        with zipfile.ZipFile(path) as archive, archive.open(member) as raw:
            rows = csv.reader(io.TextIOWrapper(raw, encoding="ascii"))
            next(rows)
            return sorted(_normalize((int(a), int(b)) for a, b in rows))
    with gzip.open(path, "rt", encoding="ascii") as source:
        pairs = (
            tuple(map(int, line.split()[:2])) for line in source
            if line.strip() and not line.startswith("#")
        )
        return sorted(_normalize(pairs))


def load_dataset_edges(dataset):
    """Read a dataset and relabel nodes to 0..n-1 in sorted original-ID order."""
    spec = DATASETS[dataset]
    path = archive_path(dataset)
    download_source(path, spec.url)
    edges = read_edges(path, spec.member)
    nodes = sorted(count_friends(edges))
    if (len(nodes), len(edges)) != (spec.nodes, spec.edges):
        raise ValueError(f"Unexpected {dataset} graph: {len(nodes)} users, {len(edges)} edges")
    index = {node: position for position, node in enumerate(nodes)}
    return sorted((index[a], index[b]) for a, b in edges)


def split_edges(edges, seed):
    """Hide one fifth of the normalized edges using a fixed random split."""
    shuffled = list(edges)
    random.Random(seed).shuffle(shuffled)
    split = len(shuffled) // 5
    return sorted(shuffled[split:]), sorted(shuffled[:split])


def count_friends(edges):
    return Counter(user for edge in edges for user in edge)


def degree_group(degree):
    return "1" if degree == 1 else "2-5" if degree <= 5 else "6+"


def eligible_users(visible, heldout):
    """Group users with at least one visible friend and one hidden friendship."""
    visible_friends = count_friends(visible)
    heldout_friends = count_friends(heldout)
    rows = []
    for user, count in sorted(heldout_friends.items()):
        degree = visible_friends[user]
        if degree:
            rows.append((user, degree, degree_group(degree), count))
    return rows


def sample_pilot_users(eligible, seed, limit=PILOT_LIMIT):
    """Sample evaluation users by visible degree and keep the observed graph intact."""
    rng = random.Random(seed)
    selected = []
    for group in GROUPS:
        users = [row[:len(USER_FIELDS)] for row in eligible if row[2] == group]
        selected.extend(rng.sample(users, min(len(users), limit)))
    return sorted(selected)


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_bundle(destination, tables, manifest):
    """Write CSV tables and a manifest with their checksums atomically per file."""
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as directory:
        staging = Path(directory)
        manifest["split_file_sha256"] = {}
        for name, fields, rows in tables:
            write_csv(staging / name, fields, rows)
            manifest["split_file_sha256"][name] = sha256(staging / name)
            (staging / name).replace(destination / name)
        summary = staging / "manifest.json"
        summary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        summary.replace(destination / summary.name)
    return manifest


def source_info(dataset, edges):
    spec = DATASETS[dataset]
    path = archive_path(dataset)
    n_users = spec.nodes
    return {
        "dataset": dataset,
        "label": spec.label,
        "source_page": spec.page,
        "source_file": spec.url,
        "archive_bytes": path.stat().st_size,
        "archive_sha256": sha256(path),
        "node_ids": "relabelled to 0..n-1 in sorted original-ID order",
        "nodes": n_users,
        "unique_friendships": len(edges),
        "average_degree": 2 * len(edges) / n_users,
        "density": 2 * len(edges) / (n_users * (n_users - 1)),
    }


def prepare_split(dataset, destination, seed):
    edges = load_dataset_edges(dataset)
    visible, heldout = split_edges(edges, seed)
    eligible = eligible_users(visible, heldout)
    pilot = sample_pilot_users(eligible, seed)
    eligible_counts = Counter(row[2] for row in eligible)
    pilot_counts = Counter(row[2] for row in pilot)
    manifest = {
        **source_info(dataset, edges),
        "split": "random",
        "seed": seed,
        "holdout_fraction_target": HOLDOUT_FRACTION,
        "visible_friendships": len(visible),
        "heldout_friendships": len(heldout),
        "eligible_users_by_visible_degree": {group: eligible_counts[group] for group in GROUPS},
        "pilot_users_by_visible_degree": {group: pilot_counts[group] for group in GROUPS},
        "pilot_limit_per_group": PILOT_LIMIT,
        "pilot_users_total": len(pilot),
    }
    users = ((user,) for user in range(DATASETS[dataset].nodes))
    return write_bundle(destination, (
        ("users.csv", ("user_id",), users),
        ("visible_edges.csv", EDGE_FIELDS, visible),
        ("heldout_edges.csv", EDGE_FIELDS, heldout),
        ("eligible_users.csv", ELIGIBLE_FIELDS, eligible),
        ("pilot_users.csv", USER_FIELDS, pilot),
    ), manifest)


def cold_start_targets(edges, seed, min_degree=COLD_START_MIN_DEGREE, limit=COLD_START_MAX_USERS):
    """Pick well-connected users and fix a random order of each one's friends.

    For every k the first k friends in that order stay visible, so the visible
    sets are nested and the same users are compared at every k.
    """
    rng = random.Random(seed)
    friends = {}
    for left, right in edges:
        friends.setdefault(left, []).append(right)
        friends.setdefault(right, []).append(left)
    pool = sorted(user for user, others in friends.items() if len(others) >= min_degree)
    chosen = sorted(rng.sample(pool, min(limit, len(pool))))
    rows = []
    for user in chosen:
        order = sorted(friends[user])
        rng.shuffle(order)
        rows.extend((user, position, friend) for position, friend in enumerate(order))
    return pool, chosen, rows


def prepare_cold_start(dataset, destination, seed):
    edges = load_dataset_edges(dataset)
    pool, chosen, rows = cold_start_targets(edges, seed)
    manifest = {
        **source_info(dataset, edges),
        "split": "controlled cold start",
        "seed": seed,
        "visible_friends_k": COLD_START_KS,
        "min_true_degree": COLD_START_MIN_DEGREE,
        "qualifying_users": len(pool),
        "target_users": len(chosen),
        "protocol": (
            "For each target and each k, the first k friends in friend_order.csv stay visible, "
            "the target's other edges are hidden, and the rest of the graph is unchanged."
        ),
    }
    return write_bundle(destination, (
        ("friend_order.csv", ("user_id", "position", "friend_id"), rows),
    ), manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="facebook")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--cold-start", action="store_true")
    args = parser.parse_args()
    if args.cold_start:
        destination = cold_root(args.dataset) / f"seed_{args.seed}"
        summary = prepare_cold_start(args.dataset, destination, args.seed)
    else:
        destination = split_root(args.dataset) / f"seed_{args.seed}"
        summary = prepare_split(args.dataset, destination, args.seed)
    print(destination)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
