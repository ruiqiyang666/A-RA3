"""Link-prediction scores for friend recommendation on the visible graph.

Every method scores all users for a block of target users at once, using sparse
matrix products. Ranking is lexicographic: (primary score, optional secondary
score, fixed random priority), so ties are broken identically for all methods.

Notation for a target u and candidate v (A = visible adjacency, k = degree):

* CN   = sum_x a_ux a_xv                       (two-hop paths)
* RA2  = sum_x a_ux a_xv / k_x                 (resource allocation)
* P3   = sum_{x,y} a_ux a_xy a_yv              (raw three-hop paths)
* RA3  = sum_{x,y} a_ux a_xy a_yv / (k_x k_y)  (three-hop resource allocation)

Proposed A-RA3 (clustering-adaptive three-hop resource allocation):

    score(u, v) = RA2(u, v) + beta / (1 + C * k_u) * RA3(u, v)

C is the average clustering coefficient of the visible graph, so C * k_u is
roughly the number of common friends a hidden true friend is expected to share
with u. The three-hop weight is therefore large when two-hop evidence is
expected to be scarce (few known friends, or a weakly clustered graph) and
fades as that evidence grows. RA2 and RA3 both spread a total resource of k_u
from u, so beta is a scale-free weight; one global beta is used for all graphs.
"""

import random
from typing import NamedTuple

import numpy as np
from scipy import sparse


TOP_K = 10
LIST_LENGTH = 20  # kept so that Recall@20 can be reported as a K-sensitivity check
# Defaults only; run_validation.py selects the values used in the test splits.
DEFAULT_PARAMS = {
    "lp_epsilon": 0.01,      # Local Path: A^2 + epsilon * A^3
    "ppr_restart": 0.15,     # Personalized PageRank restart probability
    "ppr_iterations": 40,
    "fixed_lambda": 1.0,     # ablation: RA2 + lambda * RA3 with a constant lambda
    "degree_beta": 3.0,      # ablation: RA2 + beta / k_u * RA3 (degree only, no clustering)
    "beta": 3.0,             # proposed: RA2 + beta / (1 + C k_u) * RA3
    "gate_degree": 0,        # proposed, efficiency variant: skip RA3 when k_u > gate (0 = never skip)
}


class Method(NamedTuple):
    name: str
    label: str
    family: str


METHODS = (
    Method("common_neighbors", "Common neighbors (CN)", "baseline"),
    Method("popularity_tiebreak", "CN + popularity tiebreak", "baseline"),
    Method("three_hop_tiebreak", "CN + raw 3-hop tiebreak", "baseline"),
    Method("adamic_adar", "Adamic-Adar", "baseline"),
    Method("resource_allocation", "Resource Allocation (RA)", "baseline"),
    Method("local_path", "Local Path (A² + εA³)", "baseline"),
    Method("ppr", "Personalized PageRank", "baseline"),
    Method("ra3_tiebreak", "RA + RA3 tiebreak", "ablation"),
    Method("ra_ra3_fixed", "RA + λ·RA3, fixed λ", "ablation"),
    Method("ra_ra3_degree", "RA + β/k·RA3", "ablation"),
    Method("adaptive_ra3", "A-RA3 (ours)", "proposed"),
)
METHOD_NAMES = tuple(method.name for method in METHODS)
LABELS = {method.name: method.label for method in METHODS}
PROPOSED = "adaptive_ra3"
ORIGINAL_METHODS = ("common_neighbors", "popularity_tiebreak", "three_hop_tiebreak")
BASELINES = tuple(m.name for m in METHODS if m.family == "baseline")
ABLATION_LADDER = (
    "three_hop_tiebreak", "ra3_tiebreak", "ra_ra3_fixed", "ra_ra3_degree", "adaptive_ra3",
)


def adjacency(n_users, edges):
    """Symmetric 0/1 CSR adjacency matrix."""
    edges = np.asarray(list(edges), dtype=np.int64).reshape(-1, 2)
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    data = np.ones(len(rows))
    return sparse.csr_matrix((data, (rows, cols)), shape=(n_users, n_users))


class Graph:
    """Visible graph plus the degree-weighted copies the scores need."""

    def __init__(self, matrix):
        self.A = sparse.csr_matrix(matrix, dtype=np.float64)
        self.A.eliminate_zeros()
        self.n = self.A.shape[0]
        self.degree = np.asarray(self.A.sum(axis=1)).ravel()
        inverse = np.divide(1.0, self.degree, out=np.zeros(self.n), where=self.degree > 0)
        log_inverse = np.divide(
            1.0, np.log(np.maximum(self.degree, 1)), out=np.zeros(self.n), where=self.degree > 1
        )
        self.A_ra = self.A.multiply(inverse[:, None]).tocsr()      # row x scaled by 1/k_x
        self.A_aa = self.A.multiply(log_inverse[:, None]).tocsr()  # row x scaled by 1/log k_x
        self.P = self.A_ra                                          # random-walk matrix D^-1 A
        self._clustering = None

    @classmethod
    def from_edges(cls, n_users, edges):
        return cls(adjacency(n_users, edges))

    @property
    def clustering(self):
        """Average local clustering coefficient over users with at least two friends."""
        if self._clustering is None:
            triangles = np.asarray((self.A @ self.A).multiply(self.A).sum(axis=1)).ravel() / 2
            mask = self.degree > 1
            pairs = self.degree[mask] * (self.degree[mask] - 1) / 2
            self._clustering = float(np.mean(triangles[mask] / pairs)) if mask.any() else 0.0
        return self._clustering

    def neighbors(self, user):
        start, end = self.A.indptr[user], self.A.indptr[user + 1]
        return self.A.indices[start:end]


class Features:
    """Lazily computed score matrices for one block of target users."""

    def __init__(self, graph, users):
        self.graph = graph
        self.users = np.asarray(users)
        self.rows = graph.A[self.users]
        self.cache = {}

    def get(self, name):
        if name not in self.cache:
            self.cache[name] = getattr(self, "_" + name)()
        return self.cache[name]

    def _cn(self):
        return (self.rows @ self.graph.A).toarray()

    def _p3(self):
        return np.asarray(self.get("cn") @ self.graph.A)

    def _aa(self):
        return (self.rows @ self.graph.A_aa).toarray()

    def _ra(self):
        return (self.rows @ self.graph.A_ra).toarray()

    def _ra3(self):
        return np.asarray(self.get("ra") @ self.graph.A_ra)

    def _popularity(self):
        return np.broadcast_to(self.graph.degree, (len(self.users), self.graph.n))

    def _ppr(self, restart=None, iterations=None):
        restart = DEFAULT_PARAMS["ppr_restart"] if restart is None else restart
        iterations = DEFAULT_PARAMS["ppr_iterations"] if iterations is None else iterations
        start = np.zeros((len(self.users), self.graph.n))
        start[np.arange(len(self.users)), self.users] = 1.0
        walk = start.copy()
        total = restart * start
        for _ in range(iterations):
            walk = np.asarray(walk @ self.graph.P) * (1 - restart)
            total += restart * walk
        return total


def method_keys(features, method, params=None):
    """Return (primary, secondary-or-None) score arrays for a method."""
    p = {**DEFAULT_PARAMS, **(params or {})}
    get = features.get
    if method == "common_neighbors":
        return get("cn"), None
    if method == "popularity_tiebreak":
        return get("cn"), get("popularity")
    if method == "three_hop_tiebreak":
        return get("cn"), get("p3")
    if method == "adamic_adar":
        return get("aa"), None
    if method == "resource_allocation":
        return get("ra"), None
    if method == "local_path":
        return get("cn") + p["lp_epsilon"] * get("p3"), None
    if method == "ppr":
        if (p["ppr_restart"], p["ppr_iterations"]) == (
            DEFAULT_PARAMS["ppr_restart"], DEFAULT_PARAMS["ppr_iterations"]
        ):
            return get("ppr"), None
        return features._ppr(p["ppr_restart"], p["ppr_iterations"]), None
    if method == "ra3_tiebreak":
        return get("ra"), get("ra3")
    if method == "ra_ra3_fixed":
        return get("ra") + p["fixed_lambda"] * get("ra3"), None
    degree = np.maximum(features.graph.degree[features.users], 1)
    if method == "ra_ra3_degree":
        return get("ra") + (p["degree_beta"] / degree)[:, None] * get("ra3"), None
    if method == "adaptive_ra3":
        weight = three_hop_weight(degree, features.graph.clustering, p)
        if not weight.any():  # gated users never need the three-hop product
            return get("ra"), None
        return get("ra") + weight[:, None] * get("ra3"), None
    raise ValueError(f"Unknown method {method}")


def three_hop_weight(degree, clustering, params):
    """A-RA3 weight beta / (1 + C k_u); zero above the optional degree gate."""
    weight = params["beta"] / (1.0 + clustering * np.asarray(degree, dtype=np.float64))
    if params["gate_degree"]:
        weight = np.where(np.asarray(degree) <= params["gate_degree"], weight, 0.0)
    return weight


def make_priority(n_users, seed):
    """Fixed random tie order shared by all methods (larger value ranks first).

    Same construction as the original pure-Python pipeline, so the three
    original methods reproduce the earlier results exactly.
    """
    order = list(range(n_users))
    random.Random(seed).shuffle(order)
    priority = np.empty(n_users, dtype=np.int64)
    priority[order] = np.arange(n_users)
    return priority


def top_k_row(primary, secondary, priority, blocked, k=LIST_LENGTH):
    """Exact lexicographic top-k over (primary, secondary, priority)."""
    primary = np.round(primary, 12)
    primary[blocked] = -np.inf
    k = min(k, len(primary) - len(blocked))
    threshold = np.partition(primary, len(primary) - k)[len(primary) - k]
    pool = np.flatnonzero(primary >= threshold)
    keys = [priority[pool]]
    if secondary is not None:
        keys.append(np.round(secondary[pool], 12))
    keys.append(primary[pool])
    order = np.lexsort(keys)[::-1][:k]
    return pool[order]


def rank_block(graph, users, methods, priority, params=None, k=LIST_LENGTH):
    """Return {method: int array (len(users), k)} of recommended candidates."""
    features = Features(graph, users)
    rankings = {}
    for method in methods:
        primary, secondary = method_keys(features, method, params)
        lists = np.empty((len(users), k), dtype=np.int64)
        for row, user in enumerate(users):
            blocked = np.append(graph.neighbors(user), user)
            lists[row] = top_k_row(
                np.array(primary[row], dtype=np.float64),
                None if secondary is None else secondary[row], priority, blocked, k,
            )
        rankings[method] = lists
    return rankings, features


def rank_users(graph, users, methods, priority, params=None, block_size=512, k=LIST_LENGTH):
    """Rank many users in blocks; also return each recommendation's CN value."""
    rankings = {method: [] for method in methods}
    common = {method: [] for method in methods}
    for start in range(0, len(users), block_size):
        block = np.asarray(users[start:start + block_size])
        ranked, features = rank_block(graph, block, methods, priority, params, k)
        cn = features.get("cn")
        rows = np.arange(len(block))[:, None]
        for method in methods:
            rankings[method].append(ranked[method])
            common[method].append(cn[rows, ranked[method]])
    return (
        {m: np.vstack(v) for m, v in rankings.items()},
        {m: np.vstack(v).astype(np.int64) for m, v in common.items()},
    )


def ranking_metrics(ranked, answers, k=TOP_K):
    """Recall@k, Hit@k, NDCG@k and MRR@k for one ranked list and a set of answers."""
    hits = np.fromiter((candidate in answers for candidate in ranked[:k]), bool, count=k)
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    ideal = discounts[:min(len(answers), k)].sum()
    first = np.flatnonzero(hits)
    return {
        "hits": int(hits.sum()),
        "recall": hits.sum() / len(answers),
        "hit": float(hits.any()),
        "ndcg": float((hits * discounts).sum() / ideal),
        "mrr": 1.0 / (first[0] + 1) if len(first) else 0.0,
    }
