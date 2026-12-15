"""Invariant, pruning-soundness, and Kruskal oracle tests for dual-tree search and EMST."""

from __future__ import annotations

import math

import numpy as np
import pytest

from metric_trees import (
    KdTree,
    Minkowski,
    MutualReachability,
    dual_knn,
    dual_radius_graph,
    emst,
    mutual_reachability_emst,
    prim_emst,
)
from metric_trees.metrics import MetricSpec, normalize_lp_metric
from metric_trees.types import Edges, Points, TraversalOrderName, Weights


def _dmat(a: Points, b: Points, metric: MetricSpec) -> Points:
    diff = np.abs(a[:, None, :] - b[None, :, :])
    name, p = normalize_lp_metric(metric)
    if name == "euclidean":
        return np.sqrt(np.sum(diff * diff, axis=2))
    if name == "manhattan":
        return np.sum(diff, axis=2)
    if name == "chebyshev":
        return np.max(diff, axis=2)
    order = 2.0 if p is None else p
    return np.power(np.sum(np.power(diff, order), axis=2), 1.0 / order)


def _kruskal_oracle(dmat: Points) -> tuple[Edges, Weights]:
    n = dmat.shape[0]
    iu, iv = np.triu_indices(n, k=1)
    w = dmat[iu, iv]
    order = np.lexsort((iv, iu, w))
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    out_edges: list[tuple[int, int]] = []
    out_weights: list[float] = []
    for idx in order:
        u = int(iu[idx])
        v = int(iv[idx])
        ru, rv = _find(u), _find(v)
        if ru != rv:
            parent[rv] = ru
            out_edges.append((u, v))
            out_weights.append(float(w[idx]))
    if not out_edges:
        return np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.float64)
    return np.array(out_edges, dtype=np.int64), np.array(out_weights, dtype=np.float64)


def _verify_mst_graph_and_cycle_property(
    n: int,
    edges: Edges,
    weights: Weights,
    dmat: Points,
) -> None:
    assert edges.shape == (max(0, n - 1), 2)
    assert weights.shape == (max(0, n - 1),)
    if n <= 1:
        return

    # Connected acyclic spanning tree check + adjacency build.
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(edges.shape[0]):
        u, v = int(edges[i, 0]), int(edges[i, 1])
        w = float(weights[i])
        assert u < v
        ru, rv = _find(u), _find(v)
        assert ru != rv, "EMST output contains a cycle"
        parent[rv] = ru
        adj[u].append((v, w))
        adj[v].append((u, w))
    roots = {_find(i) for i in range(n)}
    assert len(roots) == 1

    # Verify MST cycle property on sampled non-tree edges via BFS max-edge path weight.
    rng = np.random.default_rng(101)
    for _ in range(min(40, n)):
        src = int(rng.integers(0, n))
        dst = int(rng.integers(0, n))
        if src == dst:
            continue
        stack: list[tuple[int, int, float]] = [(src, -1, 0.0)]
        path_max = math.inf
        while stack:
            cur, prev, max_w = stack.pop()
            if cur == dst:
                path_max = max_w
                break
            for nxt, ew in adj[cur]:
                if nxt != prev:
                    stack.append((nxt, cur, max(max_w, ew)))
        assert float(dmat[src, dst]) + 1e-10 >= path_max


def _clustered_points(
    seed: int,
    n_clusters: int = 3,
    per_cluster: int = 40,
    dim: int = 2,
) -> Points:
    rng = np.random.default_rng(seed)
    blocks = []
    for c in range(n_clusters):
        center = np.zeros(dim, dtype=np.float64)
        center[0] = c * 25.0
        blocks.append(rng.normal(loc=center, scale=0.8, size=(per_cluster, dim)))
    return np.vstack(blocks)


def test_dual_knn_and_radius_pruning_soundness() -> None:
    pts = _clustered_points(seed=17, n_clusters=3, per_cluster=35, dim=2)
    rng = np.random.default_rng(18)
    queries = pts[::2] + rng.normal(scale=0.1, size=(pts[::2].shape[0], 2))
    r_tree = KdTree(pts, leaf_size=6)
    q_tree = KdTree(queries, leaf_size=6)

    dmat_bi = _dmat(queries, pts, "euclidean")
    exp_knn_idx = np.argsort(dmat_bi, axis=1, kind="stable")[:, :5]
    exp_knn_dist = np.take_along_axis(dmat_bi, exp_knn_idx, axis=1)

    unpruned_knn = dual_knn(q_tree, r_tree, k=5, traversal="dfs", pruning=False)
    unpruned_rad = dual_radius_graph(q_tree, r_tree, radius=1.2, traversal="dfs", pruning=False)
    assert unpruned_knn.stats is not None
    assert unpruned_rad.stats is not None

    orders: tuple[TraversalOrderName, ...] = ("dfs", "best_first", "bfs")
    for order in orders:
        got_knn = dual_knn(q_tree, r_tree, k=5, traversal=order, pruning=True)
        assert got_knn.stats is not None
        assert np.array_equal(got_knn.indices, exp_knn_idx)
        assert np.allclose(got_knn.distances, exp_knn_dist, atol=1e-11)
        assert got_knn.stats.base_cases < unpruned_knn.stats.base_cases
        assert got_knn.stats.prunes > 0

        got_rad = dual_radius_graph(q_tree, r_tree, radius=1.2, traversal=order, pruning=True)
        assert got_rad.stats is not None
        assert np.array_equal(got_rad.indptr, unpruned_rad.indptr)
        assert np.array_equal(got_rad.indices, unpruned_rad.indices)
        assert np.allclose(got_rad.data, unpruned_rad.data, atol=1e-11)
        assert got_rad.stats.base_cases < unpruned_rad.stats.base_cases

    # Approximate eps-kNN satisfies (1 + eps) guarantee.
    approx = dual_knn(q_tree, r_tree, k=5, eps=0.25)
    assert np.all(approx.distances <= 1.25 * exp_knn_dist + 1e-11)

    # Monochromatic exclude_self excludes diagonal entries.
    mono_knn = dual_knn(r_tree, k=4, exclude_self=True)
    for i in range(len(r_tree)):
        assert i not in mono_knn.indices[i]
    mono_rad = dual_radius_graph(r_tree, radius=1.0, exclude_self=True)
    assert mono_rad.points is not None
    for i in range(len(r_tree)):
        row_idx, _ = mono_rad.row(i)
        assert i not in row_idx


def test_emst_and_mutual_reachability_match_kruskal_oracle() -> None:
    pts = _clustered_points(seed=23, n_clusters=3, per_cluster=40, dim=2)
    metrics: tuple[MetricSpec, ...] = ("euclidean", "manhattan", "chebyshev", Minkowski(3.0))

    for metric in metrics:
        dmat = _dmat(pts, pts, metric)
        _, oracle_w = _kruskal_oracle(dmat)
        oracle_total = float(np.sum(oracle_w))

        unpruned = emst(pts, metric=metric, leaf_size=6, pruning=False)
        pruned = emst(pts, metric=metric, leaf_size=6, pruning=True)
        prim_ref = prim_emst(pts, metric=metric)
        assert pruned.total_weight == pytest.approx(oracle_total, abs=1e-10)
        assert unpruned.total_weight == pytest.approx(oracle_total, abs=1e-10)
        assert prim_ref.total_weight == pytest.approx(oracle_total, abs=1e-10)
        assert pruned.stats.base_cases < unpruned.stats.base_cases
        _verify_mst_graph_and_cycle_property(pts.shape[0], pruned.edges, pruned.weights, dmat)

    # Precomputed Prim (square and condensed) matches Euclidean EMST.
    dmat_euc = _dmat(pts, pts, "euclidean")
    iu, iv = np.triu_indices(pts.shape[0], k=1)
    prim_sq = prim_emst(dmat_euc, precomputed=True)
    prim_cond = prim_emst(dmat_euc[iu, iv], precomputed=True)
    assert prim_sq.total_weight == pytest.approx(prim_cond.total_weight, abs=1e-10)

    # Mutual-reachability EMST (auto k-NN cores and explicit cores).
    k = 5
    sorted_d = np.sort(dmat_euc, axis=1)
    cores = sorted_d[:, k - 1]
    mr_dmat = np.maximum(dmat_euc, np.maximum(cores[:, None], cores[None, :]))
    np.fill_diagonal(mr_dmat, 0.0)
    _, oracle_mr_w = _kruskal_oracle(mr_dmat)
    oracle_mr_total = float(np.sum(oracle_mr_w))

    mr_auto = mutual_reachability_emst(pts, k=k, leaf_size=6)
    mr_via_metric = emst(pts, metric=MutualReachability(k=k), leaf_size=6)
    mr_explicit = mutual_reachability_emst(KdTree(pts, leaf_size=6), core_distances=cores)
    assert mr_auto.total_weight == pytest.approx(oracle_mr_total, abs=1e-10)
    assert mr_via_metric.total_weight == pytest.approx(oracle_mr_total, abs=1e-10)
    assert mr_explicit.total_weight == pytest.approx(oracle_mr_total, abs=1e-10)
    _verify_mst_graph_and_cycle_property(pts.shape[0], mr_auto.edges, mr_auto.weights, mr_dmat)

    # k=1 gives zero core distances, recovering standard EMST.
    std = emst(pts, leaf_size=6)
    mr1 = mutual_reachability_emst(pts, k=1, leaf_size=6)
    assert mr1.total_weight == pytest.approx(std.total_weight, abs=1e-10)


def test_emst_degenerate_inputs_and_validation() -> None:
    assert emst(np.zeros((0, 2))).edges.shape == (0, 2)
    assert emst(np.array([[1.0, 2.0]])).edges.shape == (0, 2)
    assert mutual_reachability_emst(np.zeros((0, 2)), k=3).edges.shape == (0, 2)

    two = emst(np.array([[0, 0], [3, 4]], dtype=np.int64))
    assert two.edges.tolist() == [[0, 1]]
    assert two.total_weight == pytest.approx(5.0, abs=1e-12)

    dup = emst(np.full((15, 2), 2.0), leaf_size=4)
    assert dup.edges.shape == (14, 2)
    assert dup.total_weight == pytest.approx(0.0, abs=1e-12)

    t1 = KdTree(np.array([[0.0, 0.0], [1.0, 1.0]]), metric="euclidean")
    t2 = KdTree(np.array([[0.0, 0.0], [1.0, 1.0]]), metric="manhattan")
    t3 = KdTree(np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]), metric="euclidean")

    invalid_calls = (
        lambda: dual_knn(t1, t2, k=1),
        lambda: dual_knn(t1, t3, k=1),
        lambda: dual_knn(t1, k=-1),
        lambda: dual_knn(t1, k=1, eps=-0.1),
        lambda: dual_knn(t1, k=1, traversal="bogus"),  # pyrefly: ignore[bad-argument-type]
        lambda: dual_radius_graph(t1, t2, radius=1.0),
        lambda: dual_radius_graph(t1, radius=-1.0),
        lambda: emst(t1, traversal="bogus"),  # pyrefly: ignore[bad-argument-type]
        lambda: mutual_reachability_emst(t1, k=0),
        lambda: mutual_reachability_emst(t1, core_distances=[1.0]),
        lambda: mutual_reachability_emst(t1, core_distances=[-1.0, 0.5]),
        lambda: mutual_reachability_emst(t1, core_distances=[[0.0, 0.0]]),
    )
    for fn in invalid_calls:
        with pytest.raises(ValueError):
            fn()
