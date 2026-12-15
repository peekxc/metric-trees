"""Invariant, dynamic update, and cross-metric oracle tests for `CoverTree`."""

from __future__ import annotations

import math

import numpy as np
import pytest

from metric_trees import (
    CoverTree,
    KdTree,
    Minkowski,
    MutualReachability,
    dual_knn,
    dual_radius_graph,
    emst,
)
from metric_trees.metrics import MetricSpec, normalize_cover_metric
from metric_trees.types import Points


def _pairwise_cover_dmat(a: Points, b: Points, metric: MetricSpec) -> Points:
    name, p = normalize_cover_metric(metric)
    if name == "cosine":
        na = np.linalg.norm(a, axis=1, keepdims=True)
        nb = np.linalg.norm(b, axis=1, keepdims=True)
        denom = na @ nb.T
        dot = a @ b.T
        safe_denom = np.where(denom > 0.0, denom, 1.0)
        cos = np.where(denom > 0.0, np.clip(dot / safe_denom, -1.0, 1.0), 0.0)
        both_zero = (na == 0.0) & (nb.T == 0.0)
        return np.where(both_zero, 0.0, np.where(denom == 0.0, math.pi / 2.0, np.arccos(cos)))
    diff = np.abs(a[:, None, :] - b[None, :, :])
    if name == "euclidean":
        return np.sqrt(np.sum(diff * diff, axis=2))
    if name == "manhattan":
        return np.sum(diff, axis=2)
    if name == "chebyshev":
        return np.max(diff, axis=2)
    order = 2.0 if p is None else p
    return np.power(np.sum(np.power(diff, order), axis=2), 1.0 / order)


def _kruskal_total_weight(dmat: Points) -> float:
    n = dmat.shape[0]
    iu, iv = np.triu_indices(n, k=1)
    w = dmat[iu, iv]
    order = np.argsort(w, kind="stable")
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    total = 0.0
    for idx in order:
        ru, rv = _find(int(iu[idx])), _find(int(iv[idx]))
        if ru != rv:
            parent[rv] = ru
            total += float(w[idx])
    return total


def test_covertree_queries_and_emst_across_metrics() -> None:
    rng = np.random.default_rng(31)
    refs = rng.normal(size=(90, 4))
    queries = rng.normal(size=(20, 4))
    metrics: tuple[MetricSpec, ...] = (
        "euclidean",
        "manhattan",
        "chebyshev",
        Minkowski(3.0),
        "cosine",
    )

    for base in (1.3, 2.0):
        for metric in metrics:
            tree = CoverTree(refs, metric=metric, base=base)
            tree.verify_invariants()
            dmat_q = _pairwise_cover_dmat(queries, refs, metric)
            k = 5
            exp_idx = np.argsort(dmat_q, axis=1, kind="stable")[:, :k]
            exp_dist = np.take_along_axis(dmat_q, exp_idx, axis=1)

            knn = tree.query_knn(queries, k=k)
            assert np.allclose(knn.distances, exp_dist, atol=1e-10)

            radius = 0.9 if metric == "cosine" else 2.2
            rad = tree.query_radius(queries, radius=radius)
            for qi in range(queries.shape[0]):
                got_idx, got_dist = rad.row(qi)
                mask = dmat_q[qi] <= radius
                e_idx = np.flatnonzero(mask)
                ord_i = np.lexsort((e_idx, dmat_q[qi, e_idx]))
                e_idx = e_idx[ord_i]
                assert np.array_equal(got_idx, e_idx)
                assert np.allclose(got_dist, dmat_q[qi, e_idx], atol=1e-10)

            # Dual-tree EMST on CoverTree matches Kruskal oracle.
            dmat_rr = _pairwise_cover_dmat(refs, refs, metric)
            oracle_w = _kruskal_total_weight(dmat_rr)
            res = emst(tree)
            assert res.edges.shape == (refs.shape[0] - 1, 2)
            assert res.total_weight == pytest.approx(oracle_w, abs=1e-9)

    # Auto-dispatch for cosine and MutualReachability via emst(pts, metric=...).
    cos_res = emst(refs, metric="cosine")
    assert cos_res.total_weight == pytest.approx(
        _kruskal_total_weight(_pairwise_cover_dmat(refs, refs, "cosine")),
        abs=1e-9,
    )
    mr_ct = emst(refs, metric=MutualReachability(k=4, base="cosine"), tree="covertree")
    assert mr_ct.edges.shape == (refs.shape[0] - 1, 2)


def test_covertree_precomputed_and_dual_pruning_soundness() -> None:
    rng = np.random.default_rng(37)
    pts = np.vstack(
        [
            rng.normal(loc=[-8.0, 0.0], scale=0.5, size=(40, 2)),
            rng.normal(loc=[8.0, 0.0], scale=0.5, size=(40, 2)),
        ]
    )
    dmat = _pairwise_cover_dmat(pts, pts, "euclidean")
    iu, iv = np.triu_indices(pts.shape[0], k=1)
    condensed = dmat[iu, iv]

    t_sq = CoverTree.from_precomputed(dmat, base=1.3)
    t_cond = CoverTree.from_precomputed(condensed, base=1.3)
    t_sq.verify_invariants()
    t_cond.verify_invariants()
    assert t_sq.dim == 0
    assert t_sq.metric == "precomputed"

    unpruned_knn = dual_knn(t_sq, k=4, pruning=False, exclude_self=True)
    pruned_knn = dual_knn(t_sq, k=4, pruning=True, exclude_self=True)
    assert pruned_knn.stats is not None and unpruned_knn.stats is not None
    assert np.allclose(pruned_knn.distances, unpruned_knn.distances, atol=1e-11)
    assert pruned_knn.stats.base_cases < unpruned_knn.stats.base_cases

    rad_sq = dual_radius_graph(t_sq, radius=1.0, exclude_self=True)
    rad_cond = dual_radius_graph(t_cond, radius=1.0, exclude_self=True)
    assert np.array_equal(rad_sq.indptr, rad_cond.indptr)
    assert np.array_equal(rad_sq.indices, rad_cond.indices)

    oracle_w = _kruskal_total_weight(dmat)
    assert emst(t_sq).total_weight == pytest.approx(oracle_w, abs=1e-9)
    assert emst(t_cond).total_weight == pytest.approx(oracle_w, abs=1e-9)


def test_covertree_dynamic_insert_remove_and_invariants() -> None:
    rng = np.random.default_rng(41)
    live = rng.uniform(-5.0, 5.0, size=(25, 3))
    tree = CoverTree(live, metric="euclidean", base=1.3)
    tree.verify_invariants()

    additions = np.vstack(
        [
            live[0:1],
            np.array([[100.0, -80.0, 40.0]]),
            rng.uniform(-5.0, 5.0, size=(12, 3)),
        ]
    )
    for row in additions:
        assigned = tree.insert(row)
        assert assigned == live.shape[0]
        live = np.vstack([live, row[None, :]])
        tree.verify_invariants()

    for rm_idx in (0, 5, 0, 10, 2, 14, 0):
        tree.remove(rm_idx)
        live = np.delete(live, rm_idx, axis=0)
        assert len(tree) == live.shape[0]
        tree.verify_invariants()

    tree.compact()
    queries = rng.uniform(-5.0, 5.0, size=(15, 3))
    dmat = _pairwise_cover_dmat(queries, live, "euclidean")
    exp_idx = np.argsort(dmat, axis=1, kind="stable")[:, :4]
    exp_dist = np.take_along_axis(dmat, exp_idx, axis=1)
    got = tree.query_knn(queries, k=4)
    assert np.allclose(got.distances, exp_dist, atol=1e-11)
    assert np.array_equal(got.indices, exp_idx)


def test_covertree_degeneracies_and_validation() -> None:
    empty = CoverTree(np.zeros((0, 2)))
    assert len(empty) == 0
    assert empty.n_nodes == 0
    assert empty.query_knn([[0.0, 0.0]], k=3).indices.shape == (1, 0)
    assert empty.query_radius([[0.0, 0.0]], radius=1.0).nnz == 0
    assert "CoverTree(" in repr(empty)

    empty_pre = CoverTree.from_precomputed([], n_points=0)
    single_pre = CoverTree.from_precomputed([], n_points=1)
    assert len(empty_pre) == 0 and len(single_pre) == 1

    dup = CoverTree(np.full((12, 2), 1.5))
    dup.verify_invariants()
    assert dup.n_nodes == 1
    assert dup.query_radius([[1.5, 1.5]], radius=0.0).nnz == 12
    assert dup.query_radius([[0.0, 0.0]], radius=math.inf).nnz == 12

    pts = np.array([[0.0, 0.0], [1.0, 0.0]])
    ct = CoverTree(pts)
    kd = KdTree(pts)
    pre = CoverTree.from_precomputed([[0.0, 1.0], [1.0, 0.0]])
    pre2 = CoverTree.from_precomputed([[0.0, 1.0], [1.0, 0.0]])

    invalid_calls = (
        lambda: CoverTree(pts, base=1.0),
        lambda: CoverTree(pts, base=math.nan),
        lambda: CoverTree(pts, metric="cosine", p=2.0),
        lambda: CoverTree(pts, metric="unknown"),
        lambda: CoverTree.from_precomputed(np.zeros((2, 3))),
        lambda: CoverTree.from_precomputed(np.array([1.0, 2.0])),
        lambda: CoverTree.from_precomputed(np.array([-1.0])),
        lambda: pre.insert([0.0, 0.0]),
        lambda: pre.remove(0),
        lambda: pre.query_knn(pts, k=1),
        lambda: pre.query_radius(pts, radius=1.0),
        lambda: ct.insert([1.0]),
        lambda: ct.remove(99),
        lambda: dual_knn(ct, kd, k=1),
        lambda: dual_knn(pre, pre2, k=1),
    )
    for fn in invalid_calls:
        with pytest.raises(ValueError):
            fn()
