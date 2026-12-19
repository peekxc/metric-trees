"""Exact brute-force oracle and validation tests for non-Lp metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from spatial_trees import CoverTree, GreedyTree, mst, prim_mst
from spatial_trees.types import Points


def _hamming_dmat(a: Points, b: Points) -> Points:
    return np.mean(a[:, None, :] != b[None, :, :], axis=2)


def _canberra_dmat(a: Points, b: Points) -> Points:
    num = np.abs(a[:, None, :] - b[None, :, :])
    den = np.abs(a[:, None, :]) + np.abs(b[None, :, :])
    safe = np.where(den > 0.0, den, 1.0)
    return np.sum(np.where(den > 0.0, num / safe, 0.0), axis=2)


def _haversine_dmat(a: Points, b: Points) -> Points:
    lat1, lon1 = a[:, 0:1], a[:, 1:2]
    lat2, lon2 = b[:, 0:1].T, b[:, 1:2].T
    dlat = 0.5 * (lat2 - lat1)
    dlon = 0.5 * (lon2 - lon1)
    h = np.sin(dlat) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon) ** 2
    return 2.0 * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def _jaccard_dmat(a: Points, b: Points) -> Points:
    num = np.sum(np.abs(a[:, None, :] - b[None, :, :]), axis=2)
    den = np.sum(np.maximum(a[:, None, :], b[None, :, :]), axis=2)
    safe = np.where(den > 0.0, den, 1.0)
    return np.where(den > 0.0, num / safe, 0.0)


def _normalize_rows(x: Points) -> tuple[Points, np.ndarray]:
    sums = np.sum(x, axis=1, keepdims=True)
    zero = sums == 0.0
    safe = np.where(zero, 1.0, sums)
    return np.where(zero, 0.0, x / safe), zero[:, 0]


def _jsd_dmat(a: Points, b: Points) -> Points:
    pa, za = _normalize_rows(a)
    pb, zb = _normalize_rows(b)
    p = pa[:, None, :]
    q = pb[None, :, :]
    m = 0.5 * (p + q)
    safe_m = np.where(m > 0.0, m, 1.0)
    tp = np.where(p > 0.0, p * np.log(np.where(p > 0.0, p / safe_m, 1.0)), 0.0)
    tq = np.where(q > 0.0, q * np.log(np.where(q > 0.0, q / safe_m, 1.0)), 0.0)
    dist = np.sqrt(np.maximum(0.5 * np.sum(tp + tq, axis=2), 0.0))
    both_zero = za[:, None] & zb[None, :]
    one_zero = za[:, None] ^ zb[None, :]
    return np.where(both_zero, 0.0, np.where(one_zero, math.sqrt(math.log(2.0)), dist))


def _hellinger_dmat(a: Points, b: Points) -> Points:
    pa, za = _normalize_rows(a)
    pb, zb = _normalize_rows(b)
    diff = np.sqrt(pa)[:, None, :] - np.sqrt(pb)[None, :, :]
    dist = np.sqrt(np.maximum(0.5 * np.sum(diff * diff, axis=2), 0.0))
    both_zero = za[:, None] & zb[None, :]
    one_zero = za[:, None] ^ zb[None, :]
    return np.where(both_zero, 0.0, np.where(one_zero, 1.0, dist))


def test_non_lp_metrics_match_oracles_across_trees_and_mst() -> None:
    rng = np.random.default_rng(2026)
    n = 55
    discrete = rng.integers(0, 4, size=(n, 6)).astype(np.float64)
    signed = rng.uniform(-5.0, 5.0, size=(n, 4))
    geo = np.column_stack(
        [rng.uniform(-math.pi / 2.0, math.pi / 2.0, n), rng.uniform(-math.pi, math.pi, n)]
    )
    nonneg = np.where(rng.random((n, 5)) < 0.2, 0.0, rng.uniform(0.1, 4.0, size=(n, 5)))
    nonneg[0] = 0.0  # Explicitly exercise zero-vector handling.

    cases = (
        ("hamming", discrete, _hamming_dmat, 0.55),
        ("canberra", signed, _canberra_dmat, 2.1),
        ("haversine", geo, _haversine_dmat, 0.75),
        ("jaccard", nonneg, _jaccard_dmat, 0.6),
        ("ruzicka", nonneg, _jaccard_dmat, 0.6),
        ("jensen_shannon", nonneg, _jsd_dmat, 0.45),
        ("jsd", nonneg, _jsd_dmat, 0.45),
        ("hellinger", nonneg, _hellinger_dmat, 0.45),
    )

    for name, pts, dmat_fn, radius in cases:
        queries = pts[:10]
        dmat = dmat_fn(queries, pts)
        exp_dist = np.sort(dmat, axis=1)[:, :5]
        exp_counts = np.sum(dmat <= radius + 1e-12, axis=1)

        ct = CoverTree(pts, metric=name)
        ct.verify_invariants()
        gt = GreedyTree(pts, metric=name)
        gt.verify_invariants()

        for tree in (ct, gt):
            knn = tree.query_knn(queries, k=5)
            assert np.allclose(knn.distances, exp_dist, atol=1e-10)
            rad = tree.query_radius(queries, radius=radius)
            got_counts = np.diff(rad.indptr)
            assert np.array_equal(got_counts, exp_counts)

        # Dual-Tree Boruvka (tree="auto" selects CoverTree) matches Prim exactly.
        mst_auto = mst(pts, metric=name)
        mst_greedy = mst(pts, metric=name, tree="greedytree")
        mst_prim = prim_mst(pts, metric=name)
        assert math.isclose(
            mst_auto.total_weight, mst_prim.total_weight, rel_tol=1e-9, abs_tol=1e-9
        )
        assert math.isclose(
            mst_greedy.total_weight, mst_prim.total_weight, rel_tol=1e-9, abs_tol=1e-9
        )


def test_non_lp_metric_validation() -> None:
    pts3d = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    neg = np.array([[-1.0, 2.0], [1.0, 2.0]])
    invalid_calls = (
        lambda: CoverTree(pts3d, metric="haversine"),
        lambda: GreedyTree(pts3d, metric="haversine"),
        lambda: prim_mst(pts3d, metric="haversine"),
        lambda: CoverTree(neg, metric="jaccard"),
        lambda: CoverTree(neg, metric="jensen_shannon"),
        lambda: GreedyTree(neg, metric="hellinger"),
        lambda: CoverTree(pts3d, metric="hamming", p=2.0),
    )
    for fn in invalid_calls:
        with pytest.raises(ValueError):
            fn()
