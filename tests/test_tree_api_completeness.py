"""Oracle, invariant, and edge-case tests for Priority 1 tree API additions."""

from __future__ import annotations

import math

import numpy as np
import pytest

from spatial_trees import (
    BTree,
    CoverTree,
    GreedyTree,
    IntervalTree,
    KdTree,
    Minkowski,
    QuadTree,
    SegmentTree,
    SpatialBTree,
)


def test_covertree_info_nets_batch_mutations_and_queries() -> None:
    rng = np.random.default_rng(101)
    pts = rng.uniform(-4.0, 4.0, size=(80, 3))
    queries = rng.uniform(-4.0, 4.0, size=(20, 3))

    ct = CoverTree(pts, base=1.4)
    assert ct.height >= 1
    assert ct.root_radius > 0.0
    assert np.array_equal(ct.points, pts)

    lvl_range = ct.level_range
    assert lvl_range is not None
    lo_lvl, hi_lvl = lvl_range
    counts = ct.level_counts
    assert min(counts) == lo_lvl and max(counts) == hi_lvl
    assert sum(counts.values()) == ct.n_nodes

    # Monotone cover-level nets.
    prev_net = set(ct.net_at_level(hi_lvl + 2).tolist())
    assert len(prev_net) == 1
    for lvl in range(hi_lvl, lo_lvl - 1, -1):
        cur = set(ct.net_at_level(lvl).tolist())
        assert prev_net.issubset(cur)
        prev_net = cur
    assert len(prev_net) == ct.n_nodes

    # Exact covering property and monotonicity of net_at_radius.
    prev_rnet = set(ct.net_at_radius(100.0).tolist())
    assert len(prev_rnet) == 1
    for r in (4.0, 2.0, 1.0, 0.4, 0.0):
        net = ct.net_at_radius(r)
        net_set = set(net.tolist())
        assert prev_rnet.issubset(net_set)
        prev_rnet = net_set
        dmat = np.linalg.norm(pts[:, None, :] - pts[net][None, :, :], axis=2)
        assert float(np.max(np.min(dmat, axis=1))) <= r + 1e-10

    # count_radius matches query_radius row lengths exactly.
    for r in (0.0, 0.8, 2.5, 50.0, math.inf):
        rad = ct.query_radius(queries, radius=r)
        cnt = ct.count_radius(queries, radius=r)
        assert np.array_equal(cnt, np.diff(rad.indptr))

    # (1 + eps)-approximate k-NN obeys exact relative guarantee.
    exact = ct.query_knn(queries, k=5, eps=0.0)
    approx = ct.query_knn(queries, k=5, eps=0.35)
    assert np.all(approx.distances <= exact.distances * 1.35 + 1e-10)

    # Bulk insert and remove preserve invariants and exact point alignment.
    extra = rng.uniform(-6.0, 6.0, size=(25, 3))
    added_ids = ct.insert(extra)
    assert isinstance(added_ids, np.ndarray)
    assert np.array_equal(added_ids, np.arange(80, 105, dtype=np.int64))
    live = np.vstack((pts, extra))
    ct.verify_invariants()
    assert np.array_equal(ct.points, live)

    # Remove root (0) plus interior and tail points in unsorted order.
    drop = np.array([104, 0, 17, 52, 3], dtype=np.int64)
    ct.remove(drop)
    ct.verify_invariants()
    live = np.delete(live, drop, axis=0)
    assert len(ct) == len(live)
    assert np.array_equal(ct.points, live)
    dmat = np.linalg.norm(queries[:, None, :] - live[None, :, :], axis=2)
    exp_d = np.sort(dmat, axis=1)[:, :4]
    assert np.allclose(ct.query_knn(queries, k=4).distances, exp_d, atol=1e-10)

    # Validation and empty-after-remove degeneracy.
    with pytest.raises(ValueError):
        ct.remove([1, 1])
    with pytest.raises(ValueError):
        ct.remove([len(ct)])
    ct.remove(np.arange(len(ct), dtype=np.int64))
    assert len(ct) == 0
    assert ct.height == 0
    assert ct.root_radius == 0.0
    assert ct.level_range is None
    assert ct.level_counts == {}
    assert len(ct.net_at_level(0)) == 0
    assert len(ct.net_at_radius(1.0)) == 0


def test_kdtree_bounds_points_layout_box_count_and_approx() -> None:
    rng = np.random.default_rng(202)
    for dim in (1, 2, 3, 6):
        pts = rng.uniform(-5.0, 5.0, size=(120, dim))
        queries = rng.uniform(-5.0, 5.0, size=(25, dim))
        kd = KdTree(pts, leaf_size=6)
        assert kd.layout == "dfs"
        assert np.array_equal(kd.points, pts)
        bounds = kd.bounds
        assert bounds is not None
        assert np.allclose(bounds[0], pts.min(axis=0))
        assert np.allclose(bounds[1], pts.max(axis=0))

        # query_box matches vectorized NumPy predicate across layouts.
        for lay in ("dfs", "bfs", "veb"):
            kd.compact(lay)
            assert kd.layout == lay
            for _ in range(8):
                a = rng.uniform(-6.0, 6.0, size=dim)
                b = rng.uniform(-6.0, 6.0, size=dim)
                lo, hi = np.minimum(a, b), np.maximum(a, b)
                got = kd.query_box(lo, hi)
                exp = np.flatnonzero(np.all((pts >= lo) & (pts <= hi), axis=1))
                assert np.array_equal(got, exp)

    # count_radius and (1 + eps)-approximate k-NN across Lp metrics.
    pts = rng.uniform(-3.0, 3.0, size=(110, 3))
    queries = rng.uniform(-3.0, 3.0, size=(20, 3))
    for metric in ("euclidean", "manhattan", "chebyshev", Minkowski(3.0)):
        kd = KdTree(pts, metric=metric, leaf_size=5)
        for r in (0.0, 1.2, 4.0, math.inf):
            rad = kd.query_radius(queries, radius=r)
            assert np.array_equal(kd.count_radius(queries, radius=r), np.diff(rad.indptr))
        exact = kd.query_knn(queries, k=5, eps=0.0)
        approx = kd.query_knn(queries, k=5, eps=0.4)
        assert np.all(approx.distances <= exact.distances * 1.4 + 1e-10)

    empty = KdTree(np.zeros((0, 3)))
    assert empty.bounds is None
    assert len(empty.query_box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])) == 0
    assert np.array_equal(empty.count_radius([[0.0, 0.0, 0.0]], 1.0), [0])


def test_greedytree_quadtree_segment_and_interval_additions() -> None:
    rng = np.random.default_rng(303)
    pts2 = rng.uniform(-2.0, 2.0, size=(70, 2))
    q2 = rng.uniform(-2.0, 2.0, size=(15, 2))
    weights = rng.uniform(0.5, 3.0, size=70)

    gt = GreedyTree(pts2, layout="veb")
    assert gt.layout == "veb"
    assert np.array_equal(gt.points, pts2)
    for r in (0.0, 0.6, 2.0, math.inf):
        rad = gt.query_radius(q2, radius=r)
        assert np.array_equal(gt.count_radius(q2, radius=r), np.diff(rad.indptr))

    qt = QuadTree(pts2, weights=weights, leaf_size=4)
    assert np.array_equal(qt.points, pts2)
    assert np.array_equal(qt.weights, weights)
    qb = qt.bounds
    assert qb is not None
    assert np.allclose(qb, (pts2[:, 0].min(), pts2[:, 1].min(), pts2[:, 0].max(), pts2[:, 1].max()))
    for r in (0.0, 0.6, 2.0, math.inf):
        rad = qt.query_radius(q2, radius=r)
        assert np.array_equal(qt.count_radius(q2, radius=r), np.diff(rad.indptr))
    assert QuadTree(np.zeros((0, 2))).bounds is None

    seg = SegmentTree([1.0, 2.0, 3.0, 4.0, 5.0])
    assert seg.capacity == 8
    assert SegmentTree([]).capacity == 0

    iv = IntervalTree([(1.0, 4.0), (2.0, 7.0), (-1.0, 2.5), (5.0, 9.0)])
    assert iv.n_nodes >= 1
    assert iv.height >= 0
    assert iv.bounds == (-1.0, 9.0)
    empty_iv = IntervalTree(np.zeros((0, 2)))
    assert empty_iv.n_nodes == 0 and empty_iv.height == 0 and empty_iv.bounds is None


def test_btree_and_spatial_btree_batch_and_order_additions() -> None:
    rng = np.random.default_rng(404)
    bt = BTree(order=8)
    assert bt.bounds is None
    assert bt.count_range(-10.0, 10.0) == 0

    keys = rng.choice(np.linspace(-5.0, 5.0, 25), size=90)
    vals = np.arange(90, dtype=np.int64)
    bt.insert(keys, vals)
    bt.verify_invariants()
    assert bt.bounds == (float(keys.min()), float(keys.max()))

    # count_range matches range_scan exactly, including duplicates and empty windows.
    for lo, hi in ((-6.0, -5.5), (-5.0, 5.0), (-2.0, 1.0), (0.0, 0.0), (6.0, 7.0)):
        scan = bt.range_scan(lo, hi)
        assert len(scan) == 2
        ks, _ = scan
        assert bt.count_range(lo, hi) == len(ks)

    # __getitem__ supports scalar rank, negative indices, and slices.
    all_k, all_v = bt.entries()
    assert bt[0] == (float(all_k[0]), int(all_v[0]))
    assert bt[-1] == (float(all_k[-1]), int(all_v[-1]))
    sl_k, sl_v = bt[10:25]
    assert np.array_equal(sl_k, all_k[10:25])
    assert np.array_equal(sl_v, all_v[10:25])
    with pytest.raises(IndexError):
        _ = bt[len(bt)]

    # Bulk remove with values + missing targets.
    rem_mask = bt.remove(
        np.append(keys[:15], 999.0),
        np.append(vals[:15], 0),
    )
    assert isinstance(rem_mask, np.ndarray)
    assert bool(np.all(rem_mask[:15])) and not bool(rem_mask[15])
    bt.verify_invariants()
    assert len(bt) == 75

    # SpatialBTree informational, bulk insert/remove, and bulk box queries.
    pts = rng.uniform(0.0, 10.0, size=(60, 2))
    sbt = SpatialBTree(pts, bounds=(0.0, 0.0, 10.0, 10.0), order=8)
    assert sbt.n_nodes >= 1
    assert sbt.height >= 0
    extra = rng.uniform(0.0, 10.0, size=(20, 2))
    new_ids = sbt.insert(extra)
    assert isinstance(new_ids, np.ndarray)
    assert np.array_equal(new_ids, np.arange(60, 80, dtype=np.int64))
    mask = sbt.remove([0, 5, 10, 999])
    assert isinstance(mask, np.ndarray)
    assert mask.tolist() == [True, True, True, False]
    assert len(sbt) == 77

    active_ids, active_pts = sbt.active_points()
    assert len(active_ids) == 77 and active_pts.shape == (77, 2)
    lows = rng.uniform(0.0, 6.0, size=(10, 2))
    highs = lows + rng.uniform(0.5, 4.0, size=(10, 2))
    box_res = sbt.query_box(lows, highs)
    assert isinstance(box_res, tuple)
    indptr, indices = box_res
    for qi in range(10):
        got = indices[indptr[qi] : indptr[qi + 1]]
        exp = sbt.query_box(lows[qi], highs[qi])
        assert isinstance(exp, np.ndarray)
        assert np.array_equal(got, exp)
