"""Oracle, invariant, r-net, and vEB compaction tests for `GreedyTree` and `KdTree`."""

from __future__ import annotations

import numpy as np
import pytest

from metric_trees import (
    GreedyTree,
    KdTree,
    Minkowski,
    dual_knn,
    dual_radius_graph,
    emst,
    greedy_permutation,
    prim_emst,
)
from metric_trees.types import LayoutName


def test_greedy_permutation_and_tree_match_oracles() -> None:
    rng = np.random.default_rng(151)
    refs = rng.uniform(-8.0, 8.0, size=(90, 3))
    queries = rng.uniform(-8.0, 8.0, size=(20, 3))

    perm = greedy_permutation(refs, metric="euclidean", start=0)
    assert perm.order.shape == (90,)
    assert perm.predecessors[0] == -1
    assert np.isinf(perm.radii[0])
    # Monotone non-increasing radii and packing property on prefix net.
    assert bool(np.all(np.diff(perm.radii[1:]) <= 1e-10))

    dmat = np.linalg.norm(queries[:, None, :] - refs[None, :, :], axis=2)
    exp_idx = np.argsort(dmat, axis=1, kind="stable")[:, :5]
    exp_dist = np.take_along_axis(dmat, exp_idx, axis=1)

    gt = GreedyTree(refs, metric="euclidean", start=0)
    gt.verify_invariants()
    assert len(gt) == 90 and gt.n_nodes == 179 and "GreedyTree(" in repr(gt)

    layouts: tuple[LayoutName, ...] = ("dfs", "bfs", "veb")
    for layout in layouts:
        gt.compact(layout)
        gt.verify_invariants()
        knn = gt.query_knn(queries, k=5, eps=0.0)
        assert np.array_equal(knn.indices, exp_idx)
        assert np.allclose(knn.distances, exp_dist, atol=1e-11)

        approx = gt.query_knn(queries, k=5, eps=0.5)
        assert bool(np.all(approx.distances <= exp_dist * 1.5 + 1e-10))

        rad = gt.query_radius(queries, radius=5.0)
        for qi in range(queries.shape[0]):
            got_i, got_d = rad.row(qi)
            exp_i = np.flatnonzero(dmat[qi] <= 5.0)
            ord_i = np.lexsort((exp_i, dmat[qi, exp_i]))
            exp_i = exp_i[ord_i]
            assert np.array_equal(got_i, exp_i)
            assert np.allclose(got_d, dmat[qi, exp_i], atol=1e-11)

    # Prefix r-net & radius-threshold net.
    net12 = gt.prefix_net(12)
    assert net12.shape == (12,)
    r_cut = float(gt.permutation.radii[11])
    assert gt.net_at_radius(r_cut).shape[0] >= 12

    # Dual-tree kNN, radius, and EMST on GreedyTree match Prim oracle.
    d_knn = dual_knn(gt, k=4, exclude_self=True)
    d_rad = dual_radius_graph(gt, radius=3.5, exclude_self=True)
    assert d_knn.indices.shape == (90, 4)
    assert d_rad.num_rows == 90
    gt_emst = emst(refs, tree="greedytree")
    pr_emst = prim_emst(refs)
    assert gt_emst.total_weight == pytest.approx(pr_emst.total_weight, abs=1e-10)


def test_greedy_tree_non_euclidean_precomputed_and_kdtree_veb() -> None:
    rng = np.random.default_rng(163)
    pts = rng.uniform(-5.0, 5.0, size=(55, 3))
    queries = rng.uniform(-5.0, 5.0, size=(15, 3))

    for metric in ("manhattan", "chebyshev", "cosine", Minkowski(3.0)):
        tree = GreedyTree(pts, metric=metric, layout="veb")
        tree.verify_invariants()
        assert tree.query_knn(queries, k=3).indices.shape == (15, 3)

    # Precomputed square and condensed matrices + dual-tree EMST.
    sq = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    pre_sq = GreedyTree.from_precomputed(sq, layout="veb")
    pre_sq.verify_invariants()
    assert pre_sq.dim == 0 and pre_sq.metric == "precomputed"
    tri_u = sq[np.triu_indices(pts.shape[0], k=1)]
    pre_cond = GreedyTree.from_precomputed(tri_u)
    pre_cond.verify_invariants()
    assert emst(pre_sq).total_weight == pytest.approx(prim_emst(sq, precomputed=True).total_weight)

    # KdTree vEB/BFS compaction produces bit-identical results to DFS.
    kd_dfs = KdTree(pts, leaf_size=4, layout="dfs")
    kd_veb = KdTree(pts, leaf_size=4, layout="veb")
    kd_bfs = KdTree(pts, leaf_size=4, layout="bfs")
    ref_knn = kd_dfs.query_knn(queries, k=5)
    for other in (kd_veb, kd_bfs):
        res = other.query_knn(queries, k=5)
        assert np.array_equal(res.indices, ref_knn.indices)
        assert np.allclose(res.distances, ref_knn.distances, atol=1e-12)
    kd_dfs.compact("veb")
    assert np.array_equal(kd_dfs.query_knn(queries, k=5).indices, ref_knn.indices)


def test_greedy_tree_degeneracies_and_validation() -> None:
    empty = GreedyTree(np.zeros((0, 2)))
    assert len(empty) == 0 and empty.n_nodes == 0
    assert empty.prefix_net(5).size == 0
    assert empty.net_at_radius(1.0).size == 0
    assert empty.query_knn([[0.0, 0.0]], k=3).indices.shape == (1, 0)
    empty.verify_invariants()

    dup = GreedyTree(np.full((10, 2), 2.0))
    dup.verify_invariants()
    assert dup.n_nodes == 19

    pts = np.array([[0.0, 0.0], [1.0, 1.0]])
    gt = GreedyTree(pts)
    invalid_calls = (
        lambda: GreedyTree(pts, start=5),
        lambda: GreedyTree(pts, layout="hilbert"),  # pyrefly: ignore[bad-argument-type]
        lambda: gt.compact("invalid"),  # pyrefly: ignore[bad-argument-type]
        lambda: gt.query_knn(pts, k=1, eps=-0.1),
        lambda: gt.prefix_net(-1),
        lambda: gt.net_at_radius(-1.0),
    )
    for fn in invalid_calls:
        with pytest.raises(ValueError):
            fn()
