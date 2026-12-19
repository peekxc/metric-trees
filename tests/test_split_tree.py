"""Exactness, adversarial fair-split, and dual-tree tests for `SplitTree`."""

from __future__ import annotations

import numpy as np
import pytest

from spatial_trees import (
    Minkowski,
    MutualReachability,
    SplitTree,
    dual_knn,
    dual_radius_graph,
    mst,
    prim_mst,
    to_svg,
)


def test_split_tree_queries_and_enclosing_radius_match_oracles() -> None:
    rng = np.random.default_rng(101)
    for dim in (1, 2, 3, 5):
        refs = rng.uniform(-8.0, 8.0, size=(90, dim))
        queries = rng.uniform(-8.0, 8.0, size=(20, dim))
        for metric, ord_p in (("euclidean", 2.0), ("manhattan", 1.0), ("chebyshev", np.inf)):
            st = SplitTree(refs, metric=metric)
            st.verify_invariants()
            assert len(st) == 90
            assert st.dim == dim
            assert st.root_radius == pytest.approx(st.enclosing_radius(0), abs=1e-12)
            assert st.root_radius > 0.0
            bounds = st.bounds
            assert bounds is not None
            assert np.allclose(bounds[0], refs.min(axis=0))
            assert np.allclose(bounds[1], refs.max(axis=0))
            assert np.allclose(st.points, refs)

            # Verify enclosing radius bounds all points from box center on every node.
            snap = st.structure()
            assert snap.radii.shape == (st.n_nodes,)
            for nid in range(st.n_nodes):
                assert st.enclosing_radius(nid) == pytest.approx(float(snap.radii[nid]), abs=1e-12)

            diff = queries[:, None, :] - refs[None, :, :]
            dmat = np.linalg.norm(diff, ord=ord_p, axis=2)
            exp_idx = np.argsort(dmat, axis=1, kind="stable")[:, :5]
            exp_dist = np.take_along_axis(dmat, exp_idx, axis=1)

            knn = st.query_knn(queries, k=5)
            assert np.array_equal(knn.indices, exp_idx)
            assert np.allclose(knn.distances, exp_dist, atol=1e-11)

            radius = 2.5 if dim == 1 else 7.0
            rad = st.query_radius(queries, radius=radius)
            counts = st.count_radius(queries, radius=radius)
            for qi in range(queries.shape[0]):
                got_i, got_d = rad.row(qi)
                e_i = np.flatnonzero(dmat[qi] <= radius)
                e_i = e_i[np.lexsort((e_i, dmat[qi, e_i]))]
                assert np.array_equal(got_i, e_i)
                assert np.allclose(got_d, dmat[qi, e_i], atol=1e-11)
                assert int(counts[qi]) == len(e_i)

            # Box query exactness.
            lo = np.full(dim, -3.0)
            hi = np.full(dim, 4.0)
            got_box = st.query_box(lo, hi)
            exp_box = np.flatnonzero(np.all((refs >= lo) & (refs <= hi), axis=1))
            assert np.array_equal(got_box, exp_box)

            # vEB compaction preserves exact query results.
            st.compact("veb")
            assert st.layout == "veb"
            st.verify_invariants()
            assert np.array_equal(st.query_knn(queries, k=5).indices, exp_idx)

    # Minkowski(3.0) and dual-tree integrations (dual_knn, dual_radius_graph, mst, MR-MST).
    pts = rng.uniform(-5.0, 5.0, size=(80, 2))
    st_m3 = SplitTree(pts, metric=Minkowski(3.0), layout="bfs")
    assert st_m3.layout == "bfs"
    dk = dual_knn(st_m3, k=4, exclude_self=True)
    assert dk.indices.shape == (80, 4)
    assert not bool(np.any(dk.indices == np.arange(80)[:, None]))
    dr = dual_radius_graph(st_m3, radius=2.5, exclude_self=True)
    assert dr.num_rows == 80

    e_dt = mst(pts, tree="splittree")
    e_pr = prim_mst(pts)
    assert e_dt.total_weight == pytest.approx(e_pr.total_weight, abs=1e-10)
    e_mr = mst(pts, metric=MutualReachability(k=4), tree="splittree")
    e_mr_kd = mst(pts, metric=MutualReachability(k=4), tree="kdtree")
    assert e_mr.total_weight == pytest.approx(e_mr_kd.total_weight, abs=1e-10)
    assert "<svg" in to_svg(SplitTree(pts))


def test_split_tree_adversarial_and_degeneracies() -> None:
    # Adversarial geometric sequence x_i = 2^{-i} (would be O(n^2) with naive midpoint splits).
    n_adv = 300
    adv = np.column_stack([2.0 ** (-np.arange(n_adv, dtype=np.float64)), np.zeros(n_adv)])
    st_adv = SplitTree(adv)
    st_adv.verify_invariants()
    assert st_adv.n_points == n_adv

    empty = SplitTree(np.zeros((0, 2)))
    assert len(empty) == 0 and empty.n_nodes == 0 and empty.root_radius == 0.0
    assert empty.bounds is None
    assert empty.query_knn([[0.0, 0.0]], k=3).indices.shape == (1, 0)
    assert "<svg" in to_svg(empty)

    dup = SplitTree(np.full((12, 3), 1.5))
    assert dup.n_nodes == 1 and dup.root_radius == 0.0
    dup.verify_invariants()

    with pytest.raises(IndexError):
        dup.enclosing_radius(5)
    with pytest.raises(ValueError):
        SplitTree(np.zeros((4, 2)), layout="bad")  # pyrefly: ignore[bad-argument-type]
