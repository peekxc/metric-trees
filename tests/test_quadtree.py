"""Oracle, kernel-sum convergence, and custom expansion tests for 2D `QuadTree`."""

from __future__ import annotations

import math

import numpy as np
import pytest

from spatial_trees import (
    Cauchy,
    Gaussian,
    InverseDistance,
    InverseSquare,
    Laplace,
    Logarithmic,
    Matern32,
    QuadTree,
    ScalarCauchy,
    dual_knn,
    dual_radius_graph,
    mst,
    prim_mst,
)
from spatial_trees.quadtree import KernelSpec
from spatial_trees.types import Points


def _rel_l2(approx: np.ndarray, exact: np.ndarray) -> float:
    return float(np.linalg.norm(approx - exact) / np.linalg.norm(exact))


def test_quadtree_spatial_and_dual_tree_queries_match_oracles() -> None:
    rng = np.random.default_rng(51)
    refs = rng.uniform(-10.0, 10.0, size=(120, 2))
    queries = rng.uniform(-10.0, 10.0, size=(30, 2))
    tree = QuadTree(refs, leaf_size=6, max_depth=24)

    dmat = np.linalg.norm(queries[:, None, :] - refs[None, :, :], axis=2)
    exp_idx = np.argsort(dmat, axis=1, kind="stable")[:, :5]
    exp_dist = np.take_along_axis(dmat, exp_idx, axis=1)

    knn = tree.query_knn(queries, k=5)
    assert np.array_equal(knn.indices, exp_idx)
    assert np.allclose(knn.distances, exp_dist, atol=1e-11)

    rad = tree.query_radius(queries, radius=3.5)
    for qi in range(queries.shape[0]):
        got_i, got_d = rad.row(qi)
        mask = dmat[qi] <= 3.5
        e_i = np.flatnonzero(mask)
        ord_i = np.lexsort((e_i, dmat[qi, e_i]))
        e_i = e_i[ord_i]
        assert np.array_equal(got_i, e_i)
        assert np.allclose(got_d, dmat[qi, e_i], atol=1e-11)

    # Box query exactness.
    lo, hi = np.array([-4.0, -3.0]), np.array([3.5, 5.0])
    got_box = tree.query_box(lo, hi)
    exp_box = np.flatnonzero(
        (refs[:, 0] >= lo[0])
        & (refs[:, 0] <= hi[0])
        & (refs[:, 1] >= lo[1])
        & (refs[:, 1] <= hi[1])
    )
    assert np.array_equal(got_box, exp_box)

    # Dual-tree kNN, radius, and MST through QuadTree match Prim oracle.
    qt_knn = dual_knn(tree, k=4, exclude_self=True)
    qt_rad = dual_radius_graph(tree, radius=2.5, exclude_self=True)
    assert qt_knn.indices.shape == (120, 4)
    assert qt_rad.num_rows == 120
    qt_mst = mst(refs, tree="quadtree", leaf_size=6)
    pr_mst = prim_mst(refs)
    assert qt_mst.total_weight == pytest.approx(pr_mst.total_weight, abs=1e-10)


def test_barnes_hut_convergence_and_order2_accuracy() -> None:
    rng = np.random.default_rng(61)
    pts = rng.uniform(-8.0, 8.0, size=(120, 2))
    weights = rng.uniform(0.5, 2.5, size=120)
    tree = QuadTree(pts, weights=weights, leaf_size=4, max_depth=24)

    kernels: tuple[KernelSpec, ...] = (
        InverseSquare(eps=0.25),
        InverseDistance(eps=0.25),
        Cauchy(bandwidth=2.5),
        Gaussian(bandwidth=2.5),
        Logarithmic(eps=0.25),
        Laplace(bandwidth=2.5),
        ScalarCauchy(bandwidth=2.5),
        Matern32(bandwidth=2.5),
        "inverse_square",
        "gaussian",
        "laplace",
        "scalar_cauchy",
        "matern32",
    )
    no_self_skip = (Gaussian, Laplace, ScalarCauchy, Matern32)
    no_self_names = {"gaussian", "laplace", "scalar_cauchy", "matern32"}
    for kernel in kernels:
        ex_self = not isinstance(kernel, no_self_skip) and kernel not in no_self_names
        exact = tree.barnes_hut(
            kernel=kernel,
            order=0,
            theta=0.0,
            eps=0.25,
            bandwidth=2.5,
            exclude_self=ex_self,
        )
        assert exact.far_field_evals == 0
        ord0 = tree.barnes_hut(
            kernel=kernel,
            order=0,
            theta=0.5,
            eps=0.25,
            bandwidth=2.5,
            exclude_self=ex_self,
        )
        ord2 = tree.barnes_hut(
            kernel=kernel,
            order=2,
            theta=0.5,
            eps=0.25,
            bandwidth=2.5,
            exclude_self=ex_self,
        )
        assert ord0.far_field_evals > 0
        assert _rel_l2(ord2.values, exact.values) < _rel_l2(ord0.values, exact.values)

    # Exact formula check against vectorized NumPy for Laplace, ScalarCauchy, and Matern32.
    h = 2.5
    diff = pts[:, None, :] - pts[None, :, :]
    r2 = np.sum(diff * diff, axis=2)
    r = np.sqrt(r2)
    s3 = math.sqrt(3.0) * r / h
    expected_scalar = (
        (Laplace(h), np.exp(-r / h) @ weights),
        (ScalarCauchy(h), (1.0 / (1.0 + r2 / (h * h))) @ weights),
        (Matern32(h), ((1.0 + s3) * np.exp(-s3)) @ weights),
    )
    for ker, exp_vec in expected_scalar:
        got = tree.barnes_hut(kernel=ker, order=0, theta=0.0, exclude_self=False).values
        assert np.allclose(got, exp_vec, atol=1e-11)

    # Monotonic convergence as theta -> 0.
    exact_sq = tree.barnes_hut(kernel=InverseSquare(eps=0.25), theta=0.0)
    prev = math.inf
    for theta in (0.9, 0.5, 0.25, 0.0):
        res = tree.barnes_hut(kernel=InverseSquare(eps=0.25), theta=theta)
        err = _rel_l2(res.values, exact_sq.values)
        assert err <= prev + 1e-12
        prev = err
    assert prev <= 1e-12


def test_quadtree_custom_user_defined_kernel_expansion() -> None:
    """Verify caller-defined vector-valued kernel expansion evaluated in Python."""
    rng = np.random.default_rng(73)
    pts = rng.uniform(-5.0, 5.0, size=(45, 2))
    coeffs = rng.normal(size=(45, 2))  # 2D vector coefficients instead of scalar weights.
    tree = QuadTree(pts, leaf_size=4)

    def from_point(pos: Points, vec: Points) -> tuple[float, Points, Points]:
        w = float(np.linalg.norm(vec)) + 1e-12
        return (w, np.asarray(pos, dtype=np.float64), np.asarray(vec, dtype=np.float64))

    def merge(
        a: tuple[float, Points, Points],
        b: tuple[float, Points, Points],
    ) -> tuple[float, Points, Points]:
        wa, ca, va = a
        wb, cb, vb = b
        w = wa + wb
        return (w, (wa * ca + wb * cb) / w, va + vb)

    def center(summary: tuple[float, Points, Points]) -> Points:
        return summary[1]

    def direct(target: Points, src_pos: Points, vec: Points) -> Points:
        r = target - src_pos
        d2 = float(r[0] * r[0] + r[1] * r[1]) + 0.5
        return np.array([float(np.dot(vec, r)) / d2], dtype=np.float64)

    def far_field(target: Points, summary: tuple[float, Points, Points]) -> Points:
        return direct(target, summary[1], summary[2])

    exact = tree.evaluate_kernel(
        from_point=from_point,
        merge=merge,
        center=center,
        direct=direct,
        far_field=far_field,
        values=coeffs,
        theta=0.0,
    )
    approx = tree.evaluate_kernel(
        from_point=from_point,
        merge=merge,
        center=center,
        direct=direct,
        far_field=far_field,
        values=coeffs,
        theta=0.4,
    )
    assert exact.far_field_evals == 0
    assert approx.far_field_evals > 0
    assert _rel_l2(approx.values, exact.values) < 0.08


def test_quadtree_degeneracies_and_validation() -> None:
    empty = QuadTree(np.zeros((0, 2)))
    assert len(empty) == 0 and empty.n_nodes == 0
    assert empty.query_box([0.0, 0.0], [1.0, 1.0]).size == 0
    assert empty.query_knn([[0.0, 0.0]], k=3).indices.shape == (1, 0)
    assert empty.query_radius([[0.0, 0.0]], radius=1.0).nnz == 0
    assert empty.barnes_hut().values.shape == (0, 2)
    assert "QuadTree(" in repr(empty)

    dup = QuadTree(np.full((15, 2), -2.0), leaf_size=3, max_depth=8)
    assert dup.n_nodes == 1
    assert dup.query_radius([[-2.0, -2.0]], radius=0.0).nnz == 15

    pts = np.array([[0.0, 0.0], [1.0, 1.0]])
    qt = QuadTree(pts)
    invalid_calls = (
        lambda: QuadTree(np.zeros((4, 3))),
        lambda: QuadTree(pts, weights=[1.0]),
        lambda: QuadTree(pts, leaf_size=0),
        lambda: QuadTree(pts, max_depth=0),
        lambda: qt.query_box([2.0, 0.0], [1.0, 1.0]),
        lambda: qt.barnes_hut(theta=-0.1),
        lambda: qt.barnes_hut(order=3),  # pyrefly: ignore[bad-argument-type]
        lambda: qt.barnes_hut(kernel="unknown"),  # pyrefly: ignore[bad-argument-type]
        lambda: qt.barnes_hut(kernel="gaussian", bandwidth=0.0),
        lambda: qt.barnes_hut(kernel="inverse_square", eps=-1.0),
        lambda: InverseSquare(eps=-0.1),
        lambda: Gaussian(bandwidth=0.0),
    )
    for fn in invalid_calls:
        with pytest.raises(ValueError):
            fn()
