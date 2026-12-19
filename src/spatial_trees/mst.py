"""Contains fast exact minimum spanning trees via Dual-Tree Borůvka and Prim's algorithm."""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from ._core import (
    dual_covertree_mst,
    dual_covertree_mutual_reachability_mst,
    dual_greedytree_mst,
    dual_greedytree_mutual_reachability_mst,
    dual_kdtree_mst,
    dual_kdtree_mutual_reachability_mst,
    dual_quadtree_mst,
    dual_quadtree_mutual_reachability_mst,
    prim_condensed_mst,
    prim_coords_mst,
    prim_square_mst,
)
from .covertree import CoverTree
from .dual_tree import SpatialTree, dual_knn
from .greedy_tree import GreedyTree
from .kdtree import KdTree
from .metrics import MetricSpec, MutualReachability, SpanningMetricSpec, normalize_cover_metric
from .quadtree import QuadTree
from .split_tree import SplitTree
from .types import (
    MstResult,
    Points,
    SplitRuleName,
    TraversalOrderName,
    TraversalStats,
    as_points,
)
from .utility import ensure, infer_condensed_size

type MstTreeKind = Literal["auto", "kdtree", "covertree", "greedytree", "splittree", "quadtree"]

_VALID_TRAVERSALS = frozenset({"dfs", "best_first", "bfs"})
_VALID_TREES = frozenset({"auto", "kdtree", "covertree", "greedytree", "splittree", "quadtree"})


def _build_mst_tree(
    arr: Points,
    *,
    canonical: str,
    order: float | None,
    tree_kind: MstTreeKind,
    leaf_size: int,
    split_rule: SplitRuleName,
    base: float,
) -> SpatialTree:
    if tree_kind == "quadtree":
        ensure(arr.shape[1] == 2, f"QuadTree requires 2D points, got shape {arr.shape}")
        ensure(canonical == "euclidean", f"QuadTree requires euclidean metric, got {canonical!r}")
        return QuadTree(arr, leaf_size=leaf_size)
    if tree_kind == "greedytree":
        return GreedyTree(arr, metric=canonical, p=order)
    if tree_kind == "splittree":
        return SplitTree(arr, metric=canonical, p=order)
    is_lp = canonical in ("euclidean", "manhattan", "chebyshev", "minkowski")
    if tree_kind == "covertree" or (tree_kind == "auto" and (not is_lp or arr.shape[1] > 16)):
        return CoverTree(arr, metric=canonical, p=order, base=base)
    return KdTree(arr, metric=canonical, p=order, leaf_size=leaf_size, split_rule=split_rule)


def _resolve_tree(
    data: SpatialTree | ArrayLike,
    *,
    metric: MetricSpec,
    p: float | None,
    leaf_size: int,
    split_rule: SplitRuleName,
    tree_kind: MstTreeKind,
    base: float,
) -> tuple[SpatialTree, Points | None]:
    if isinstance(data, (KdTree, CoverTree, GreedyTree, SplitTree, QuadTree)):
        pts = data.structure().points if data.dim == 2 else None
        return data, pts

    msg = f"unsupported tree kind {tree_kind!r}; expected one of {sorted(_VALID_TREES)}"
    ensure(tree_kind in _VALID_TREES, msg)
    arr = as_points(data, name="points")
    canonical, order = normalize_cover_metric(metric, p=p)
    built = _build_mst_tree(
        arr,
        canonical=canonical,
        order=order,
        tree_kind=tree_kind,
        leaf_size=leaf_size,
        split_rule=split_rule,
        base=base,
    )
    pts = arr if arr.shape[1] == 2 else None
    return built, pts


def _resolve_core_distances(
    tree: SpatialTree,
    *,
    k: int,
    core_distances: ArrayLike | None,
    traversal: TraversalOrderName,
    pruning: bool,
) -> np.ndarray:
    if core_distances is None:
        ensure(k >= 1, f"k must be at least 1, got {k}")
        if tree.n_points == 0:
            return np.zeros(0, dtype=np.float64)
        k_eff = min(k, tree.n_points)
        knn = dual_knn(tree, k=k_eff, traversal=traversal, pruning=pruning, exclude_self=False)
        return np.ascontiguousarray(knn.distances[:, k_eff - 1], dtype=np.float64)

    cores = np.ascontiguousarray(np.asarray(core_distances, dtype=np.float64))
    ensure(cores.ndim == 1, f"core_distances must be 1D, got {cores.ndim}D")
    ensure(
        cores.shape[0] == tree.n_points,
        f"core_distances length {cores.shape[0]} does not match n_points {tree.n_points}",
    )
    valid = bool(np.all(np.isfinite(cores)) and np.all(cores >= 0.0))
    ensure(valid, "core_distances must be finite and non-negative")
    return cores


def mst(
    data: SpatialTree | ArrayLike,
    *,
    metric: SpanningMetricSpec = "euclidean",
    p: float | None = None,
    tree: MstTreeKind = "auto",
    leaf_size: int = 16,
    split_rule: SplitRuleName = "sliding_midpoint",
    base: float = 1.3,
    traversal: TraversalOrderName = "dfs",
    pruning: bool = True,
) -> MstResult:
    """Compute an exact minimum spanning tree via metric-agnostic Dual-Tree Borůvka.

    This function connects a finite metric space with a minimum-weight acyclic spanning
    graph using iterative Borůvka rounds accelerated by component-aware dual-tree
    pruning. Passing a [MutualReachability][spatial_trees.metrics.MutualReachability]
    descriptor computes a density-adjusted mutual-reachability MST through the same
    interface.

    Args:
        data: Prebuilt [KdTree][spatial_trees.kdtree.KdTree],
            [CoverTree][spatial_trees.covertree.CoverTree],
            [GreedyTree][spatial_trees.greedy_tree.GreedyTree],
            [SplitTree][spatial_trees.split_tree.SplitTree],
            [QuadTree][spatial_trees.quadtree.QuadTree], or ``(n, d)`` numeric coordinates.
        metric: Metric specification (canonical name, [Minkowski][spatial_trees.metrics.Minkowski],
            or [MutualReachability][spatial_trees.metrics.MutualReachability]).
        p: Optional Minkowski order when ``metric="minkowski"``.
        tree: Index family when building from raw points (``"auto"``, ``"kdtree"``,
            ``"covertree"``, ``"greedytree"``, ``"splittree"``, or ``"quadtree"``).
        leaf_size: Leaf bucket size when constructing a $k$-d tree or quadtree.
        split_rule: Splitting rule when constructing a $k$-d tree.
        base: Scale base when constructing a cover tree.
        traversal: Dual-tree traversal order (``"dfs"``, ``"best_first"``, or ``"bfs"``).
        pruning: Whether component and lower-bound pruning are enabled.

    Returns:
        [MstResult][spatial_trees.types.MstResult] containing ``(n - 1, 2)`` edges, weights,
        and traversal statistics.

    See Also:
        [prim_mst][spatial_trees.mst.prim_mst],
        [Wspd.mst][spatial_trees.wspd.Wspd.mst],
        [dual_knn][spatial_trees.dual_tree.dual_knn]

    References:
        - March, W. B., Ram, P., & Gray, A. G. (2010). *Fast Euclidean minimum spanning
          tree: algorithm, analysis, and applications*. ACM SIGKDD, 603–612.

    ??? question "Formal definition"
        For a metric space $(X, d)$ with $n = \\lvert X \\rvert$ points, a minimum spanning
        tree $T^*$ minimizes total edge weight over all connected spanning trees $T$ on $X$:

        $$
        T^* \\in \\operatorname*{arg\\,min}_{T} \\sum_{\\{u, v\\} \\in E(T)} d(u, v).
        $$
    """
    ensure(traversal in _VALID_TRAVERSALS, f"invalid traversal order {traversal!r}")
    if isinstance(metric, MutualReachability):
        ensure(p is None, "specify p on MutualReachability(base=..., p=...), not on mst")
        return _mutual_reachability_mst(
            data,
            k=metric.k,
            core_distances=metric.core_distances,
            metric=metric.base,
            p=metric.p,
            tree=tree,
            leaf_size=leaf_size,
            split_rule=split_rule,
            base=base,
            traversal=traversal,
            pruning=pruning,
        )

    built, pts = _resolve_tree(
        data,
        metric=metric,
        p=p,
        leaf_size=leaf_size,
        split_rule=split_rule,
        tree_kind=tree,
        base=base,
    )
    cfg = (traversal, pruning, 0.0, False)
    if isinstance(built, KdTree):
        edges, weights, raw_stats = dual_kdtree_mst(built._core, cfg)
    elif isinstance(built, QuadTree):
        edges, weights, raw_stats = dual_quadtree_mst(built._core, cfg)
    elif isinstance(built, GreedyTree):
        edges, weights, raw_stats = dual_greedytree_mst(built._core, cfg)
    elif isinstance(built, SplitTree):
        edges, weights, raw_stats = built._core.mst(cfg)
    else:
        edges, weights, raw_stats = dual_covertree_mst(built._core, cfg)
    return MstResult(
        edges=edges,
        weights=weights,
        stats=TraversalStats(*raw_stats),
        points=pts,
    )


def _mutual_reachability_mst(
    data: SpatialTree | ArrayLike,
    *,
    k: int = 5,
    core_distances: ArrayLike | None = None,
    metric: MetricSpec = "euclidean",
    p: float | None = None,
    tree: MstTreeKind = "auto",
    leaf_size: int = 16,
    split_rule: SplitRuleName = "sliding_midpoint",
    base: float = 1.3,
    traversal: TraversalOrderName = "dfs",
    pruning: bool = True,
) -> MstResult:
    ensure(traversal in _VALID_TRAVERSALS, f"invalid traversal order {traversal!r}")
    built, pts = _resolve_tree(
        data,
        metric=metric,
        p=p,
        leaf_size=leaf_size,
        split_rule=split_rule,
        tree_kind=tree,
        base=base,
    )
    cores = _resolve_core_distances(
        built,
        k=k,
        core_distances=core_distances,
        traversal=traversal,
        pruning=pruning,
    )
    cfg = (traversal, pruning, 0.0, False)
    if isinstance(built, KdTree):
        edges, weights, raw_stats = dual_kdtree_mutual_reachability_mst(built._core, cores, cfg)
    elif isinstance(built, QuadTree):
        edges, weights, raw_stats = dual_quadtree_mutual_reachability_mst(built._core, cores, cfg)
    elif isinstance(built, GreedyTree):
        edges, weights, raw_stats = dual_greedytree_mutual_reachability_mst(built._core, cores, cfg)
    elif isinstance(built, SplitTree):
        edges, weights, raw_stats = built._core.mst(cfg, cores)
    else:
        edges, weights, raw_stats = dual_covertree_mutual_reachability_mst(built._core, cores, cfg)
    return MstResult(
        edges=edges,
        weights=weights,
        stats=TraversalStats(*raw_stats),
        points=pts,
    )


def prim_mst(
    data: ArrayLike,
    *,
    metric: MetricSpec = "euclidean",
    p: float | None = None,
    precomputed: bool = False,
    n_points: int | None = None,
) -> MstResult:
    """Compute an exact minimum spanning tree via reference Prim's algorithm.

    This function provides both a matrix-free on-demand $O(n^2)$-time / $O(n)$-memory
    implementation over coordinate arrays and a precomputed $\\binom{n}{2}$ or square
    distance-matrix implementation for validating and benchmarking Dual-Tree Borůvka.

    Args:
        data: ``(n, d)`` numeric coordinates when ``precomputed=False``, or a square
            ``(n, n)`` / condensed ``(n*(n-1)/2,)`` distance array when ``precomputed=True``.
        metric: Metric specification used for on-demand coordinate evaluation.
        p: Optional Minkowski exponent when ``metric="minkowski"``.
        precomputed: Treat ``data`` as a precomputed symmetric distance matrix or condensed
            upper-triangular vector instead of coordinates.
        n_points: Optional vertex count disambiguating ``n=0`` vs ``n=1`` for empty
            condensed vectors.

    Returns:
        [MstResult][spatial_trees.types.MstResult] containing ``(n - 1, 2)`` edges, weights,
        and base-case evaluation counts.
    """
    is_pre = precomputed or (isinstance(metric, str) and metric.strip().lower() == "precomputed")
    if is_pre:
        arr = np.ascontiguousarray(np.asarray(data, dtype=np.float64))
        finite_ok = bool(np.all(np.isfinite(arr)) and np.all(arr >= 0.0))
        ensure(finite_ok, "precomputed distances must be finite and non-negative")
        if arr.ndim == 2:
            ensure(arr.shape[0] == arr.shape[1], f"distance matrix must be square, got {arr.shape}")
            edges, weights, raw_stats = prim_square_mst(arr)
        else:
            ensure(arr.ndim == 1, f"precomputed data must be 1D or 2D, got {arr.ndim}D")
            n = infer_condensed_size(int(arr.shape[0])) if n_points is None else n_points
            ensure(n >= 0, f"n_points must be non-negative, got {n}")
            edges, weights, raw_stats = prim_condensed_mst(n, arr)
        return MstResult(edges=edges, weights=weights, stats=TraversalStats(*raw_stats))

    pts = as_points(data, name="points")
    canonical, order = normalize_cover_metric(metric, p=p)
    edges, weights, raw_stats = prim_coords_mst(pts, canonical, order)
    vis_pts = pts if pts.shape[1] == 2 else None
    return MstResult(
        edges=edges,
        weights=weights,
        stats=TraversalStats(*raw_stats),
        points=vis_pts,
    )
