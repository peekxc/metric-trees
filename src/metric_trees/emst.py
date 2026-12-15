"""Contains fast exact EMST and mutual-reachability EMST via Dual-Tree Borůvka."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from ._core import (
    dual_covertree_emst,
    dual_covertree_mutual_reachability_emst,
    dual_greedytree_emst,
    dual_greedytree_mutual_reachability_emst,
    dual_kdtree_emst,
    dual_kdtree_mutual_reachability_emst,
    dual_quadtree_emst,
    dual_quadtree_mutual_reachability_emst,
    prim_condensed_emst,
    prim_coords_emst,
    prim_square_emst,
)
from .covertree import CoverTree
from .dual_tree import SpatialTree, dual_knn
from .greedy_tree import GreedyTree
from .kdtree import KdTree
from .metrics import MetricSpec, MutualReachability, SpanningMetricSpec, normalize_cover_metric
from .quadtree import QuadTree
from .types import (
    EmstResult,
    Points,
    SplitRuleName,
    TraversalOrderName,
    TraversalStats,
    as_points,
)
from .utility import ensure

type EmstTreeKind = Literal["auto", "kdtree", "covertree", "greedytree", "quadtree"]

_VALID_TRAVERSALS = frozenset({"dfs", "best_first", "bfs"})
_VALID_TREES = frozenset({"auto", "kdtree", "covertree", "greedytree", "quadtree"})


def _resolve_tree(
    data: SpatialTree | ArrayLike,
    *,
    metric: MetricSpec,
    p: float | None,
    leaf_size: int,
    split_rule: SplitRuleName,
    tree_kind: EmstTreeKind,
    base: float,
) -> tuple[SpatialTree, Points | None]:
    if isinstance(data, (KdTree, CoverTree, GreedyTree, QuadTree)):
        pts = data.structure().points if data.dim == 2 else None
        return data, pts

    msg = f"unsupported tree kind {tree_kind!r}; expected one of {sorted(_VALID_TREES)}"
    ensure(tree_kind in _VALID_TREES, msg)
    arr = as_points(data, name="points")
    canonical, order = normalize_cover_metric(metric, p=p)
    if tree_kind == "quadtree":
        ensure(arr.shape[1] == 2, f"QuadTree requires 2D points, got shape {arr.shape}")
        ensure(canonical == "euclidean", f"QuadTree requires euclidean metric, got {canonical!r}")
        return QuadTree(arr, leaf_size=leaf_size), arr
    if tree_kind == "greedytree":
        pts = arr if arr.shape[1] == 2 else None
        return GreedyTree(arr, metric=canonical, p=order), pts
    use_cover = tree_kind == "covertree" or (
        tree_kind == "auto" and (canonical == "cosine" or arr.shape[1] > 16)
    )
    if use_cover:
        built: SpatialTree = CoverTree(arr, metric=canonical, p=order, base=base)
    else:
        built = KdTree(arr, metric=canonical, p=order, leaf_size=leaf_size, split_rule=split_rule)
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


def emst(
    data: SpatialTree | ArrayLike,
    *,
    metric: SpanningMetricSpec = "euclidean",
    p: float | None = None,
    tree: EmstTreeKind = "auto",
    leaf_size: int = 16,
    split_rule: SplitRuleName = "sliding_midpoint",
    base: float = 1.3,
    traversal: TraversalOrderName = "dfs",
    pruning: bool = True,
) -> EmstResult:
    """Compute an exact minimum spanning tree via metric-agnostic Dual-Tree Borůvka.

    This function connects a finite metric space with a minimum-weight acyclic spanning
    graph using iterative Borůvka rounds accelerated by component-aware dual-tree
    pruning. Passing a [MutualReachability][metric_trees.metrics.MutualReachability]
    descriptor computes a density-adjusted mutual-reachability MST through the same
    interface.

    Args:
        data: Prebuilt [KdTree][metric_trees.kdtree.KdTree],
            [CoverTree][metric_trees.covertree.CoverTree], or ``(n, d)`` numeric coordinates.
        metric: Metric specification (canonical name, [Minkowski][metric_trees.metrics.Minkowski],
            or [MutualReachability][metric_trees.metrics.MutualReachability]).
        p: Optional Minkowski order when ``metric="minkowski"``.
        tree: Index family when building from raw points (``"auto"``, ``"kdtree"``,
            or ``"covertree"``).
        leaf_size: Leaf bucket size when constructing a $k$-d tree.
        split_rule: Splitting rule when constructing a $k$-d tree.
        base: Scale base when constructing a cover tree.
        traversal: Dual-tree traversal order (``"dfs"``, ``"best_first"``, or ``"bfs"``).
        pruning: Whether component and lower-bound pruning are enabled.

    Returns:
        [EmstResult][metric_trees.types.EmstResult] containing ``(n - 1, 2)`` edges, weights,
        and traversal statistics.

    See Also:
        [mutual_reachability_emst][metric_trees.emst.mutual_reachability_emst],
        [dual_knn][metric_trees.dual_tree.dual_knn]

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
        ensure(p is None, "specify p on MutualReachability(base=..., p=...), not on emst")
        return mutual_reachability_emst(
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
        edges, weights, raw_stats = dual_kdtree_emst(built._core, cfg)
    elif isinstance(built, QuadTree):
        edges, weights, raw_stats = dual_quadtree_emst(built._core, cfg)
    elif isinstance(built, GreedyTree):
        edges, weights, raw_stats = dual_greedytree_emst(built._core, cfg)
    else:
        edges, weights, raw_stats = dual_covertree_emst(built._core, cfg)
    return EmstResult(
        edges=edges,
        weights=weights,
        stats=TraversalStats(*raw_stats),
        points=pts,
    )


def mutual_reachability_emst(
    data: SpatialTree | ArrayLike,
    *,
    k: int = 5,
    core_distances: ArrayLike | None = None,
    metric: MetricSpec = "euclidean",
    p: float | None = None,
    tree: EmstTreeKind = "auto",
    leaf_size: int = 16,
    split_rule: SplitRuleName = "sliding_midpoint",
    base: float = 1.3,
    traversal: TraversalOrderName = "dfs",
    pruning: bool = True,
) -> EmstResult:
    """Compute the exact mutual-reachability minimum spanning tree via Dual-Tree Borůvka.

    This convenience function evaluates Dual-Tree Borůvka with the
    [MutualReachability][metric_trees.metrics.MutualReachability] distance wrapper,
    either from caller-supplied core distances or by computing $k$-th nearest-neighbor
    core distances automatically.

    Args:
        data: Prebuilt [KdTree][metric_trees.kdtree.KdTree],
            [CoverTree][metric_trees.covertree.CoverTree], or ``(n, d)`` numeric coordinates.
        k: Neighborhood size defining per-point core distances when ``core_distances`` is
            omitted (counting self, so ``k=1`` yields zero core distances).
        core_distances: Optional ``(n,)`` non-negative core distances overriding ``k``.
        metric: Base metric specification used when ``data`` is a point array.
        p: Optional Minkowski order when ``metric="minkowski"``.
        tree: Index family when building from raw points (``"auto"``, ``"kdtree"``,
            or ``"covertree"``).
        leaf_size: Leaf bucket size when constructing a $k$-d tree.
        split_rule: Splitting rule when constructing a $k$-d tree.
        base: Scale base when constructing a cover tree.
        traversal: Dual-tree traversal order (``"dfs"``, ``"best_first"``, or ``"bfs"``).
        pruning: Whether component and lower-bound pruning are enabled.

    Returns:
        [EmstResult][metric_trees.types.EmstResult] containing ``(n - 1, 2)`` edges, weights,
        and traversal statistics.
    """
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
        edges, weights, raw_stats = dual_kdtree_mutual_reachability_emst(built._core, cores, cfg)
    elif isinstance(built, QuadTree):
        edges, weights, raw_stats = dual_quadtree_mutual_reachability_emst(built._core, cores, cfg)
    elif isinstance(built, GreedyTree):
        edges, weights, raw_stats = dual_greedytree_mutual_reachability_emst(
            built._core, cores, cfg
        )
    else:
        edges, weights, raw_stats = dual_covertree_mutual_reachability_emst(built._core, cores, cfg)
    return EmstResult(
        edges=edges,
        weights=weights,
        stats=TraversalStats(*raw_stats),
        points=pts,
    )


def _infer_condensed_n(length: int) -> int:
    if length == 0:
        return 0
    disc = 1 + 8 * length
    root = math.isqrt(disc)
    valid = root * root == disc and (1 + root) % 2 == 0
    ensure(valid, f"condensed vector length {length} is not a valid n*(n-1)/2")
    return (1 + root) // 2


def prim_emst(
    data: ArrayLike,
    *,
    metric: MetricSpec = "euclidean",
    p: float | None = None,
    precomputed: bool = False,
    n_points: int | None = None,
) -> EmstResult:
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
        [EmstResult][metric_trees.types.EmstResult] containing ``(n - 1, 2)`` edges, weights,
        and base-case evaluation counts.
    """
    is_pre = precomputed or (isinstance(metric, str) and metric.strip().lower() == "precomputed")
    if is_pre:
        arr = np.ascontiguousarray(np.asarray(data, dtype=np.float64))
        finite_ok = bool(np.all(np.isfinite(arr)) and np.all(arr >= 0.0))
        ensure(finite_ok, "precomputed distances must be finite and non-negative")
        if arr.ndim == 2:
            ensure(arr.shape[0] == arr.shape[1], f"distance matrix must be square, got {arr.shape}")
            edges, weights, raw_stats = prim_square_emst(arr)
        else:
            ensure(arr.ndim == 1, f"precomputed data must be 1D or 2D, got {arr.ndim}D")
            n = _infer_condensed_n(int(arr.shape[0])) if n_points is None else n_points
            ensure(n >= 0, f"n_points must be non-negative, got {n}")
            edges, weights, raw_stats = prim_condensed_emst(n, arr)
        return EmstResult(edges=edges, weights=weights, stats=TraversalStats(*raw_stats))

    pts = as_points(data, name="points")
    canonical, order = normalize_cover_metric(metric, p=p)
    edges, weights, raw_stats = prim_coords_emst(pts, canonical, order)
    vis_pts = pts if pts.shape[1] == 2 else None
    return EmstResult(
        edges=edges,
        weights=weights,
        stats=TraversalStats(*raw_stats),
        points=vis_pts,
    )
