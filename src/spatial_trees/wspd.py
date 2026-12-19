"""Contains Well-Separated Pair Decomposition (WSPD) and derived geometric algorithms."""

from __future__ import annotations

import math
from typing import Literal

from numpy.typing import ArrayLike

from ._core import _Wspd
from .covertree import CoverTree
from .greedy_tree import GreedyTree
from .metrics import MetricSpec
from .split_tree import SplitTree
from .types import (
    ClosestPairsResult,
    DiameterResult,
    Distances,
    Edges,
    Indices,
    KnnResult,
    MstResult,
    Points,
    SpannerResult,
    TraversalStats,
    WspdMstMethod,
    as_points,
)
from .utility import ensure

type WspdSourceTree = SplitTree | GreedyTree | CoverTree
type WspdTreeKind = Literal["splittree", "greedytree", "covertree"]
type WspdInput = Wspd | WspdSourceTree | ArrayLike

_VALID_TREE_KINDS = frozenset({"splittree", "greedytree", "covertree"})
_VALID_MST_METHODS = frozenset({"approx", "bcp"})


def _build_source_tree(
    data: WspdSourceTree | ArrayLike,
    *,
    metric: MetricSpec,
    p: float | None,
    tree: WspdTreeKind,
    base: float,
) -> WspdSourceTree:
    if isinstance(data, (SplitTree, GreedyTree, CoverTree)):
        return data
    ensure(tree in _VALID_TREE_KINDS, f"unsupported tree kind {tree!r}")
    pts = as_points(data, name="points")
    if tree == "greedytree":
        return GreedyTree(pts, metric=metric, p=p)
    if tree == "covertree":
        return CoverTree(pts, metric=metric, p=p, base=base)
    return SplitTree(pts, metric=metric, p=p)


class Wspd:
    """Well-Separated Pair Decomposition (WSPD) over a split, greedy, or cover tree.

    This index partitions all unordered pairs of distinct-location points into $m = O(s^d n)$
    well-separated node pairs $(u, v)$ satisfying $d(c_u, c_v) \\ge (s + 2)\\max(\\rho_u, \\rho_v)$,
    enabling exact closest-pair queries, $k$-closest pairs, geometric $t$-spanners,
    all-nearest neighbors, $(1 - \\varepsilon)$-approximate diameter, and exact or
    $(1 + \\varepsilon)$-approximate minimum spanning trees.

    Args:
        data: Prebuilt [SplitTree][spatial_trees.split_tree.SplitTree],
            [GreedyTree][spatial_trees.greedy_tree.GreedyTree],
            [CoverTree][spatial_trees.covertree.CoverTree], or ``(n, d)`` numeric coordinates.
        s: Positive separation factor $s > 0$ (use $s > 2$ for closest pair, all-NN, and MST;
            $s > 4$ for $t$-spanners and $(1 - 4/s)$-diameter).
        metric: Metric specification when building a tree from raw coordinates.
        p: Optional Minkowski order when ``metric="minkowski"``.
        tree: Underlying tree family when ``data`` is raw coordinates (default ``"splittree"``).
        base: Scale base when ``tree="covertree"``.

    See Also:
        [SplitTree][spatial_trees.split_tree.SplitTree],
        [closest_pair][spatial_trees.wspd.closest_pair],
        [t_spanner][spatial_trees.wspd.t_spanner],
        [approx_mst][spatial_trees.wspd.approx_mst]

    References:
        - Callahan, P. B., & Kosaraju, S. R. (1995). *A decomposition of multidimensional
          point sets with applications to $k$-nearest-neighbors and $n$-body potential
          fields*. Journal of the ACM, 42(1), 67–90.
    """

    def __init__(
        self,
        data: WspdSourceTree | ArrayLike,
        *,
        s: float = 2.5,
        metric: MetricSpec = "euclidean",
        p: float | None = None,
        tree: WspdTreeKind = "splittree",
        base: float = 1.3,
    ) -> None:
        s_val = float(s)
        ensure(math.isfinite(s_val) and s_val > 0.0, f"separation s must be finite > 0, got {s}")
        src_tree = _build_source_tree(data, metric=metric, p=p, tree=tree, base=base)
        self._tree: WspdSourceTree = src_tree
        self._core = _Wspd(src_tree._core, s_val)

    def __len__(self) -> int:
        """Return the number of well-separated node pairs $m = |\\mathcal{W}|$."""
        return self._core.n_pairs

    def __repr__(self) -> str:
        """Return a concise summary representation of this WSPD."""
        return (
            f"Wspd(n_points={self.n_points}, n_pairs={self.n_pairs}, "
            f"s={self.s:.4g}, tree={type(self._tree).__name__})"
        )

    @property
    def s(self) -> float:
        """Return the separation factor $s > 0$."""
        return self._core.s

    @property
    def n_points(self) -> int:
        """Return the number of indexed points."""
        return self._core.n_points

    @property
    def n_pairs(self) -> int:
        """Return the number of well-separated node pairs."""
        return self._core.n_pairs

    @property
    def tree(self) -> WspdSourceTree:
        """Return the underlying tree backing this decomposition."""
        return self._tree

    @property
    def pairs(self) -> Edges:
        """Return ``(m, 2)`` canonical arena node-pair indices ``(u, v)`` with ``u < v``."""
        return self._core.pairs()

    def representative_edges(self) -> tuple[Edges, Distances]:
        """Return ``(m, 2)`` representative point pairs and their exact metric distances."""
        return self._core.representative_edges()

    def pair_points(self, index: int) -> tuple[Indices, Indices]:
        """Return point index arrays ``(A_ids, B_ids)`` for well-separated pair ``index``."""
        return self._core.pair_points(index)

    def verify_invariants(self) -> None:
        """Verify separation bounds and exact partition invariants across all pairs."""
        self._core.verify_invariants()

    def closest_pair(self) -> tuple[int, int, float] | None:
        """Return the exact closest pair ``(i, j, distance)``, or ``None`` for $n < 2$.

        Requires separation factor $s > 2$.
        """
        return self._core.closest_pair()

    def k_closest_pairs(self, k: int) -> ClosestPairsResult:
        """Return the exact ``k`` closest unordered pairs sorted by ascending distance.

        Args:
            k: Number of closest pairs to return (clamped to $\\binom{n}{2}$).

        Returns:
            [ClosestPairsResult][spatial_trees.types.ClosestPairsResult] of pairs and distances.
        """
        ensure(k >= 0, f"k must be non-negative, got {k}")
        pairs, distances = self._core.k_closest_pairs(k)
        return ClosestPairsResult(pairs=pairs, distances=distances)

    def spanner(self) -> SpannerResult:
        """Extract the representative geometric $t$-spanner graph of this WSPD.

        When $s > 4$, the graph has certified stretch $t = (s + 4) / (s - 4)$.

        Returns:
            [SpannerResult][spatial_trees.types.SpannerResult] containing edges, weights, stretch.
        """
        edges, weights, stretch = self._core.spanner()
        pts = self._planar_points()
        return SpannerResult(edges=edges, weights=weights, stretch=stretch, points=pts)

    def diameter(self) -> DiameterResult:
        """Return a $(1 - 4/s)$-approximate diameter and certified upper bound.

        Returns:
            [DiameterResult][spatial_trees.types.DiameterResult] with farthest pair and bounds.
        """
        u, v, dist, ub, ratio = self._core.diameter()
        return DiameterResult(pair=(u, v), distance=dist, upper_bound=ub, approx_ratio=ratio)

    def all_nearest_neighbors(self, *, approx: bool = False) -> KnnResult:
        """Return exact or $(1 + 2/s)$-approximate 1-NN (excluding self) for every point.

        Requires separation factor $s > 2$.

        Args:
            approx: When ``True``, uses a single $O(|\\mathcal{W}|)$ representative scan yielding
                a $(1 + 2/s)$-approximation; when ``False``, refines candidate nodes exactly.

        Returns:
            [KnnResult][spatial_trees.types.KnnResult] of shape ``(n, 1)``.
        """
        indices, distances = self._core.all_nearest_neighbors(approx)
        return KnnResult(indices=indices, distances=distances)

    def mst(self, *, method: WspdMstMethod = "approx") -> MstResult:
        """Extract a minimum spanning tree from this WSPD (requires $s > 2$).

        Args:
            method: ``"approx"`` for a certified $(1 + 4/s)$-approximate MST via Kruskal on
                representative edges, or ``"bcp"`` for an exact MST via bichromatic closest
                pairs per WSPD pair.

        Returns:
            [MstResult][spatial_trees.types.MstResult] containing tree edges and weights.
        """
        ensure(method in _VALID_MST_METHODS, f"method must be 'approx' or 'bcp', got {method!r}")
        edges, weights, raw_stats = self._core.mst(method)
        return MstResult(
            edges=edges,
            weights=weights,
            stats=TraversalStats(*raw_stats),
            points=self._planar_points(),
        )

    def _planar_points(self) -> Points | None:
        if self._tree.dim == 2:
            return self._tree.points
        return None


def _ensure_wspd(
    data: WspdInput,
    *,
    min_s: float,
    metric: MetricSpec,
    p: float | None,
    tree: WspdTreeKind,
    base: float,
) -> Wspd:
    if isinstance(data, Wspd):
        ensure(
            data.s >= min_s - 1e-12,
            f"prebuilt Wspd has s={data.s}, which is smaller than required s >= {min_s:.4g}",
        )
        return data
    return Wspd(data, s=min_s, metric=metric, p=p, tree=tree, base=base)


def closest_pair(
    data: WspdInput,
    *,
    metric: MetricSpec = "euclidean",
    p: float | None = None,
    tree: WspdTreeKind = "splittree",
    base: float = 1.3,
) -> tuple[int, int, float] | None:
    """Compute the exact closest pair ``(i, j, distance)`` via WSPD.

    Args:
        data: Point array ``(n, d)``, tree, or prebuilt [Wspd][spatial_trees.wspd.Wspd] ($s > 2$).
        metric: Metric specification when building from raw coordinates.
        p: Optional Minkowski order when ``metric="minkowski"``.
        tree: Underlying tree family when building from raw coordinates.
        base: Scale base when constructing a cover tree.

    Returns:
        Tuple ``(i, j, distance)`` with ``i < j``, or ``None`` when $n < 2$.
    """
    w = _ensure_wspd(data, min_s=2.05, metric=metric, p=p, tree=tree, base=base)
    return w.closest_pair()


def k_closest_pairs(
    data: WspdInput,
    k: int,
    *,
    metric: MetricSpec = "euclidean",
    p: float | None = None,
    tree: WspdTreeKind = "splittree",
    base: float = 1.3,
) -> ClosestPairsResult:
    """Compute the exact ``k`` closest unordered pairs via best-first WSPD refinement.

    Args:
        data: Point array ``(n, d)``, tree, or prebuilt [Wspd][spatial_trees.wspd.Wspd].
        k: Number of closest pairs to return.
        metric: Metric specification when building from raw coordinates.
        p: Optional Minkowski order when ``metric="minkowski"``.
        tree: Underlying tree family when building from raw coordinates.
        base: Scale base when constructing a cover tree.

    Returns:
        [ClosestPairsResult][spatial_trees.types.ClosestPairsResult] sorted by distance.
    """
    w = (
        data
        if isinstance(data, Wspd)
        else Wspd(data, s=2.05, metric=metric, p=p, tree=tree, base=base)
    )
    return w.k_closest_pairs(k)


def t_spanner(
    data: WspdInput,
    t: float = 2.0,
    *,
    metric: MetricSpec = "euclidean",
    p: float | None = None,
    tree: WspdTreeKind = "splittree",
    base: float = 1.3,
) -> SpannerResult:
    """Construct a certified geometric $t$-spanner using separation $s = 4(t + 1) / (t - 1)$.

    Args:
        data: Point array ``(n, d)``, tree, or prebuilt [Wspd][spatial_trees.wspd.Wspd].
        t: Target stretch factor $t > 1$.
        metric: Metric specification when building from raw coordinates.
        p: Optional Minkowski order when ``metric="minkowski"``.
        tree: Underlying tree family when building from raw coordinates.
        base: Scale base when constructing a cover tree.

    Returns:
        [SpannerResult][spatial_trees.types.SpannerResult] with stretch $\\le t$.
    """
    t_val = float(t)
    ensure(math.isfinite(t_val) and t_val > 1.0, f"stretch t must be finite > 1, got {t}")
    req_s = 4.0 * (t_val + 1.0) / (t_val - 1.0)
    w = _ensure_wspd(data, min_s=req_s, metric=metric, p=p, tree=tree, base=base)
    return w.spanner()


def approx_diameter(
    data: WspdInput,
    eps: float = 0.05,
    *,
    metric: MetricSpec = "euclidean",
    p: float | None = None,
    tree: WspdTreeKind = "splittree",
    base: float = 1.3,
) -> DiameterResult:
    """Compute a $(1 - \\varepsilon)$-approximate diameter using separation $s = 4 / \\varepsilon$.

    Args:
        data: Point array ``(n, d)``, tree, or prebuilt [Wspd][spatial_trees.wspd.Wspd].
        eps: Relative error tolerance $0 < \\varepsilon < 1$.
        metric: Metric specification when building from raw coordinates.
        p: Optional Minkowski order when ``metric="minkowski"``.
        tree: Underlying tree family when building from raw coordinates.
        base: Scale base when constructing a cover tree.

    Returns:
        [DiameterResult][spatial_trees.types.DiameterResult] with farthest pair and bounds.
    """
    e_val = float(eps)
    ensure(math.isfinite(e_val) and 0.0 < e_val < 1.0, f"eps must be in (0, 1), got {eps}")
    w = _ensure_wspd(data, min_s=4.0 / e_val, metric=metric, p=p, tree=tree, base=base)
    return w.diameter()


def approx_mst(
    data: WspdInput,
    eps: float = 0.1,
    *,
    metric: MetricSpec = "euclidean",
    p: float | None = None,
    tree: WspdTreeKind = "splittree",
    base: float = 1.3,
) -> MstResult:
    """Compute a certified $(1 + \\varepsilon)$-approximate MST via WSPD Kruskal.

    Uses separation $s = \\max(4 / \\varepsilon, 2.05)$, guaranteeing total weight within
    $(1 + \\varepsilon) w(\\mathrm{MST})$ by the minimax bottleneck path property.

    Args:
        data: Point array ``(n, d)``, tree, or prebuilt [Wspd][spatial_trees.wspd.Wspd].
        eps: Positive relative error tolerance $\\varepsilon > 0$.
        metric: Metric specification when building from raw coordinates.
        p: Optional Minkowski order when ``metric="minkowski"``.
        tree: Underlying tree family when building from raw coordinates.
        base: Scale base when constructing a cover tree.

    Returns:
        [MstResult][spatial_trees.types.MstResult] with certified total weight.
    """
    e_val = float(eps)
    ensure(math.isfinite(e_val) and e_val > 0.0, f"eps must be finite > 0, got {eps}")
    req_s = max(4.0 / e_val, 2.05)
    w = _ensure_wspd(data, min_s=req_s, metric=metric, p=p, tree=tree, base=base)
    return w.mst(method="approx")
