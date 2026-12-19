"""Contains exact greedy permutations and binary hereditary greedy trees."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from ._core import _GreedyTree
from .metrics import MetricSpec, normalize_cover_metric
from .types import (
    GreedyPermutation,
    GreedyTreeStructure,
    Indices,
    KnnResult,
    LayoutName,
    Points,
    RadiusGraph,
    as_points,
)
from .utility import ensure, infer_condensed_size

_VALID_LAYOUTS = frozenset({"dfs", "bfs", "veb"})


class GreedyTree:
    """Binary hereditary ball tree built over an exact greedy permutation.

    This class constructs the $2n - 1$ node binary greedy tree of Chubet, Parikh, Sheehy,
    and Sheth (SOSA 2023) over an arbitrary metric space (Euclidean, $L_p$, cosine, or
    precomputed distances), supporting exact and $(1 + \\varepsilon)$-approximate $k$-NN,
    radius queries, dual-tree traversals, Dual-Tree Borůvka MST, and instant $r$-net
    prefix extraction.

    Args:
        points: ``(n, d)`` numeric coordinates.
        metric: Metric name or [Minkowski][spatial_trees.metrics.Minkowski] descriptor.
        p: Optional Minkowski exponent when ``metric="minkowski"``.
        start: Zero-based index of the initial seed point $p_0$ (ignored when ``n == 0``).
        layout: Arena memory layout (``"dfs"``, ``"bfs"``, or cache-oblivious ``"veb"``).

    See Also:
        [greedy_permutation][spatial_trees.greedy_tree.greedy_permutation],
        [CoverTree][spatial_trees.covertree.CoverTree],
        [KdTree][spatial_trees.kdtree.KdTree]

    References:
        - Chubet, O. A., Parikh, P., Sheehy, D. R., & Sheth, S. S. (2023). *Proximity
          search in the greedy tree*. Symposium on Simplicity in Algorithms (SOSA), 332–342.
    """

    def __init__(
        self,
        points: ArrayLike,
        *,
        metric: MetricSpec = "euclidean",
        p: float | None = None,
        start: int = 0,
        layout: LayoutName = "dfs",
    ) -> None:
        pts = as_points(points, name="points")
        metric_name, order = normalize_cover_metric(metric, p=p)
        ensure(layout in _VALID_LAYOUTS, f"layout must be 'dfs', 'bfs', or 'veb', got {layout!r}")
        if pts.shape[0] > 0:
            ensure(0 <= start < pts.shape[0], f"start index {start} out of range")
        self._core = _GreedyTree(pts, metric=metric_name, p=order, start=start, layout=layout)

    @classmethod
    def from_precomputed(
        cls,
        distances: ArrayLike,
        *,
        n_points: int | None = None,
        start: int = 0,
        layout: LayoutName = "dfs",
    ) -> GreedyTree:
        """Build a greedy tree from a square ``(n, n)`` or condensed distance matrix.

        Args:
            distances: Symmetric non-negative distance matrix or condensed upper triangle.
            n_points: Optional point count disambiguating ``n=0`` vs ``n=1`` when condensed.
            start: Zero-based seed point index $p_0$.
            layout: Arena memory layout (``"dfs"``, ``"bfs"``, or ``"veb"``).

        Returns:
            Constructed [GreedyTree][spatial_trees.greedy_tree.GreedyTree] over the finite metric.
        """
        ensure(layout in _VALID_LAYOUTS, f"layout must be 'dfs', 'bfs', or 'veb', got {layout!r}")
        arr = np.ascontiguousarray(np.asarray(distances, dtype=np.float64))
        valid = bool(np.all(np.isfinite(arr)) and np.all(arr >= 0.0))
        ensure(valid, "precomputed distances must be finite and non-negative")
        inst = cls.__new__(cls)
        if arr.ndim == 2:
            ensure(arr.shape[0] == arr.shape[1], f"distance matrix must be square, got {arr.shape}")
            if arr.shape[0] > 0:
                ensure(0 <= start < arr.shape[0], f"start index {start} out of range")
            inst._core = _GreedyTree.from_square(arr, start=start, layout=layout)
            return inst
        ensure(arr.ndim == 1, f"precomputed distances must be 1D or 2D, got {arr.ndim}D")
        n = infer_condensed_size(int(arr.shape[0])) if n_points is None else n_points
        ensure(n >= 0, f"n_points must be non-negative, got {n}")
        if n > 0:
            ensure(0 <= start < n, f"start index {start} out of range")
        inst._core = _GreedyTree.from_condensed(n, arr, start=start, layout=layout)
        return inst

    def __len__(self) -> int:
        """Return the number of indexed points."""
        return self._core.n_points

    def __repr__(self) -> str:
        """Return a concise summary representation of this greedy tree."""
        return (
            f"GreedyTree(n_points={self.n_points}, dim={self.dim}, metric={self.metric!r}, "
            f"n_nodes={self.n_nodes}, height={self.height})"
        )

    @property
    def n_points(self) -> int:
        """Return the number of indexed points."""
        return self._core.n_points

    @property
    def dim(self) -> int:
        """Return the ambient coordinate dimensionality (``0`` for precomputed metrics)."""
        return self._core.dim

    @property
    def n_nodes(self) -> int:
        """Return the number of nodes in the binary arena."""
        return self._core.n_nodes

    @property
    def height(self) -> int:
        """Return the maximum tree depth."""
        return self._core.height

    @property
    def metric(self) -> str:
        """Return the canonical metric identifier."""
        return self._core.metric

    @property
    def layout(self) -> str:
        """Return the current arena memory layout (``"dfs"``, ``"bfs"``, or ``"veb"``)."""
        return self._core.layout

    @property
    def points(self) -> Points:
        """Return stored ``(n, d)`` coordinates (empty for precomputed spaces)."""
        return self._core.points()

    @property
    def root_radius(self) -> float:
        """Return the exact covering radius of the root ball (``0.0`` when $n \\le 1$)."""
        if self.n_points <= 1:
            return 0.0
        return float(self.permutation.radii[1])

    @property
    def permutation(self) -> GreedyPermutation:
        """Return the exact [GreedyPermutation][spatial_trees.types.GreedyPermutation]."""
        order, preds, radii = self._core.permutation()
        return GreedyPermutation(order=order, predecessors=preds, radii=radii)

    def compact(self, layout: LayoutName = "veb") -> GreedyTree:
        """Reorder the binary node arena into ``"dfs"``, ``"bfs"``, or ``"veb"`` layout.

        Args:
            layout: Target contiguous arena ordering.

        Returns:
            This greedy tree instance for chaining.
        """
        ensure(layout in _VALID_LAYOUTS, f"layout must be 'dfs', 'bfs', or 'veb', got {layout!r}")
        self._core.compact(layout)
        return self

    def prefix_net(self, k: int) -> Indices:
        """Return the first ``k`` point indices of the greedy permutation (an exact $r_k$-net).

        Args:
            k: Requested prefix length ($k \\ge 0$).

        Returns:
            1D ``int64`` array of length ``min(k, n_points)``.
        """
        ensure(k >= 0, f"k must be non-negative, got {k}")
        return self._core.prefix_net(k)

    def net_at_radius(self, radius: float) -> Indices:
        """Return the maximal greedy prefix whose insertion radii are all $\\ge \\text{radius}$.

        Args:
            radius: Non-negative scale threshold.

        Returns:
            1D ``int64`` array of landmark point indices forming a covering net at ``radius``.
        """
        r = float(radius)
        ensure((not math.isnan(r)) and r >= 0.0, f"radius must be non-negative, got {radius}")
        return self._core.net_at_radius(r)

    def query_knn(self, queries: ArrayLike, k: int = 1, *, eps: float = 0.0) -> KnnResult:
        """Find exact or $(1 + \\varepsilon)$-approximate $k$ nearest neighbors per query.

        Args:
            queries: ``(m, d)`` query coordinates matching the tree's dimensionality.
            k: Number of nearest neighbors requested per query.
            eps: Non-negative relative approximation factor (``0.0`` guarantees exact output).

        Returns:
            [KnnResult][spatial_trees.types.KnnResult] with neighbor indices and distances.
        """
        ensure(k >= 0, f"k must be non-negative, got {k}")
        eps_f = float(eps)
        ensure(math.isfinite(eps_f) and eps_f >= 0.0, f"eps must be finite and >= 0, got {eps}")
        ensure(self.metric != "precomputed", "use dual_knn on precomputed GreedyTree instances")
        q = as_points(queries, name="queries")
        ensure(q.shape[1] == self.dim, f"query dim {q.shape[1]} != tree dim {self.dim}")
        indices, distances = self._core.query_knn(q, k, eps_f)
        return KnnResult(indices=indices, distances=distances)

    def query_radius(self, queries: ArrayLike, radius: float) -> RadiusGraph:
        """Find all reference points within closed metric radius ``radius`` of each query.

        Args:
            queries: ``(m, d)`` query coordinates.
            radius: Non-negative closed search radius (may be ``math.inf``).

        Returns:
            [RadiusGraph][spatial_trees.types.RadiusGraph] storing sorted CSR neighbors.
        """
        r = float(radius)
        ensure((not math.isnan(r)) and r >= 0.0, f"radius must be non-negative, got {radius}")
        ensure(self.metric != "precomputed", "use dual_radius_graph on precomputed GreedyTree")
        q = as_points(queries, name="queries")
        ensure(q.shape[1] == self.dim, f"query dim {q.shape[1]} != tree dim {self.dim}")
        indptr, indices, data = self._core.query_radius(q, r)
        return RadiusGraph(indptr=indptr, indices=indices, data=data)

    def count_radius(self, queries: ArrayLike, radius: float) -> Indices:
        """Count reference points within closed metric radius ``radius`` per query.

        This method uses whole-ball acceptance to count enclosed subtrees in $O(1)$ time
        without materializing CSR neighbor arrays.

        Args:
            queries: ``(m, d)`` query coordinates matching the tree's dimensionality.
            radius: Non-negative closed search radius (may be ``math.inf``).

        Returns:
            ``(m,)`` ``int64`` array of neighbor counts per query row.
        """
        r = float(radius)
        ensure((not math.isnan(r)) and r >= 0.0, f"radius must be non-negative, got {radius}")
        ensure(self.metric != "precomputed", "count_radius is unsupported on precomputed trees")
        q = as_points(queries, name="queries")
        ensure(q.shape[1] == self.dim, f"query dim {q.shape[1]} != tree dim {self.dim}")
        return self._core.count_radius(q, r)

    def verify_invariants(self) -> None:
        """Verify greedy monotonicity, predecessor distances, hereditary centers, and ball cover."""
        self._core.verify_invariants()

    def structure(self) -> GreedyTreeStructure:
        """Export a read-only structural snapshot for inspection and visualization."""
        (n_points, dim, n_nodes, height), arrays = self._core.structure()
        (
            left,
            right,
            parent,
            depth,
            centers,
            radii,
            permutation,
            predecessors,
            insertion_radii,
            points,
        ) = arrays
        return GreedyTreeStructure(
            n_points=n_points,
            dim=dim,
            n_nodes=n_nodes,
            height=height,
            left=left,
            right=right,
            parent=parent,
            depth=depth,
            centers=centers,
            radii=radii,
            permutation=permutation,
            predecessors=predecessors,
            insertion_radii=insertion_radii,
            points=points,
        )


def greedy_permutation(
    points: ArrayLike,
    *,
    metric: MetricSpec = "euclidean",
    p: float | None = None,
    start: int = 0,
) -> GreedyPermutation:
    """Compute an exact greedy permutation (Gonzalez farthest-point traversal) of ``points``.

    This function returns the full greedy ordering, nearest predecessor map, and
    monotonically non-increasing insertion radii in $O(n \\log \\Delta)$ time for doubling
    metric spaces.

    Args:
        points: ``(n, d)`` numeric coordinates.
        metric: Metric name or [Minkowski][spatial_trees.metrics.Minkowski] descriptor.
        p: Optional Minkowski exponent when ``metric="minkowski"``.
        start: Zero-based index of the initial seed point $p_0$.

    Returns:
        [GreedyPermutation][spatial_trees.types.GreedyPermutation] holding ``order``,
        ``predecessors``, and ``radii``.
    """
    return GreedyTree(points, metric=metric, p=p, start=start).permutation
