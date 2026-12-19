"""Contains the axis-aligned $k$-d tree spatial index."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from ._core import _KdTree
from .metrics import MetricSpec, normalize_lp_metric
from .types import (
    Distances,
    Indices,
    KdTreeStructure,
    KnnResult,
    LayoutName,
    Points,
    RadiusGraph,
    SplitRuleName,
    as_points,
)
from .utility import ensure

_VALID_SPLIT_RULES = frozenset({"sliding_midpoint", "median"})
_VALID_LAYOUTS = frozenset({"dfs", "bfs", "veb"})


class KdTree:
    """Axis-aligned binary space-partitioning index for exact queries in $\\mathbb{R}^d$.

    This class partitions a point set recursively with axis-aligned hyperplanes and
    answers exact $k$-nearest-neighbor and closed-ball radius queries under any
    coordinate-separable $L_p$ metric.

    Args:
        points: ``(n, d)`` numeric point coordinates.
        metric: $L_p$ metric name or [Minkowski][spatial_trees.metrics.Minkowski] descriptor.
        p: Optional Minkowski exponent when ``metric="minkowski"``.
        leaf_size: Maximum number of points stored in a leaf node.
        split_rule: Hyperplane splitting rule (``"sliding_midpoint"`` or ``"median"``).
        layout: Contiguous arena ordering (``"dfs"``, ``"bfs"``, or ``"veb"``).

    See Also:
        [Minkowski][spatial_trees.metrics.Minkowski], [KnnResult][spatial_trees.types.KnnResult],
        [RadiusGraph][spatial_trees.types.RadiusGraph]

    References:
        - Maneewongvatana, S., & Mount, D. M. (1999). *It's okay to be skinny, if your
          friends are fat*. Center for Geometric Computing, 4th Annual Workshop on
          Computational Geometry.
        - Bentley, J. L. (1975). *Multidimensional binary search trees used for
          associative searching*. Communications of the ACM, 18(9), 509–517.

    ??? question "Splitting rules"
        The ``"sliding_midpoint"`` rule bisects the longest side of the current cell
        and slides the cut to the nearest extreme point whenever the midpoint would
        leave an empty child, preserving bounded aspect ratios on clustered data. The
        ``"median"`` rule splits at the median along the coordinate axis of greatest
        data spread, guaranteeing $O(\\log n)$ tree height.

    ??? example "Exact nearest-neighbor and radius queries"
        ```python
        import numpy as np
        from spatial_trees import KdTree

        ## Build a 2D k-d tree
        pts = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [3.0, 3.0]])
        tree = KdTree(pts, leaf_size=2)

        ## Query 2 nearest neighbors for two query points
        res = tree.query_knn([[0.1, 0.1], [2.8, 2.9]], k=2)
        res.indices  # array([[0, 1], [3, 1]])

        ## Query all points within radius 1.5
        graph = tree.query_radius([[0.0, 0.0]], radius=1.5)
        graph.row(0)  # (array([0, 1]), array([0., 1.]))
        ```
    """

    def __init__(
        self,
        points: ArrayLike,
        *,
        metric: MetricSpec = "euclidean",
        p: float | None = None,
        leaf_size: int = 16,
        split_rule: SplitRuleName = "sliding_midpoint",
        layout: LayoutName = "dfs",
    ) -> None:
        pts = as_points(points, name="points")
        metric_name, order = normalize_lp_metric(metric, p=p)
        ensure(leaf_size >= 1, f"leaf_size must be at least 1, got {leaf_size}")
        ensure(
            split_rule in _VALID_SPLIT_RULES,
            f"split_rule must be 'sliding_midpoint' or 'median', got {split_rule!r}",
        )
        ensure(layout in _VALID_LAYOUTS, f"layout must be 'dfs', 'bfs', or 'veb', got {layout!r}")
        self._core = _KdTree(
            pts,
            metric=metric_name,
            p=order,
            leaf_size=leaf_size,
            split_rule=split_rule,
        )
        if layout != "dfs":
            self._core.compact(layout)

    def __len__(self) -> int:
        """Return the number of indexed points."""
        return self._core.n_points

    def __repr__(self) -> str:
        """Return a concise summary representation of this tree."""
        return (
            f"KdTree(n_points={self.n_points}, dim={self.dim}, "
            f"metric={self.metric!r}, split_rule={self.split_rule!r}, "
            f"leaf_size={self.leaf_size}, n_nodes={self.n_nodes}, height={self.height})"
        )

    @property
    def n_points(self) -> int:
        """Return the number of indexed points."""
        return self._core.n_points

    @property
    def dim(self) -> int:
        """Return the ambient coordinate dimensionality."""
        return self._core.dim

    @property
    def n_nodes(self) -> int:
        """Return the number of nodes in the tree arena."""
        return self._core.n_nodes

    @property
    def height(self) -> int:
        """Return the maximum depth of the tree."""
        return self._core.height

    @property
    def leaf_size(self) -> int:
        """Return the maximum point count per leaf node."""
        return self._core.leaf_size

    @property
    def metric(self) -> str:
        """Return the canonical metric identifier."""
        return self._core.metric

    @property
    def split_rule(self) -> str:
        """Return the splitting heuristic used to build this tree."""
        return self._core.split_rule

    @property
    def layout(self) -> str:
        """Return the current arena memory layout (``"dfs"``, ``"bfs"``, or ``"veb"``)."""
        return self._core.layout

    @property
    def bounds(self) -> tuple[Distances, Distances] | None:
        """Return the root tight bounding box ``(min_coords, max_coords)``, or ``None``."""
        return self._core.bounds()

    @property
    def points(self) -> Points:
        """Return indexed ``(n, d)`` coordinates in original caller order."""
        return self._core.points()

    def query_knn(self, queries: ArrayLike, k: int = 1, *, eps: float = 0.0) -> KnnResult:
        """Find exact or $(1 + \\varepsilon)$-approximate $k$ nearest reference points per query.

        This method searches the tree under its configured $L_p$ metric, clamping the
        returned column count to ``min(k, n_points)`` and breaking equal-distance ties
        by smaller reference point index.

        Args:
            queries: ``(m, d)`` query coordinates matching the tree's dimensionality.
            k: Requested number of nearest neighbors per query (non-negative integer).
            eps: Non-negative relative approximation factor (``0.0`` guarantees exact output).

        Returns:
            [KnnResult][spatial_trees.types.KnnResult] holding ``(m, k_eff)`` indices and distances.
        """
        ensure(k >= 0, f"k must be non-negative, got {k}")
        eps_f = float(eps)
        ensure(math.isfinite(eps_f) and eps_f >= 0.0, f"eps must be finite and >= 0, got {eps}")
        q = as_points(queries, name="queries")
        dim_msg = f"query dimension {q.shape[1]} does not match tree dim {self.dim}"
        ensure(q.shape[1] == self.dim, dim_msg)
        indices: Indices
        distances: Distances
        indices, distances = self._core.query_knn(q, k, eps_f)
        return KnnResult(indices=indices, distances=distances)

    def count_radius(self, queries: ArrayLike, radius: float) -> Indices:
        """Count reference points within closed metric radius ``radius`` of each query.

        This method uses whole-box acceptance to count enclosed subtrees in $O(1)$ time
        without materializing CSR neighbor arrays.

        Args:
            queries: ``(m, d)`` query coordinates matching the tree's dimensionality.
            radius: Non-negative closed search radius $r \\ge 0$ (may be ``math.inf``).

        Returns:
            ``(m,)`` ``int64`` array of neighbor counts per query row.
        """
        r = float(radius)
        rad_ok = (not math.isnan(r)) and r >= 0.0
        ensure(rad_ok, f"radius must be non-negative and non-NaN, got {radius}")
        q = as_points(queries, name="queries")
        dim_msg = f"query dimension {q.shape[1]} does not match tree dim {self.dim}"
        ensure(q.shape[1] == self.dim, dim_msg)
        return self._core.count_radius(q, r)

    def query_box(self, low: ArrayLike, high: ArrayLike) -> Indices:
        """Return sorted indices of points inside the closed box ``[low, high]``.

        This method prunes disjoint bounding boxes and accepts fully enclosed subtrees
        in bulk along all $d$ coordinate axes.

        Args:
            low: ``(d,)`` lower corner coordinates.
            high: ``(d,)`` upper corner coordinates satisfying ``low <= high`` elementwise.

        Returns:
            Sorted 1D ``int64`` array of matching caller point indices.
        """
        lo = np.ascontiguousarray(np.asarray(low, dtype=np.float64))
        hi = np.ascontiguousarray(np.asarray(high, dtype=np.float64))
        shape_ok = lo.shape == (self.dim,) and hi.shape == (self.dim,)
        ensure(shape_ok, f"low and high must each have shape ({self.dim},)")
        finite = bool(np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)))
        ensure(finite, "box bounds must contain only finite values")
        ordered = bool(np.all(lo <= hi))
        ensure(ordered, "box lower corner must satisfy low <= high along every axis")
        return self._core.query_box(lo, hi)

    def query_radius(self, queries: ArrayLike, radius: float) -> RadiusGraph:
        """Find all reference points within a closed metric ball around each query.

        This method returns every reference point $x$ satisfying $d(q, x) \\le r$ for
        each query row $q$, sorted by ascending distance within each compressed sparse row.

        Args:
            queries: ``(m, d)`` query coordinates matching the tree's dimensionality.
            radius: Non-negative closed search radius $r \\ge 0$ (may be ``math.inf``).

        Returns:
            [RadiusGraph][spatial_trees.types.RadiusGraph] storing CSR neighbors and distances.
        """
        r = float(radius)
        rad_ok = (not math.isnan(r)) and r >= 0.0
        ensure(rad_ok, f"radius must be non-negative and non-NaN, got {radius}")
        q = as_points(queries, name="queries")
        dim_msg = f"query dimension {q.shape[1]} does not match tree dim {self.dim}"
        ensure(q.shape[1] == self.dim, dim_msg)
        indptr, indices, data = self._core.query_radius(q, r)
        return RadiusGraph(indptr=indptr, indices=indices, data=data)

    def compact(self, layout: LayoutName = "veb") -> KdTree:
        """Reorder the internal node arena into ``"dfs"``, ``"bfs"``, or ``"veb"`` layout.

        This method permutes node slots and bounding-box buffers in $O(n)$ time for
        improved cache locality on read-heavy workloads without changing query outputs.

        Args:
            layout: Target contiguous memory ordering (defaults to cache-oblivious ``"veb"``).

        Returns:
            This $k$-d tree instance for chaining.
        """
        ensure(layout in _VALID_LAYOUTS, f"layout must be 'dfs', 'bfs', or 'veb', got {layout!r}")
        self._core.compact(layout)
        return self

    def structure(self) -> KdTreeStructure:
        """Export a read-only structural snapshot of the tree arena.

        This method returns flat NumPy arrays describing node links, split hyperplanes,
        tight bounding boxes, and indexed coordinates for programmatic inspection or
        visualization.

        Returns:
            [KdTreeStructure][spatial_trees.types.KdTreeStructure] snapshot of the tree.
        """
        meta, arrays = self._core.structure()
        n_points, dim, n_nodes, height = meta
        (
            left,
            right,
            parent,
            depth,
            counts,
            split_dim,
            split_val,
            aabb_mins,
            aabb_maxs,
            points,
        ) = arrays
        return KdTreeStructure(
            n_points=n_points,
            dim=dim,
            n_nodes=n_nodes,
            height=height,
            left=left,
            right=right,
            parent=parent,
            depth=depth,
            counts=counts,
            split_dim=split_dim,
            split_val=split_val,
            aabb_mins=aabb_mins,
            aabb_maxs=aabb_maxs,
            points=points,
        )
