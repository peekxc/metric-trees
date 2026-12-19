"""Contains the Callahan–Kosaraju fair split tree for exact proximity search and WSPDs."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from ._core import _SplitTree
from .metrics import MetricSpec, normalize_lp_metric
from .types import (
    Distances,
    Indices,
    KnnResult,
    LayoutName,
    Points,
    RadiusGraph,
    SplitTreeStructure,
    as_points,
)
from .utility import ensure

_VALID_LAYOUTS = frozenset({"dfs", "bfs", "veb"})


class SplitTree:
    """Callahan–Kosaraju fair split tree built in worst-case $O(d n \\log n)$ time.

    This index recursively bisects the longest side of each subset's tight axis-aligned
    bounding box at its midpoint using partial split trees over sorted coordinate lists,
    exposing per-node enclosing ball radii alongside exact single-tree, dual-tree, and
    well-separated pair decomposition queries.

    Args:
        points: ``(n, d)`` numeric coordinates.
        metric: Coordinate $L_p$ metric name or [Minkowski][spatial_trees.metrics.Minkowski].
        p: Optional Minkowski order when ``metric="minkowski"``.
        layout: Initial arena memory layout (``"dfs"``, ``"bfs"``, or ``"veb"``).

    See Also:
        [Wspd][spatial_trees.wspd.Wspd], [KdTree][spatial_trees.kdtree.KdTree],
        [mst][spatial_trees.mst.mst]

    References:
        - Callahan, P. B., & Kosaraju, S. R. (1995). *A decomposition of multidimensional
          point sets with applications to $k$-nearest-neighbors and $n$-body potential
          fields*. Journal of the ACM, 42(1), 67–90.
    """

    def __init__(
        self,
        points: ArrayLike,
        *,
        metric: MetricSpec = "euclidean",
        p: float | None = None,
        layout: LayoutName = "dfs",
    ) -> None:
        pts = as_points(points, name="points")
        canonical, order = normalize_lp_metric(metric, p=p)
        ensure(layout in _VALID_LAYOUTS, f"layout must be 'dfs', 'bfs', or 'veb', got {layout!r}")
        self._core = _SplitTree(pts, metric=canonical, p=order)
        if layout != "dfs":
            self._core.compact(layout)

    def __len__(self) -> int:
        """Return the number of indexed points."""
        return self._core.n_points

    def __repr__(self) -> str:
        """Return a concise summary representation of this split tree."""
        return (
            f"SplitTree(n_points={self.n_points}, dim={self.dim}, "
            f"metric={self.metric!r}, n_nodes={self.n_nodes}, height={self.height}, "
            f"layout={self.layout!r})"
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
        """Return the number of nodes in the split tree arena."""
        return self._core.n_nodes

    @property
    def height(self) -> int:
        """Return the maximum depth of the split tree."""
        return self._core.height

    @property
    def metric(self) -> str:
        """Return the canonical metric identifier."""
        return self._core.metric

    @property
    def layout(self) -> str:
        """Return the active arena memory layout (``"dfs"``, ``"bfs"``, or ``"veb"``)."""
        return self._core.layout

    @property
    def root_radius(self) -> float:
        """Return the enclosing ball radius $\\rho_{\\text{root}}$ of the root bounding box."""
        return self._core.root_radius

    def enclosing_radius(self, node: int = 0) -> float:
        """Return the enclosing ball radius $\\rho_u = \\tfrac{1}{2} d(a_u, b_u)$ of ``node``.

        This method returns the radius of the smallest metric ball centered at the
        midpoint of ``node``'s tight bounding box $[a_u, b_u]$ that encloses all points
        in the subtree.

        Args:
            node: Zero-based arena node identifier (defaults to the root ``0``).

        Returns:
            Non-negative enclosing ball radius of ``node``.
        """
        return self._core.enclosing_radius(node)

    @property
    def bounds(self) -> tuple[Distances, Distances] | None:
        """Return the root tight bounding box ``(min_corner, max_corner)``, or ``None``."""
        return self._core.bounds()

    @property
    def points(self) -> Points:
        """Return indexed ``(n, d)`` coordinates in original caller order."""
        return self._core.points()

    def compact(self, layout: LayoutName = "veb") -> SplitTree:
        """Reorder the arena in-place into ``layout`` (``"dfs"``, ``"bfs"``, or ``"veb"``).

        Args:
            layout: Target contiguous memory layout.

        Returns:
            This split tree instance for chaining.
        """
        ensure(layout in _VALID_LAYOUTS, f"layout must be 'dfs', 'bfs', or 'veb', got {layout!r}")
        self._core.compact(layout)
        return self

    def verify_invariants(self) -> None:
        """Verify fair-split, tight-AABB, and enclosing-radius invariants on every node."""
        self._core.verify_invariants()

    def query_knn(self, queries: ArrayLike, k: int = 1, *, eps: float = 0.0) -> KnnResult:
        """Find exact or $(1 + \\varepsilon)$-approximate $k$ nearest neighbors per query.

        Args:
            queries: ``(m, d)`` query coordinate array.
            k: Requested number of nearest neighbors per query.
            eps: Non-negative relative approximation factor (``0.0`` guarantees exact results).

        Returns:
            [KnnResult][spatial_trees.types.KnnResult] with ``(m, k_eff)`` indices and distances.
        """
        ensure(k >= 0, f"k must be non-negative, got {k}")
        eps_f = float(eps)
        ensure(math.isfinite(eps_f) and eps_f >= 0.0, f"eps must be finite and >= 0, got {eps}")
        q = as_points(queries, name="queries")
        ensure(q.shape[1] == self.dim, f"queries dim {q.shape[1]} != tree dim {self.dim}")
        indices, distances = self._core.query_knn(q, k, eps_f)
        return KnnResult(indices=indices, distances=distances)

    def query_radius(self, queries: ArrayLike, radius: float) -> RadiusGraph:
        """Find all reference points within closed metric ball ``radius`` per query.

        Args:
            queries: ``(m, d)`` query coordinate array.
            radius: Non-negative closed search radius (may be ``math.inf``).

        Returns:
            [RadiusGraph][spatial_trees.types.RadiusGraph] storing CSR neighbors and distances.
        """
        r = float(radius)
        ensure((not math.isnan(r)) and r >= 0.0, f"radius must be non-negative, got {radius}")
        q = as_points(queries, name="queries")
        ensure(q.shape[1] == self.dim, f"queries dim {q.shape[1]} != tree dim {self.dim}")
        indptr, indices, data = self._core.query_radius(q, r)
        return RadiusGraph(indptr=indptr, indices=indices, data=data)

    def count_radius(self, queries: ArrayLike, radius: float) -> Indices:
        """Count reference points within closed metric ball ``radius`` per query.

        Args:
            queries: ``(m, d)`` query coordinate array.
            radius: Non-negative closed search radius (may be ``math.inf``).

        Returns:
            ``(m,)`` ``int64`` neighbor counts per query row.
        """
        r = float(radius)
        ensure((not math.isnan(r)) and r >= 0.0, f"radius must be non-negative, got {radius}")
        q = as_points(queries, name="queries")
        ensure(q.shape[1] == self.dim, f"queries dim {q.shape[1]} != tree dim {self.dim}")
        return self._core.count_radius(q, r)

    def query_box(self, low: ArrayLike, high: ArrayLike) -> Indices:
        """Return sorted indices of all points inside the closed box ``[low, high]``.

        Args:
            low: ``(d,)`` lower bounding-box corner.
            high: ``(d,)`` upper bounding-box corner.

        Returns:
            Sorted 1D ``int64`` array of matching point indices.
        """
        lo = np.ascontiguousarray(np.asarray(low, dtype=np.float64))
        hi = np.ascontiguousarray(np.asarray(high, dtype=np.float64))
        ensure(lo.shape == (self.dim,) and hi.shape == (self.dim,), "bounds shape mismatch")
        ok = bool(np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)) and np.all(lo <= hi))
        ensure(ok, "box bounds must be finite with low <= high along every axis")
        return self._core.query_box(lo, hi)

    def structure(self) -> SplitTreeStructure:
        """Export a read-only structural snapshot of the split tree arena.

        Returns:
            [SplitTreeStructure][spatial_trees.types.SplitTreeStructure] snapshot of the tree.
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
            max_side,
            radii,
            aabb_mins,
            aabb_maxs,
            points,
        ) = arrays
        return SplitTreeStructure(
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
            max_side=max_side,
            radii=radii,
            aabb_mins=aabb_mins,
            aabb_maxs=aabb_maxs,
            points=points,
        )
