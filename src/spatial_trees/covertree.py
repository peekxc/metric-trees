"""Contains the Simplified Nearest-Ancestor Cover Tree for general metric spaces."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from ._core import _CoverTree
from .metrics import MetricSpec, normalize_cover_metric
from .types import (
    CoverTreeStructure,
    Distances,
    Indices,
    KnnResult,
    Points,
    RadiusGraph,
    as_points,
)
from .utility import ensure, infer_condensed_size


def _validate_base(base: float) -> float:
    b = float(base)
    valid = math.isfinite(b) and b > 1.0
    ensure(valid, f"base must be finite and strictly greater than 1.0, got {base}")
    return b


class CoverTree:
    """Simplified nearest-ancestor cover tree for arbitrary metric spaces.

    This class indexes points in any metric space satisfying the triangle inequality—
    including Euclidean, $L_p$, angular/cosine, and precomputed finite distance spaces—
    with dynamic point insertion and removal alongside flat arena compaction for
    dual-tree queries and spanning trees.

    Args:
        points: ``(n, d)`` numeric point coordinates.
        metric: Metric name or [Minkowski][spatial_trees.metrics.Minkowski] descriptor.
        p: Optional Minkowski exponent when ``metric="minkowski"``.
        base: Geometric scale base $b > 1$ (default ``1.3``).

    See Also:
        [CoverTree.from_precomputed][spatial_trees.covertree.CoverTree.from_precomputed],
        [KdTree][spatial_trees.kdtree.KdTree], [mst][spatial_trees.mst.mst]

    References:
        - Izbicki, M., & Shelton, C. R. (2015). *Faster cover trees*. ICML, 1162–1170.
        - Beygelzimer, A., Kakade, S., & Langford, J. (2006). *Cover trees for nearest
          neighbor*. ICML, 97–104.

    ??? question "Structural invariants"
        Every logical node $p$ at integer scale $i$ with base $b > 1$ satisfies
        covering ($d(p, c) \\le b^i$ for every child $c$), sibling separation
        ($d(c_1, c_2) > b^j$ for distinct children at scale $j$), and the
        nearest-ancestor invariant (every descendant $q$ of $c$ is at least as close
        to $c$ as to any sibling of $c$ at the same scale), while caching the exact
        furthest descendant distance for triangle-inequality pruning.
    """

    def __init__(
        self,
        points: ArrayLike,
        *,
        metric: MetricSpec = "euclidean",
        p: float | None = None,
        base: float = 1.3,
        _core: _CoverTree | None = None,
    ) -> None:
        if _core is not None:
            self._core = _core
            return
        pts = as_points(points, name="points")
        metric_name, order = normalize_cover_metric(metric, p=p)
        b = _validate_base(base)
        self._core = _CoverTree(pts, metric=metric_name, p=order, base=b)

    @classmethod
    def from_precomputed(
        cls,
        distances: ArrayLike,
        *,
        n_points: int | None = None,
        base: float = 1.3,
    ) -> CoverTree:
        """Construct a cover tree over an arbitrary finite metric space.

        This factory accepts either a square symmetric distance matrix or a condensed
        upper-triangular distance vector of length $n(n - 1)/2$.

        Args:
            distances: ``(n, n)`` square distance matrix or ``(n*(n-1)/2,)`` condensed vector.
            n_points: Optional vertex count required only to disambiguate ``n=0`` vs ``n=1``
                for an empty condensed vector.
            base: Geometric scale base $b > 1$ (default ``1.3``).

        Returns:
            Constructed [CoverTree][spatial_trees.covertree.CoverTree] over the finite space.
        """
        b = _validate_base(base)
        arr = np.ascontiguousarray(np.asarray(distances, dtype=np.float64))
        all_finite = bool(np.all(np.isfinite(arr)))
        ensure(all_finite, "distances must contain only finite values")
        non_neg = bool(np.all(arr >= 0.0))
        ensure(non_neg, "distances must be non-negative")

        if arr.ndim == 2:
            ensure(
                arr.shape[0] == arr.shape[1],
                f"square distance matrix must have shape (n, n), got {arr.shape}",
            )
            core = _CoverTree.from_square(arr, base=b)
            return cls(np.zeros((0, 1)), _core=core)

        ensure(arr.ndim == 1, f"distances must be 1D condensed or 2D square, got {arr.ndim}D")
        n = infer_condensed_size(int(arr.shape[0])) if n_points is None else n_points
        ensure(n >= 0, f"n_points must be non-negative, got {n}")
        core = _CoverTree.from_condensed(n, arr, base=b)
        return cls(np.zeros((0, 1)), _core=core)

    def __len__(self) -> int:
        """Return the number of indexed points."""
        return self._core.n_points

    def __repr__(self) -> str:
        """Return a concise summary representation of this cover tree."""
        return (
            f"CoverTree(n_points={self.n_points}, dim={self.dim}, "
            f"metric={self.metric!r}, base={self.base}, n_nodes={self.n_nodes})"
        )

    @property
    def n_points(self) -> int:
        """Return the number of indexed points."""
        return self._core.n_points

    @property
    def dim(self) -> int:
        """Return the ambient coordinate dimensionality (``0`` for precomputed spaces)."""
        return self._core.dim

    @property
    def n_nodes(self) -> int:
        """Return the number of logical cover nodes."""
        return self._core.n_nodes

    @property
    def n_arena_nodes(self) -> int:
        """Return the number of compacted arena nodes exposed to dual-tree traversals."""
        return self._core.n_arena_nodes

    @property
    def base(self) -> float:
        """Return the geometric scale base $b > 1$."""
        return self._core.base

    @property
    def metric(self) -> str:
        """Return the canonical metric identifier."""
        return self._core.metric

    @property
    def height(self) -> int:
        """Return the maximum depth of the logical cover hierarchy."""
        return self._core.height

    @property
    def root_radius(self) -> float:
        """Return the cached maximum distance from the root representative to any point."""
        return self._core.root_radius

    @property
    def level_range(self) -> tuple[int, int] | None:
        """Return ``(min_level, max_level)`` across logical cover nodes, or ``None`` if empty."""
        return self._core.level_range

    @property
    def level_counts(self) -> dict[int, int]:
        """Return a sorted mapping ``{level: node_count}`` across active scale levels."""
        return dict(self._core.level_counts())

    @property
    def points(self) -> Points:
        """Return a copy of the stored ``(n, d)`` coordinates (empty for precomputed spaces)."""
        return self._core.points()

    def net_at_level(self, level: int) -> Indices:
        """Return sorted point indices forming the cover set $C_{\\text{level}}$.

        This method returns the root representative together with every logical node at
        scale $\\ge \\text{level}$, giving a monotone hierarchy of multi-scale covers.

        Args:
            level: Integer scale threshold.

        Returns:
            Sorted 1D ``int64`` array of representative point indices.
        """
        return self._core.net_at_level(level)

    def net_at_radius(self, radius: float) -> Indices:
        """Return sorted point indices forming an exact covering net at ``radius``.

        Every indexed point lies within exact metric distance $\\le \\text{radius}$ of at
        least one returned representative, using each node's cached exact ``max_dist``.

        Args:
            radius: Non-negative covering radius.

        Returns:
            Sorted 1D ``int64`` array of representative point indices.
        """
        r = float(radius)
        ensure((not math.isnan(r)) and r >= 0.0, f"radius must be non-negative, got {radius}")
        return self._core.net_at_radius(r)

    def insert(self, points: ArrayLike) -> int | Indices:
        """Insert one coordinate point ``(d,)`` or a batch ``(m, d)`` in place.

        This method appends coordinate vectors while preserving all four cover-tree
        invariants, compacting the internal arena once per call.

        Args:
            points: Single ``(d,)`` coordinate vector or ``(m, d)`` coordinate matrix.

        Returns:
            Zero-based integer index for a single point, or ``(m,)`` ``int64`` array of
            assigned point indices for a 2D batch.

        !!! warning
            This method mutates the tree in place and is only supported for coordinate-backed
            cover trees (not precomputed distance matrices).
        """
        ensure(self.metric != "precomputed", "insert is not supported for precomputed cover trees")
        arr = np.ascontiguousarray(np.asarray(points, dtype=np.float64))
        if arr.ndim == 1:
            ensure(arr.shape[0] == self.dim, f"point length {arr.shape[0]} != tree dim {self.dim}")
            all_finite = bool(np.all(np.isfinite(arr)))
            ensure(all_finite, "point must contain only finite values")
            return int(self._core.insert(arr.reshape(1, self.dim))[0])
        pts = as_points(arr, name="points")
        ensure(pts.shape[1] == self.dim, f"points dim {pts.shape[1]} != tree dim {self.dim}")
        return self._core.insert(pts)

    def remove(self, indices: int | ArrayLike) -> None:
        """Remove one point index or a 1D batch of unique point indices in place.

        This method detaches removed points, reinserts orphaned descendants while
        preserving cover-tree invariants, and compacts the arena once so surviving
        indices remain dense in ``0..len(tree)`` (matching ``np.delete``).

        Args:
            indices: Single zero-based point index or 1D array-like of unique indices.

        !!! warning
            This method mutates the tree in place and shifts surviving point indices to
            remain dense in ``0..len(tree)``.
        """
        ensure(self.metric != "precomputed", "remove is not supported for precomputed cover trees")
        if isinstance(indices, (int, np.integer)):
            idx = int(indices)
            ensure(0 <= idx < self.n_points, f"index {idx} out of range for {self.n_points} points")
            self._core.remove(np.array([idx], dtype=np.int64))
            return
        arr = np.ascontiguousarray(np.asarray(indices, dtype=np.int64))
        ensure(arr.ndim == 1, f"indices must be an int or 1D array, got {arr.ndim}D")
        self._core.remove(arr)

    def compact(self) -> CoverTree:
        """Rebuild the flat contiguous dual-tree arena in $O(n)$ preorder.

        Returns:
            This cover tree instance for chaining.
        """
        self._core.compact()
        return self

    def verify_invariants(self) -> None:
        """Verify nesting, covering, sibling separation, nearest-ancestor, and ``max_dist`` bounds.

        This diagnostic method raises ``ValueError`` if any cover-tree structural invariant
        is violated.
        """
        self._core.verify_invariants()

    def query_knn(self, queries: ArrayLike, k: int = 1, *, eps: float = 0.0) -> KnnResult:
        """Find exact or $(1 + \\varepsilon)$-approximate $k$ nearest reference points per query.

        This method traverses the cover tree with best-first triangle-inequality pruning,
        clamping returned columns to ``min(k, n_points)``.

        Args:
            queries: ``(m, d)`` query coordinates matching the tree's dimensionality.
            k: Requested number of nearest neighbors per query (non-negative integer).
            eps: Non-negative relative approximation factor (``0.0`` guarantees exact output).

        Returns:
            [KnnResult][spatial_trees.types.KnnResult] holding ``(m, k_eff)`` indices and distances.
        """
        ensure(self.metric != "precomputed", "use dual_knn for precomputed cover trees")
        ensure(k >= 0, f"k must be non-negative, got {k}")
        eps_f = float(eps)
        ensure(math.isfinite(eps_f) and eps_f >= 0.0, f"eps must be finite and >= 0, got {eps}")
        q = as_points(queries, name="queries")
        ensure(q.shape[1] == self.dim, f"query dim {q.shape[1]} != tree dim {self.dim}")
        indices: Indices
        distances: Distances
        indices, distances = self._core.query_knn(q, k, eps_f)
        return KnnResult(indices=indices, distances=distances)

    def count_radius(self, queries: ArrayLike, radius: float) -> Indices:
        """Count reference points within closed metric radius ``radius`` of each query.

        This method uses whole-subtree acceptance to count enclosed balls in $O(1)$ time
        without materializing CSR neighbor arrays.

        Args:
            queries: ``(m, d)`` query coordinates matching the tree's dimensionality.
            radius: Non-negative closed search radius (may be ``math.inf``).

        Returns:
            ``(m,)`` ``int64`` array of neighbor counts per query row.
        """
        ensure(self.metric != "precomputed", "count_radius is unsupported for precomputed trees")
        r = float(radius)
        rad_ok = (not math.isnan(r)) and r >= 0.0
        ensure(rad_ok, f"radius must be non-negative and non-NaN, got {radius}")
        q = as_points(queries, name="queries")
        ensure(q.shape[1] == self.dim, f"query dim {q.shape[1]} != tree dim {self.dim}")
        return self._core.count_radius(q, r)

    def query_radius(self, queries: ArrayLike, radius: float) -> RadiusGraph:
        """Find all reference points within a closed metric ball around each query.

        This method returns every point $x$ satisfying $d(q, x) \\le r$ for each query row
        $q$, sorted by ascending distance within each compressed sparse row.

        Args:
            queries: ``(m, d)`` query coordinates matching the tree's dimensionality.
            radius: Non-negative closed search radius (may be ``math.inf``).

        Returns:
            [RadiusGraph][spatial_trees.types.RadiusGraph] storing CSR neighbors and distances.
        """
        ensure(self.metric != "precomputed", "use dual_radius_graph for precomputed cover trees")
        r = float(radius)
        rad_ok = (not math.isnan(r)) and r >= 0.0
        ensure(rad_ok, f"radius must be non-negative and non-NaN, got {radius}")
        q = as_points(queries, name="queries")
        ensure(q.shape[1] == self.dim, f"query dim {q.shape[1]} != tree dim {self.dim}")
        indptr, indices, data = self._core.query_radius(q, r)
        return RadiusGraph(indptr=indptr, indices=indices, data=data)

    def structure(self) -> CoverTreeStructure:
        """Export a read-only structural snapshot of the logical cover hierarchy.

        This method returns flat NumPy arrays describing representative point indices,
        parent links, scale levels, cached descendant radii, and coordinates.

        Returns:
            [CoverTreeStructure][spatial_trees.types.CoverTreeStructure] snapshot of the tree.
        """
        meta, arrays = self._core.structure()
        n_points, dim, n_nodes, base = meta
        point_ids, parent, level, max_dist, counts, points = arrays
        return CoverTreeStructure(
            n_points=n_points,
            dim=dim,
            n_nodes=n_nodes,
            base=base,
            point_ids=point_ids,
            parent=parent,
            level=level,
            max_dist=max_dist,
            counts=counts,
            points=points,
        )
