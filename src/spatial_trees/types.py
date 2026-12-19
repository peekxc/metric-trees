"""Contains named array aliases, query result containers, and array normalization helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .utility import ensure

type Points = NDArray[np.float64]
"""Row-major coordinate array of shape ``(n, d)`` storing ``float64`` coordinates."""

type Distances = NDArray[np.float64]
"""Non-negative ``float64`` distance values returned by metric queries."""

type Indices = NDArray[np.int64]
"""Zero-based ``int64`` point or node identifiers."""

type Indptr = NDArray[np.int64]
"""Row pointer offsets of shape ``(m + 1,)`` indexing a compressed sparse row graph."""

type Edges = NDArray[np.int64]
"""Undirected edge array of shape ``(e, 2)`` pairing zero-based vertex indices."""

type Weights = NDArray[np.float64]
"""One-dimensional ``float64`` edge or core distance weights."""

type SplitRuleName = Literal["sliding_midpoint", "median"]
"""Supported hyperplane splitting heuristics for axis-aligned space-partitioning trees."""

type TraversalOrderName = Literal["dfs", "best_first", "bfs"]
"""Node-pair visit order used by dual-tree traversals."""

type SegmentOpName = Literal["sum", "min", "max", "argmin", "argmax"]
"""Supported associative range-aggregate operations for `SegmentTree`."""

type BoundaryName = Literal["both", "left", "right", "neither"]
"""Interval endpoint inclusion convention (closed, left-closed, right-closed, open)."""

type LayoutName = Literal["dfs", "bfs", "veb"]
"""Contiguous arena memory layout strategy for static spatial and metric trees."""

type WspdMstMethod = Literal["approx", "bcp"]
"""Spanning-tree extraction method over a well-separated pair decomposition."""


@dataclass(frozen=True)
class TraversalStats:
    """Diagnostic counters recorded during a dual-tree traversal.

    This container tracks base-case distance evaluations, node-pair scoring checks,
    subtree prunes, and traversal rounds for verifying pruning efficiency.

    Attributes:
        base_cases: Number of pairwise point-to-point distance evaluations performed.
        node_scores: Number of node-pair bound evaluations performed.
        prunes: Number of node pairs pruned or accepted without descending further.
        rounds: Number of outer traversal rounds executed.
    """

    base_cases: int = 0
    node_scores: int = 0
    prunes: int = 0
    rounds: int = 0


@dataclass(frozen=True)
class KnnResult:
    """Fixed-neighborhood query output pairing neighbor identifiers with metric distances.

    This container stores dense row-major neighbor indices and corresponding distances
    for a batch of query points, ordered from nearest to farthest within each row.

    Attributes:
        indices: ``(m, k)`` zero-based reference point indices.
        distances: ``(m, k)`` metric distances matching ``indices``.
        stats: Optional [TraversalStats][spatial_trees.types.TraversalStats] from dual-tree queries.
    """

    indices: Indices
    distances: Distances
    stats: TraversalStats | None = None


@dataclass(frozen=True)
class RadiusGraph:
    """Variable-degree neighborhood graph stored in compressed sparse row format.

    This container represents all reference points lying within a closed metric ball
    around each query point, with neighbors sorted by ascending distance per row.

    Attributes:
        indptr: ``(m + 1,)`` row offsets delimiting each query's neighbor slice.
        indices: ``(nnz,)`` zero-based reference point indices.
        data: ``(nnz,)`` metric distances matching ``indices``.
        stats: Optional [TraversalStats][spatial_trees.types.TraversalStats] from dual-tree queries.
        points: Optional ``(n, d)`` point coordinates attached for planar visualization.
    """

    indptr: Indptr
    indices: Indices
    data: Distances
    stats: TraversalStats | None = None
    points: Points | None = None

    @property
    def num_rows(self) -> int:
        """Return the number of query rows encoded in this graph."""
        return max(0, int(self.indptr.shape[0]) - 1)

    @property
    def nnz(self) -> int:
        """Return the total number of stored neighbor pairs."""
        return int(self.indices.shape[0])

    def row(self, index: int) -> tuple[Indices, Distances]:
        """Return the neighbor indices and distances for a single query row.

        This method slices the compressed sparse row arrays at ``index`` without copying
        underlying storage.

        Args:
            index: Zero-based query row index.

        Returns:
            Tuple ``(row_indices, row_distances)`` of 1D array views.
        """
        n_rows = self.num_rows
        msg = f"row index {index} out of range for {n_rows} rows"
        ensure(0 <= index < n_rows, msg, exc=IndexError)
        start = int(self.indptr[index])
        stop = int(self.indptr[index + 1])
        return self.indices[start:stop], self.data[start:stop]


@dataclass(frozen=True)
class KdTreeStructure:
    """Read-only structural snapshot of a $k$-d tree arena.

    This container exposes node topology, splitting hyperplanes, tight bounding boxes,
    and input point coordinates as flat NumPy arrays for inspection and visualization.

    Attributes:
        n_points: Number of indexed points.
        dim: Ambient coordinate dimensionality.
        n_nodes: Number of nodes in the arena.
        height: Maximum tree depth (0 when empty or containing a single node).
        left: ``(n_nodes,)`` left child node indices (``-1`` for leaves).
        right: ``(n_nodes,)`` right child node indices (``-1`` for leaves).
        parent: ``(n_nodes,)`` parent node indices (``-1`` for the root).
        depth: ``(n_nodes,)`` node depths from the root.
        counts: ``(n_nodes,)`` descendant point counts per node.
        split_dim: ``(n_nodes,)`` split axes (``-1`` for leaves).
        split_val: ``(n_nodes,)`` split thresholds (``NaN`` for leaves).
        aabb_mins: ``(n_nodes, dim)`` lower bounding-box corners.
        aabb_maxs: ``(n_nodes, dim)`` upper bounding-box corners.
        points: ``(n_points, dim)`` indexed point coordinates in input order.
    """

    n_points: int
    dim: int
    n_nodes: int
    height: int
    left: Indices
    right: Indices
    parent: Indices
    depth: Indices
    counts: Indices
    split_dim: Indices
    split_val: Distances
    aabb_mins: Points
    aabb_maxs: Points
    points: Points


@dataclass(frozen=True)
class CoverTreeStructure:
    """Read-only structural snapshot of a simplified nearest-ancestor cover tree.

    This container exposes the logical cover hierarchy, integer scale levels, exact
    cached descendant radii, and optional coordinate arrays for inspection and
    visualization.

    Attributes:
        n_points: Number of indexed points.
        dim: Ambient coordinate dimensionality (``0`` for precomputed metric spaces).
        n_nodes: Number of logical cover nodes (unique metric locations).
        base: Scale base $b > 1$.
        point_ids: ``(n_nodes,)`` representative caller point indices per cover node.
        parent: ``(n_nodes,)`` parent logical node indices (``-1`` for the root).
        level: ``(n_nodes,)`` integer scale levels $i$.
        max_dist: ``(n_nodes,)`` exact furthest descendant distances.
        counts: ``(n_nodes,)`` descendant point counts per node.
        points: ``(n_points, dim)`` coordinates in input order (empty when ``dim == 0``).
    """

    n_points: int
    dim: int
    n_nodes: int
    base: float
    point_ids: Indices
    parent: Indices
    level: Indices
    max_dist: Distances
    counts: Indices
    points: Points


@dataclass(frozen=True)
class QuadTreeStructure:
    """Read-only structural snapshot of a planar quadtree arena.

    This container exposes quadrant child links, square subdivision cells, accumulated
    weight and weighted-centroid summaries, and caller-ordered planar coordinates.

    Attributes:
        n_points: Number of indexed 2D points.
        n_nodes: Number of nodes in the quadtree arena.
        height: Maximum subdivision depth.
        children: ``(n_nodes, 4)`` child node indices in ``(SW, SE, NW, NE)`` order
            (``-1`` when absent).
        parent: ``(n_nodes,)`` parent node indices (``-1`` for root).
        depth: ``(n_nodes,)`` node depths from the root.
        counts: ``(n_nodes,)`` descendant point counts per node.
        cell_centers: ``(n_nodes, 2)`` square subdivision cell centers.
        cell_sides: ``(n_nodes,)`` square subdivision cell side lengths.
        total_weight: ``(n_nodes,)`` accumulated weight per node.
        centroids: ``(n_nodes, 2)`` weighted centroids per node.
        points: ``(n_points, 2)`` planar point coordinates in input order.
        weights: ``(n_points,)`` per-point scalar weights in input order.
    """

    n_points: int
    n_nodes: int
    height: int
    children: Indices
    parent: Indices
    depth: Indices
    counts: Indices
    cell_centers: Points
    cell_sides: Distances
    total_weight: Distances
    centroids: Points
    points: Points
    weights: Weights


@dataclass(frozen=True)
class SegmentTreeStructure:
    """Read-only structural snapshot of an elementary-interval flat-array segment tree.

    This container exposes the materialized leaf values, internal heap aggregates, and
    optional sorted endpoints and registered intervals for inspection and SVG rendering.

    Attributes:
        n: Number of elementary leaves (``n`` for discrete arrays, ``2m - 1`` for endpoints).
        cap: Power-of-two padded leaf capacity of the complete binary heap.
        op: Canonical operation name (``"sum"``, ``"min"``, ``"max"``, ``"argmin"``, ``"argmax"``).
        values: ``(n,)`` materialized leaf values.
        tree_values: ``(2 * cap,)`` materialized heap node aggregates (index 0 unused).
        endpoints: ``(m,)`` sorted unique endpoints (empty for discrete arrays).
        intervals: ``(k, 2)`` active registered interval endpoints (empty if none registered).
    """

    n: int
    cap: int
    op: str
    values: Distances
    tree_values: Distances
    endpoints: Distances | None = None
    intervals: Points | None = None


@dataclass(frozen=True)
class IntervalTreeStructure:
    """Read-only structural snapshot of a centered interval tree.

    This container exposes sorted unique endpoints, indexed closed intervals, per-node
    center list sizes, and any attached 1D point coordinates.

    Attributes:
        n_intervals: Number of indexed closed intervals.
        endpoints: ``(p,)`` sorted unique interval endpoints.
        intervals: ``(n_intervals, 2)`` closed intervals ``[low, high]`` in input order.
        node_counts: ``(n_nodes,)`` center-interval counts per interval-tree node.
        points: ``(n_points,)`` attached 1D point coordinates (empty if none attached).
    """

    n_intervals: int
    endpoints: Distances
    intervals: Points
    node_counts: Indices
    points: Distances


@dataclass(frozen=True)
class BTreeStructure:
    """Read-only structural snapshot of an arena-allocated order-statistic B-tree.

    This container exposes the breadth-first node hierarchy, key occupancy counts,
    subtree sizes, and node key ranges for inspection and visualization.

    Attributes:
        n_entries: Number of stored ``(key, value)`` entries.
        n_nodes: Number of active nodes reachable from the root.
        order: Configured branching factor $B = 2t$.
        height: Maximum tree height (0 when empty or containing one leaf).
        parent: ``(n_nodes,)`` parent BFS indices (``-1`` for root).
        depth: ``(n_nodes,)`` node depths from the root.
        key_counts: ``(n_nodes,)`` number of keys stored directly in each node.
        subtree_sizes: ``(n_nodes,)`` total entries in each node's subtree.
        min_keys: ``(n_nodes,)`` smallest key stored in each node.
        max_keys: ``(n_nodes,)`` largest key stored in each node.
    """

    n_entries: int
    n_nodes: int
    order: int
    height: int
    parent: Indices
    depth: Indices
    key_counts: Indices
    subtree_sizes: Indices
    min_keys: Distances
    max_keys: Distances


@dataclass(frozen=True)
class GreedyPermutation:
    """Exact greedy permutation (farthest-point traversal) of a finite metric space.

    This container stores the insertion order, nearest predecessor map, and monotonically
    non-increasing insertion radii defining a nested sequence of metric $r$-nets.

    Attributes:
        order: ``(n,)`` zero-based point indices in greedy insertion order.
        predecessors: ``(n,)`` nearest predecessor point indices (``-1`` for position 0).
        radii: ``(n,)`` insertion radii $r_i = d(p_i, \\pi(p_i))$ (``inf`` for position 0).
    """

    order: Indices
    predecessors: Indices
    radii: Distances


@dataclass(frozen=True)
class GreedyTreeStructure:
    """Read-only structural snapshot of a binary hereditary greedy tree.

    This container exposes binary child links, center point IDs, tight covering ball
    radii, the underlying greedy permutation, and optional coordinates.

    Attributes:
        n_points: Number of indexed points.
        dim: Ambient coordinate dimensionality (``0`` for precomputed metric spaces).
        n_nodes: Number of arena nodes (``2 * n_points - 1`` when non-empty).
        height: Maximum tree depth.
        left: ``(n_nodes,)`` left child indices (``-1`` for leaves).
        right: ``(n_nodes,)`` right child indices (``-1`` for leaves).
        parent: ``(n_nodes,)`` parent indices (``-1`` for root).
        depth: ``(n_nodes,)`` node depths from the root.
        centers: ``(n_nodes,)`` center point indices per node.
        radii: ``(n_nodes,)`` tight covering ball radii per node.
        permutation: ``(n_points,)`` greedy permutation ordering.
        predecessors: ``(n_points,)`` nearest predecessors along the greedy permutation.
        insertion_radii: ``(n_points,)`` insertion radii along the greedy permutation.
        points: ``(n_points, dim)`` coordinates in input order (empty when ``dim == 0``).
    """

    n_points: int
    dim: int
    n_nodes: int
    height: int
    left: Indices
    right: Indices
    parent: Indices
    depth: Indices
    centers: Indices
    radii: Distances
    permutation: Indices
    predecessors: Indices
    insertion_radii: Distances
    points: Points


@dataclass(frozen=True)
class BarnesHutResult:
    """Output of a hierarchical Barnes-Hut kernel summation.

    This container holds the per-target evaluated kernel sums (2D vectors or scalar
    values) together with exact direct and far-field cell-summary evaluation counts.

    Attributes:
        values: ``(m, 2)`` vector sums or ``(m,)`` scalar sums for the target set.
        direct_evals: Total exact point-to-point kernel evaluations performed.
        far_field_evals: Total cell-summary approximations accepted via $s / d < \\theta$.
    """

    values: Points
    direct_evals: int
    far_field_evals: int


@dataclass(frozen=True)
class MstResult:
    """Minimum spanning tree output returned by Dual-Tree Borůvka.

    This container holds canonical undirected tree edges ordered by non-decreasing
    weight, their scalar weights, cumulative dual-tree traversal diagnostics, and
    optional reference coordinates for planar visualization.

    Attributes:
        edges: ``(n - 1, 2)`` zero-based vertex index pairs with ``u < v``.
        weights: ``(n - 1,)`` edge weights matching ``edges``.
        stats: Cumulative [TraversalStats][spatial_trees.types.TraversalStats] across rounds.
        points: Optional ``(n, d)`` vertex coordinates attached for planar rendering.
    """

    edges: Edges
    weights: Weights
    stats: TraversalStats
    points: Points | None = None

    @property
    def total_weight(self) -> float:
        """Return the sum of all spanning tree edge weights."""
        return float(np.sum(self.weights))


@dataclass(frozen=True)
class SplitTreeStructure:
    """Read-only structural snapshot of a Callahan–Kosaraju fair split tree arena.

    This container exposes node topology, fair-split axes and midpoints, longest
    bounding-box side lengths, enclosing ball radii, tight bounding boxes, and
    caller-ordered coordinates for inspection and visualization.

    Attributes:
        n_points: Number of indexed points.
        dim: Ambient coordinate dimensionality.
        n_nodes: Number of nodes in the arena.
        height: Maximum tree depth (0 when empty or containing a single node).
        left: ``(n_nodes,)`` left child node indices (``-1`` for leaves).
        right: ``(n_nodes,)`` right child node indices (``-1`` for leaves).
        parent: ``(n_nodes,)`` parent node indices (``-1`` for the root).
        depth: ``(n_nodes,)`` node depths from the root.
        counts: ``(n_nodes,)`` descendant point counts per node.
        split_dim: ``(n_nodes,)`` bisected axes (``-1`` for leaves).
        split_val: ``(n_nodes,)`` split midpoints (``NaN`` for leaves).
        max_side: ``(n_nodes,)`` longest bounding-box side length $L_{\\max}(R(u))$ per node.
        radii: ``(n_nodes,)`` enclosing ball radii $\\rho_u$ per node.
        aabb_mins: ``(n_nodes, dim)`` lower bounding-box corners.
        aabb_maxs: ``(n_nodes, dim)`` upper bounding-box corners.
        points: ``(n_points, dim)`` indexed point coordinates in input order.
    """

    n_points: int
    dim: int
    n_nodes: int
    height: int
    left: Indices
    right: Indices
    parent: Indices
    depth: Indices
    counts: Indices
    split_dim: Indices
    split_val: Distances
    max_side: Distances
    radii: Distances
    aabb_mins: Points
    aabb_maxs: Points
    points: Points


@dataclass(frozen=True)
class ClosestPairsResult:
    """Exact $k$-closest unordered point pairs sorted by non-decreasing distance.

    Attributes:
        pairs: ``(m, 2)`` zero-based vertex index pairs with ``u < v``.
        distances: ``(m,)`` exact pairwise distances matching ``pairs``.
    """

    pairs: Edges
    distances: Distances


@dataclass(frozen=True)
class SpannerResult:
    """Geometric $t$-spanner graph extracted from a well-separated pair decomposition.

    Attributes:
        edges: ``(e, 2)`` deduplicated undirected edges with ``u < v``.
        weights: ``(e,)`` exact edge lengths matching ``edges``.
        stretch: Certified worst-case stretch $(s + 4) / (s - 4)$ when $s > 4$, else ``inf``.
        points: Optional ``(n, d)`` vertex coordinates attached for planar rendering.
    """

    edges: Edges
    weights: Weights
    stretch: float
    points: Points | None = None


@dataclass(frozen=True)
class DiameterResult:
    """Approximate diameter and certified upper bound extracted from a WSPD.

    Attributes:
        pair: Representative farthest pair ``(u, v)``.
        distance: Exact distance $d(u, v)$ (a valid lower bound on true diameter $D$).
        upper_bound: Certified upper bound $\\max_{(A, B)} d_{\\max}(A, B) \\ge D$.
        approx_ratio: Certified ratio $1 - 4/s$ when $s > 4$, else ``0.0``.
    """

    pair: tuple[int, int]
    distance: float
    upper_bound: float
    approx_ratio: float


def as_points(data: ArrayLike, *, name: str = "points") -> Points:
    """Normalize an array-like point cloud into a contiguous two-dimensional float64 array.

    This function validates rank, positive dimensionality, and numerical finiteness so
    downstream tree builders and query kernels receive canonical memory layouts.

    Args:
        data: Two-dimensional array-like of numeric point coordinates.
        name: Label included in validation error messages.

    Returns:
        ``(n, d)`` C-contiguous ``float64`` coordinate array.
    """
    arr = np.asarray(data, dtype=np.float64)
    ensure(arr.ndim == 2, f"{name} must be a 2D array, got {arr.ndim}D")
    ensure(arr.shape[1] >= 1, f"{name} must have at least 1 column, got shape {arr.shape}")
    all_finite = bool(np.all(np.isfinite(arr)))
    ensure(all_finite, f"{name} must contain only finite values")
    return np.ascontiguousarray(arr, dtype=np.float64)
