"""Contains the planar 2D QuadTree spatial index, kernel descriptors, and Barnes-Hut engine."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from ._core import _QuadTree
from .types import (
    BarnesHutResult,
    Distances,
    Indices,
    KnnResult,
    Points,
    QuadTreeStructure,
    RadiusGraph,
    as_points,
)
from .utility import ensure

type KernelName = Literal[
    "inverse_square",
    "inverse_distance",
    "cauchy",
    "gaussian",
    "logarithmic",
    "laplace",
    "scalar_cauchy",
    "matern32",
]
"""Built-in compiled interaction kernel identifiers for Barnes-Hut summation."""

type ExpansionOrder = Literal[0, 2]
"""Supported Taylor expansion orders around each cell's weighted centroid."""


def _validate_nonneg(value: float, name: str) -> float:
    val = float(value)
    ensure(math.isfinite(val) and val >= 0.0, f"{name} must be finite and >= 0, got {value}")
    return val


def _validate_positive(value: float, name: str) -> float:
    val = float(value)
    ensure(math.isfinite(val) and val > 0.0, f"{name} must be finite and > 0, got {value}")
    return val


@dataclass(frozen=True)
class InverseSquare:
    """Softened inverse-square vector kernel for planar Barnes-Hut sums.

    This descriptor configures the regularized $1/r^2$ radial vector kernel evaluated
    at target $t$ from source $x$, supporting both order-0 centroid and order-2
    second-moment Taylor approximations.

    Args:
        eps: Non-negative regularization length $\\varepsilon \\ge 0$.

    See Also:
        [InverseDistance][spatial_trees.quadtree.InverseDistance],
        [QuadTree.barnes_hut][spatial_trees.quadtree.QuadTree.barnes_hut]

    ??? question "Formal definition"
        For target $t \\in \\mathbb{R}^2$, source $x \\in \\mathbb{R}^2$, and displacement
        $r = t - x$:

        $$K(t, x) = \\frac{r}{\\left(\\|r\\|_2^2 + \\varepsilon^2\\right)^{3/2}}.$$
    """

    eps: float = 1e-3

    def __post_init__(self) -> None:
        object.__setattr__(self, "eps", _validate_nonneg(self.eps, "eps"))


@dataclass(frozen=True)
class InverseDistance:
    """Softened inverse-distance vector kernel for planar Barnes-Hut sums.

    This descriptor configures the regularized $1/r$ radial vector kernel commonly used
    for logarithmic-gradient layout repulsion in two dimensions.

    Args:
        eps: Non-negative regularization length $\\varepsilon \\ge 0$.

    See Also:
        [Logarithmic][spatial_trees.quadtree.Logarithmic],
        [QuadTree.barnes_hut][spatial_trees.quadtree.QuadTree.barnes_hut]

    ??? question "Formal definition"
        For target $t \\in \\mathbb{R}^2$, source $x \\in \\mathbb{R}^2$, and displacement
        $r = t - x$:

        $$K(t, x) = \\frac{r}{\\|r\\|_2^2 + \\varepsilon^2}.$$
    """

    eps: float = 1e-3

    def __post_init__(self) -> None:
        object.__setattr__(self, "eps", _validate_nonneg(self.eps, "eps"))


@dataclass(frozen=True)
class Cauchy:
    """Heavy-tailed Cauchy vector kernel for planar Barnes-Hut sums.

    This descriptor configures the smooth rational vector kernel matching the repulsive
    gradient of Student-$t$ neighbor embeddings such as $t$-SNE.

    Args:
        bandwidth: Positive scale parameter $h > 0$.

    See Also:
        [Gaussian][spatial_trees.quadtree.Gaussian],
        [QuadTree.barnes_hut][spatial_trees.quadtree.QuadTree.barnes_hut]

    ??? question "Formal definition"
        For target $t \\in \\mathbb{R}^2$, source $x \\in \\mathbb{R}^2$, and displacement
        $r = t - x$:

        $$K(t, x) = \\frac{r}{\\left(1 + \\|r\\|_2^2 / h^2\\right)^2}.$$
    """

    bandwidth: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "bandwidth", _validate_positive(self.bandwidth, "bandwidth"))


@dataclass(frozen=True)
class Gaussian:
    """Radial Gaussian scalar kernel for planar kernel density sums.

    This descriptor configures the unnormalized isotropic Gaussian kernel evaluated via
    order-0 centroid or order-2 Hessian-corrected Barnes-Hut summation.

    Args:
        bandwidth: Positive bandwidth parameter $h > 0$.

    See Also:
        [Cauchy][spatial_trees.quadtree.Cauchy],
        [QuadTree.barnes_hut][spatial_trees.quadtree.QuadTree.barnes_hut]

    ??? question "Formal definition"
        For target $t \\in \\mathbb{R}^2$, source $x \\in \\mathbb{R}^2$, and displacement
        $r = t - x$:

        $$K(t, x) = \\exp\\!\\left(-\\frac{\\|r\\|_2^2}{2 h^2}\\right).$$
    """

    bandwidth: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "bandwidth", _validate_positive(self.bandwidth, "bandwidth"))


@dataclass(frozen=True)
class Logarithmic:
    """Softened logarithmic scalar kernel for two-dimensional Green's-function sums.

    This descriptor configures the regularized fundamental solution of the planar
    Laplace operator whose gradient is the [InverseDistance][spatial_trees.quadtree.InverseDistance]
    vector kernel.

    Args:
        eps: Non-negative regularization length $\\varepsilon \\ge 0$.

    See Also:
        [InverseDistance][spatial_trees.quadtree.InverseDistance],
        [QuadTree.barnes_hut][spatial_trees.quadtree.QuadTree.barnes_hut]

    ??? question "Formal definition"
        For target $t \\in \\mathbb{R}^2$, source $x \\in \\mathbb{R}^2$, and displacement
        $r = t - x$:

        $$K(t, x) = -\\frac{1}{2} \\ln\\!\\left(\\|r\\|_2^2 + \\varepsilon^2\\right).$$
    """

    eps: float = 1e-3

    def __post_init__(self) -> None:
        object.__setattr__(self, "eps", _validate_nonneg(self.eps, "eps"))


@dataclass(frozen=True)
class Laplace:
    """Radial Laplace (exponential) scalar kernel for planar kernel sums.

    This descriptor configures the isotropic exponential kernel evaluated via order-0
    centroid or order-2 Hessian-corrected Barnes-Hut summation.

    Args:
        bandwidth: Positive scale parameter $h > 0$.

    See Also:
        [Gaussian][spatial_trees.quadtree.Gaussian],
        [Matern32][spatial_trees.quadtree.Matern32]

    ??? question "Formal definition"
        For target $t \\in \\mathbb{R}^2$, source $x \\in \\mathbb{R}^2$, and displacement
        $r = t - x$:

        $$K(t, x) = \\exp\\!\\left(-\\frac{\\|r\\|_2}{h}\\right).$$
    """

    bandwidth: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "bandwidth", _validate_positive(self.bandwidth, "bandwidth"))


@dataclass(frozen=True)
class ScalarCauchy:
    """Heavy-tailed rational scalar Cauchy kernel for planar kernel sums.

    This descriptor configures the isotropic Lorentzian kernel evaluated via order-0
    centroid or order-2 Hessian-corrected Barnes-Hut summation.

    Args:
        bandwidth: Positive scale parameter $h > 0$.

    See Also:
        [Cauchy][spatial_trees.quadtree.Cauchy],
        [Gaussian][spatial_trees.quadtree.Gaussian]

    ??? question "Formal definition"
        For target $t \\in \\mathbb{R}^2$, source $x \\in \\mathbb{R}^2$, and displacement
        $r = t - x$:

        $$K(t, x) = \\frac{1}{1 + \\|r\\|_2^2 / h^2}.$$
    """

    bandwidth: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "bandwidth", _validate_positive(self.bandwidth, "bandwidth"))


@dataclass(frozen=True)
class Matern32:
    """Once-differentiable Matérn-3/2 scalar kernel for planar kernel sums.

    This descriptor configures the isotropic Matérn covariance kernel of smoothness
    $\\nu = 3/2$ evaluated via order-0 centroid or order-2 Hessian-corrected Barnes-Hut
    summation.

    Args:
        bandwidth: Positive length-scale parameter $h > 0$.

    See Also:
        [Laplace][spatial_trees.quadtree.Laplace],
        [Gaussian][spatial_trees.quadtree.Gaussian]

    ??? question "Formal definition"
        For target $t \\in \\mathbb{R}^2$, source $x \\in \\mathbb{R}^2$, and
        $s = \\sqrt{3}\\|t - x\\|_2 / h$:

        $$K(t, x) = (1 + s) \\exp(-s).$$
    """

    bandwidth: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "bandwidth", _validate_positive(self.bandwidth, "bandwidth"))


type KernelSpec = (
    KernelName
    | InverseSquare
    | InverseDistance
    | Cauchy
    | Gaussian
    | Logarithmic
    | Laplace
    | ScalarCauchy
    | Matern32
)
"""Accepted kernel specifications for Barnes-Hut kernel summation."""

_VECTOR_KERNELS = frozenset({"inverse_square", "inverse_distance", "cauchy"})
_SCALAR_KERNELS = frozenset({"gaussian", "logarithmic", "laplace", "scalar_cauchy", "matern32"})
_BANDWIDTH_KERNELS = frozenset({"cauchy", "gaussian", "laplace", "scalar_cauchy", "matern32"})


_DESCRIPTOR_MAP: tuple[tuple[type, str, bool, str], ...] = (
    (InverseSquare, "inverse_square", True, "eps"),
    (InverseDistance, "inverse_distance", True, "eps"),
    (Cauchy, "cauchy", True, "bandwidth"),
    (Gaussian, "gaussian", False, "bandwidth"),
    (Logarithmic, "logarithmic", False, "eps"),
    (Laplace, "laplace", False, "bandwidth"),
    (ScalarCauchy, "scalar_cauchy", False, "bandwidth"),
    (Matern32, "matern32", False, "bandwidth"),
)


def _resolve_kernel(
    kernel: KernelSpec,
    eps: float,
    bandwidth: float,
) -> tuple[str, bool, float]:
    for cls, name, is_vec, attr in _DESCRIPTOR_MAP:
        if isinstance(kernel, cls):
            return name, is_vec, float(getattr(kernel, attr))
    is_vec = kernel in _VECTOR_KERNELS
    is_scalar = kernel in _SCALAR_KERNELS
    ensure(is_vec or is_scalar, f"unsupported Barnes-Hut kernel {kernel!r}")
    if kernel in _BANDWIDTH_KERNELS:
        return str(kernel), is_vec, _validate_positive(bandwidth, "bandwidth")
    return str(kernel), is_vec, _validate_nonneg(eps, "eps")


def _normalize_weights(weights: ArrayLike | None, n_points: int) -> Distances | None:
    if weights is None:
        return None
    arr = np.ascontiguousarray(np.asarray(weights, dtype=np.float64))
    ensure(arr.ndim == 1, f"weights must be a 1D array, got {arr.ndim}D")
    ensure(arr.shape[0] == n_points, f"weights length {arr.shape[0]} != n_points {n_points}")
    all_finite = bool(np.all(np.isfinite(arr)))
    ensure(all_finite, "weights must contain only finite values")
    return arr


def _validate_2d_points(data: ArrayLike, *, name: str) -> Points:
    arr = as_points(data, name=name)
    ensure(arr.shape[1] == 2, f"{name} must have shape (n, 2), got {arr.shape}")
    return arr


class QuadTree:
    """Planar 2D quadtree supporting exact spatial queries and hierarchical kernel sums.

    This class recursively subdivides a planar point cloud into square quadrants using
    in-place partitioning, storing tight bounding boxes for exact spatial and dual-tree
    queries alongside hierarchical cell summaries for $O(n \\log n)$ Barnes-Hut kernel
    summation.

    Args:
        points: ``(n, 2)`` numeric planar coordinates.
        weights: Optional ``(n,)`` per-point scalar weights (defaults to unit weights).
        leaf_size: Maximum point count stored in a leaf cell before subdivision stops.
        max_depth: Maximum subdivision depth bounding tree height on coincident points.

    See Also:
        [KdTree][spatial_trees.kdtree.KdTree], [CoverTree][spatial_trees.covertree.CoverTree],
        [BarnesHutResult][spatial_trees.types.BarnesHutResult]

    References:
        - Barnes, J., & Hut, P. (1986). *A hierarchical $O(N \\log N)$ force-calculation
          algorithm*. Nature, 324(6096), 446–449.
    """

    def __init__(
        self,
        points: ArrayLike,
        *,
        weights: ArrayLike | None = None,
        leaf_size: int = 8,
        max_depth: int = 32,
    ) -> None:
        pts = _validate_2d_points(points, name="points")
        w_arr = _normalize_weights(weights, pts.shape[0])
        ensure(leaf_size >= 1, f"leaf_size must be at least 1, got {leaf_size}")
        ensure(max_depth >= 1, f"max_depth must be at least 1, got {max_depth}")
        self._core = _QuadTree(pts, weights=w_arr, leaf_size=leaf_size, max_depth=max_depth)

    def __len__(self) -> int:
        """Return the number of indexed planar points."""
        return self._core.n_points

    def __repr__(self) -> str:
        """Return a concise summary representation of this quadtree."""
        return (
            f"QuadTree(n_points={self.n_points}, leaf_size={self.leaf_size}, "
            f"max_depth={self.max_depth}, n_nodes={self.n_nodes}, height={self.height})"
        )

    @property
    def n_points(self) -> int:
        """Return the number of indexed planar points."""
        return self._core.n_points

    @property
    def dim(self) -> int:
        """Return the ambient coordinate dimensionality (always ``2``)."""
        return self._core.dim

    @property
    def n_nodes(self) -> int:
        """Return the number of nodes in the quadtree arena."""
        return self._core.n_nodes

    @property
    def height(self) -> int:
        """Return the maximum realized depth of the quadtree."""
        return self._core.height

    @property
    def leaf_size(self) -> int:
        """Return the configured maximum leaf point count."""
        return self._core.leaf_size

    @property
    def max_depth(self) -> int:
        """Return the configured maximum subdivision depth."""
        return self._core.max_depth

    @property
    def metric(self) -> str:
        """Return the canonical metric identifier (``"euclidean"``)."""
        return self._core.metric

    @property
    def bounds(self) -> tuple[float, float, float, float] | None:
        """Return the root tight bounding box ``(min_x, min_y, max_x, max_y)``, or ``None``."""
        return self._core.bounds

    @property
    def points(self) -> Points:
        """Return indexed ``(n, 2)`` coordinates in original caller order."""
        return self._core.points()

    @property
    def weights(self) -> Distances:
        """Return indexed ``(n,)`` scalar weights in original caller order."""
        return self._core.weights()

    def query_box(self, low: ArrayLike, high: ArrayLike) -> Indices:
        """Return sorted indices of all points inside the closed rectangle ``[low, high]``.

        This method prunes disjoint quadrants and directly accepts quadrants completely
        enclosed by the query rectangle.

        Args:
            low: ``(2,)`` lower-left corner ``(min_x, min_y)``.
            high: ``(2,)`` upper-right corner ``(max_x, max_y)``.

        Returns:
            Sorted 1D ``int64`` array of matching point indices.
        """
        lo = np.asarray(low, dtype=np.float64)
        hi = np.asarray(high, dtype=np.float64)
        ensure(lo.shape == (2,) and hi.shape == (2,), "low and high must each have shape (2,)")
        finite = bool(np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)))
        ensure(finite, "box bounds must be finite")
        ordered = bool(lo[0] <= hi[0] and lo[1] <= hi[1])
        ensure(ordered, "low coordinates must be <= high coordinates along both axes")
        return self._core.query_box(float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))

    def query_knn(self, queries: ArrayLike, k: int = 1) -> KnnResult:
        """Find the exact $k$ nearest planar reference points for each query point.

        Args:
            queries: ``(m, 2)`` query coordinates.
            k: Requested number of nearest neighbors per query.

        Returns:
            [KnnResult][spatial_trees.types.KnnResult] holding ``(m, k_eff)`` indices and distances.
        """
        ensure(k >= 0, f"k must be non-negative, got {k}")
        q = _validate_2d_points(queries, name="queries")
        indices, distances = self._core.query_knn(q, k)
        return KnnResult(indices=indices, distances=distances)

    def query_radius(self, queries: ArrayLike, radius: float) -> RadiusGraph:
        """Find all planar reference points within a closed Euclidean disk around each query.

        Args:
            queries: ``(m, 2)`` query coordinates.
            radius: Non-negative closed search radius (may be ``math.inf``).

        Returns:
            [RadiusGraph][spatial_trees.types.RadiusGraph] storing CSR neighbors and distances.
        """
        r = float(radius)
        rad_ok = (not math.isnan(r)) and r >= 0.0
        ensure(rad_ok, f"radius must be non-negative and non-NaN, got {radius}")
        q = _validate_2d_points(queries, name="queries")
        indptr, indices, data = self._core.query_radius(q, r)
        return RadiusGraph(indptr=indptr, indices=indices, data=data)

    def count_radius(self, queries: ArrayLike, radius: float) -> Indices:
        """Count planar reference points within closed Euclidean disk ``radius`` per query.

        This method uses whole-box acceptance to count enclosed quadrants in $O(1)$ time
        without materializing CSR neighbor arrays.

        Args:
            queries: ``(m, 2)`` query coordinates.
            radius: Non-negative closed search radius (may be ``math.inf``).

        Returns:
            ``(m,)`` ``int64`` array of neighbor counts per query row.
        """
        r = float(radius)
        rad_ok = (not math.isnan(r)) and r >= 0.0
        ensure(rad_ok, f"radius must be non-negative and non-NaN, got {radius}")
        q = _validate_2d_points(queries, name="queries")
        return self._core.count_radius(q, r)

    def barnes_hut(
        self,
        targets: ArrayLike | None = None,
        *,
        kernel: KernelSpec = "inverse_square",
        order: ExpansionOrder = 0,
        theta: float = 0.5,
        eps: float = 1e-3,
        bandwidth: float = 1.0,
        weights: ArrayLike | None = None,
        exclude_self: bool = True,
    ) -> BarnesHutResult:
        """Evaluate an $O(n \\log n)$ Barnes-Hut kernel sum using order-0 or order-2 moments.

        This method evaluates built-in vector kernels
        ([InverseSquare][spatial_trees.quadtree.InverseSquare],
        [InverseDistance][spatial_trees.quadtree.InverseDistance],
        [Cauchy][spatial_trees.quadtree.Cauchy]) or scalar kernels
        ([Gaussian][spatial_trees.quadtree.Gaussian],
        [Laplace][spatial_trees.quadtree.Laplace],
        [ScalarCauchy][spatial_trees.quadtree.ScalarCauchy],
        [Matern32][spatial_trees.quadtree.Matern32],
        [Logarithmic][spatial_trees.quadtree.Logarithmic]) at ``targets`` (defaulting to the
        indexed points), accepting a cell's Taylor summary whenever $s / d < \\theta$.

        Args:
            targets: Optional ``(m, 2)`` evaluation coordinates (defaults to indexed points).
            kernel: Kernel descriptor object or built-in kernel name.
            order: Taylor expansion order around each cell's weighted centroid (``0`` or ``2``).
            theta: Non-negative opening angle (``0.0`` recovers exact $O(m n)$ summation).
            eps: Regularization length $\\varepsilon \\ge 0$ when ``kernel`` is passed as a string.
            bandwidth: Positive bandwidth $h > 0$ when ``kernel`` is passed as a string.
            weights: Optional ``(n,)`` source weights overriding the tree's stored weights.
            exclude_self: Skip self-interaction when ``targets is None``.

        Returns:
            [BarnesHutResult][spatial_trees.types.BarnesHutResult] with evaluated sums and counts.
        """
        th = _validate_nonneg(theta, "theta")
        ensure(order in (0, 2), f"order must be 0 or 2, got {order!r}")
        kernel_name, is_vec, param = _resolve_kernel(kernel, eps, bandwidth)

        struct = self.structure()
        src = struct.weights if weights is None else _normalize_weights(weights, self.n_points)
        assert src is not None
        if targets is None:
            tgt = struct.points
            self_ids = np.arange(self.n_points, dtype=np.int64) if exclude_self else None
        else:
            tgt = _validate_2d_points(targets, name="targets")
            self_ids = None

        cfg = (kernel_name, int(order), th, param)
        if is_vec:
            vals, (direct_n, far_n) = self._core.barnes_hut_vector(tgt, src, cfg, self_ids)
        else:
            vals, (direct_n, far_n) = self._core.barnes_hut_scalar(tgt, src, cfg, self_ids)
        return BarnesHutResult(values=vals, direct_evals=direct_n, far_field_evals=far_n)

    def evaluate_kernel(
        self,
        *,
        from_point: Callable[[Points, Any], Any],
        merge: Callable[[Any, Any], Any],
        center: Callable[[Any], Points],
        direct: Callable[[Points, Points, Any], Points],
        far_field: Callable[[Points, Any], Points],
        values: ArrayLike | None = None,
        targets: ArrayLike | None = None,
        theta: float = 0.5,
        exclude_self: bool = True,
    ) -> BarnesHutResult:
        """Evaluate a caller-defined hierarchical kernel expansion over this quadtree.

        This method exposes the same bottom-up cell-summary monoid and opening-angle
        traversal protocol as the compiled Rust engine so arbitrary user-defined
        expansions (such as vector-valued coefficients, higher-order moments, or custom
        kernels) can be evaluated directly from Python.

        Args:
            from_point: Callable mapping ``(pos, value)`` to a single-point cell summary.
            merge: Associative callable combining two cell summaries.
            center: Callable returning the 2D expansion center of a cell summary.
            direct: Exact point-to-point kernel ``(target, src_pos, src_value)``.
            far_field: Far-field approximation ``(target, cell_summary)``.
            values: Optional sequence or array of length ``n_points`` (defaults to tree weights).
            targets: Optional ``(m, 2)`` evaluation points (defaults to indexed points).
            theta: Non-negative opening angle (``0.0`` forces exact direct summation).
            exclude_self: Skip self-interaction when ``targets is None``.

        Returns:
            [BarnesHutResult][spatial_trees.types.BarnesHutResult] with stacked target sums.
        """
        th = _validate_nonneg(theta, "theta")
        struct = self.structure()
        src_seq: Any = struct.weights if values is None else values
        ensure(len(src_seq) == self.n_points, "values length must equal n_points")
        tgt = struct.points if targets is None else _validate_2d_points(targets, name="targets")
        if self.n_points == 0 or tgt.shape[0] == 0:
            return BarnesHutResult(
                values=np.zeros((tgt.shape[0],), dtype=np.float64),
                direct_evals=0,
                far_field_evals=0,
            )

        leaf_members = _assign_leaf_members(struct)
        summaries = _build_custom_summaries(struct, leaf_members, src_seq, from_point, merge)
        outputs, direct_n, far_n = _eval_custom_bh(
            struct,
            leaf_members,
            summaries,
            src_seq,
            tgt,
            center=center,
            direct=direct,
            far_field=far_field,
            theta_sq=th * th,
            skip_self=targets is None and exclude_self,
        )
        return BarnesHutResult(
            values=np.asarray(outputs, dtype=np.float64),
            direct_evals=direct_n,
            far_field_evals=far_n,
        )

    def structure(self) -> QuadTreeStructure:
        """Export a read-only structural snapshot of the quadtree arena.

        Returns:
            [QuadTreeStructure][spatial_trees.types.QuadTreeStructure] snapshot of the tree.
        """
        meta, arrays = self._core.structure()
        n_points, n_nodes, height = meta
        (
            children,
            parent,
            depth,
            counts,
            cell_centers,
            cell_sides,
            total_weight,
            centroids,
            points,
            weights,
        ) = arrays
        return QuadTreeStructure(
            n_points=n_points,
            n_nodes=n_nodes,
            height=height,
            children=children,
            parent=parent,
            depth=depth,
            counts=counts,
            cell_centers=cell_centers,
            cell_sides=cell_sides,
            total_weight=total_weight,
            centroids=centroids,
            points=points,
            weights=weights,
        )


def _assign_leaf_members(struct: QuadTreeStructure) -> dict[int, list[int]]:
    """Map every leaf node ID in `struct` to its owned caller point IDs."""
    members: dict[int, list[int]] = {
        nid: [] for nid in range(struct.n_nodes) if bool(np.all(struct.children[nid] < 0))
    }
    for pid in range(struct.n_points):
        px, py = float(struct.points[pid, 0]), float(struct.points[pid, 1])
        cur = 0
        while cur not in members:
            cx, cy = float(struct.cell_centers[cur, 0]), float(struct.cell_centers[cur, 1])
            q_idx = (0 if px < cx else 1) + (0 if py < cy else 2)
            cur = int(struct.children[cur, q_idx])
        members[cur].append(pid)
    return members


def _fold_merge(items: list[Any], merge: Callable[[Any, Any], Any]) -> Any:
    acc: Any = None
    for item in items:
        if item is not None:
            acc = item if acc is None else merge(acc, item)
    return acc


def _build_custom_summaries(
    struct: QuadTreeStructure,
    leaf_members: dict[int, list[int]],
    src_seq: Any,
    from_point: Callable[[Points, Any], Any],
    merge: Callable[[Any, Any], Any],
) -> list[Any]:
    summaries: list[Any] = [None] * struct.n_nodes
    for nid in range(struct.n_nodes - 1, -1, -1):
        if nid in leaf_members:
            items = [from_point(struct.points[pid], src_seq[pid]) for pid in leaf_members[nid]]
        else:
            items = [summaries[int(cid)] for cid in struct.children[nid] if int(cid) >= 0]
        summaries[nid] = _fold_merge(items, merge)
    return summaries


def _node_ancestors(struct: QuadTreeStructure, leaf_id: int) -> set[int]:
    anc: set[int] = set()
    cur = leaf_id
    while cur >= 0:
        anc.add(cur)
        cur = int(struct.parent[cur])
    return anc


def _accepts_opening(
    t: Points,
    summary: Any,
    side: float,
    theta_sq: float,
    center: Callable[[Any], Points],
) -> bool:
    c = np.asarray(center(summary), dtype=np.float64)
    d2 = float((t[0] - c[0]) ** 2 + (t[1] - c[1]) ** 2)
    return d2 > 0.0 and side * side < theta_sq * d2


def _eval_leaf_direct(
    t: Points,
    ti: int,
    pids: list[int],
    points: Points,
    src_seq: Any,
    direct: Callable[[Points, Points, Any], Points],
    skip_self: bool,
) -> tuple[Any, int]:
    acc: Any = None
    count = 0
    for pid in pids:
        if skip_self and pid == ti:
            continue
        contrib = direct(t, points[pid], src_seq[pid])
        acc = contrib if acc is None else acc + contrib
        count += 1
    return acc, count


def _add_opt(acc: Any, delta: Any) -> Any:
    if delta is None:
        return acc
    return delta if acc is None else acc + delta


def _eval_custom_target(
    t: Points,
    ti: int,
    struct: QuadTreeStructure,
    leaf_members: dict[int, list[int]],
    summaries: list[Any],
    src_seq: Any,
    self_anc: set[int],
    *,
    center: Callable[[Any], Points],
    direct: Callable[[Points, Points, Any], Points],
    far_field: Callable[[Points, Any], Points],
    theta_sq: float,
    skip_self: bool,
) -> tuple[Any, int, int]:
    acc: Any = None
    direct_n = 0
    far_n = 0
    stack = [0]
    while stack:
        nid = stack.pop()
        summary = summaries[nid]
        if summary is None:
            continue
        can_approx = (nid not in self_anc) and int(struct.counts[nid]) > 1 and theta_sq > 0.0
        if can_approx and _accepts_opening(
            t, summary, float(struct.cell_sides[nid]), theta_sq, center
        ):
            acc = _add_opt(acc, far_field(t, summary))
            far_n += 1
            continue
        if nid in leaf_members:
            delta, cnt = _eval_leaf_direct(
                t, ti, leaf_members[nid], struct.points, src_seq, direct, skip_self
            )
            acc = _add_opt(acc, delta)
            direct_n += cnt
            continue
        stack.extend(int(cid) for cid in struct.children[nid] if int(cid) >= 0)
    if acc is None:
        acc = np.zeros_like(direct(t, struct.points[0], src_seq[0]))
    return acc, direct_n, far_n


def _eval_custom_bh(
    struct: QuadTreeStructure,
    leaf_members: dict[int, list[int]],
    summaries: list[Any],
    src_seq: Any,
    targets: Points,
    *,
    center: Callable[[Any], Points],
    direct: Callable[[Points, Points, Any], Points],
    far_field: Callable[[Points, Any], Points],
    theta_sq: float,
    skip_self: bool,
) -> tuple[list[Any], int, int]:
    point_leaf: dict[int, int] = {}
    if skip_self:
        for lid, pids in leaf_members.items():
            for pid in pids:
                point_leaf[pid] = lid

    outputs: list[Any] = []
    direct_n = 0
    far_n = 0
    for ti in range(targets.shape[0]):
        self_anc = _node_ancestors(struct, point_leaf[ti]) if skip_self else set()
        val, dn, fn = _eval_custom_target(
            targets[ti],
            ti,
            struct,
            leaf_members,
            summaries,
            src_seq,
            self_anc,
            center=center,
            direct=direct,
            far_field=far_field,
            theta_sq=theta_sq,
            skip_self=skip_self,
        )
        outputs.append(val)
        direct_n += dn
        far_n += fn
    return outputs, direct_n, far_n
