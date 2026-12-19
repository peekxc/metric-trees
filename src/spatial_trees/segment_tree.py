"""Contains iterative flat-array segment trees and elementary-interval stabbing indexes."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from ._core import _IntervalTree, _SegmentTree
from ._core import union_area_2d as _union_area_2d
from ._core import union_perimeter_2d as _union_perimeter_2d
from .types import (
    BoundaryName,
    Distances,
    Indices,
    Indptr,
    IntervalTreeStructure,
    Points,
    SegmentOpName,
    SegmentTreeStructure,
)
from .utility import ensure

_VALID_OPS = frozenset({"sum", "min", "max", "argmin", "argmax"})
_VALID_CLOSED = frozenset({"both", "left", "right", "neither"})


def _as_1d_float(data: ArrayLike, *, name: str) -> Distances:
    arr = np.ascontiguousarray(np.asarray(data, dtype=np.float64))
    ensure(arr.ndim == 1, f"{name} must be a 1D array, got {arr.ndim}D")
    all_finite = bool(np.all(np.isfinite(arr)))
    ensure(all_finite, f"{name} must contain only finite values")
    return arr


def _normalize_slice(slc: slice, length: int) -> tuple[int, int]:
    ensure(slc.step is None or slc.step == 1, "SegmentTree slices require step=1")
    start, stop, _ = slc.indices(length)
    return start, max(start, stop)


def _as_intervals_2d(data: ArrayLike, *, name: str = "intervals") -> Points:
    ivs = np.ascontiguousarray(np.asarray(data, dtype=np.float64))
    shape_ok = ivs.ndim == 2 and ivs.shape[1] == 2
    ensure(shape_ok, f"{name} must have shape (m, 2), got {ivs.shape}")
    all_finite = bool(np.all(np.isfinite(ivs)))
    ensure(all_finite, f"{name} must contain only finite values")
    ordered = bool(np.all(ivs[:, 0] <= ivs[:, 1])) if ivs.shape[0] > 0 else True
    ensure(ordered, "each interval must satisfy low <= high")
    return ivs


def _as_rectangles_2d(data: ArrayLike) -> Points:
    rects = np.ascontiguousarray(np.asarray(data, dtype=np.float64))
    shape_ok = rects.ndim == 2 and rects.shape[1] == 4
    ensure(shape_ok, f"rectangles must have shape (n, 4), got {rects.shape}")
    all_finite = bool(np.all(np.isfinite(rects)))
    ensure(all_finite, "rectangles must contain only finite values")
    ordered = (
        bool(np.all(rects[:, 0] <= rects[:, 2]) and np.all(rects[:, 1] <= rects[:, 3]))
        if rects.shape[0] > 0
        else True
    )
    ensure(ordered, "each rectangle must satisfy x0 <= x1 and y0 <= y1")
    return rects


def _validate_closed(closed: str) -> None:
    msg = f"closed must be 'both', 'left', 'right', or 'neither', got {closed!r}"
    ensure(closed in _VALID_CLOSED, msg)


class SegmentTree:
    """Elementary-interval flat-array segment tree supporting geometric and lazy range queries.

    This class unifies Bentley and Lee's elementary-interval segment tree over known
    sorted endpoints with Al.Cash's iterative power-of-two lazy range engine. It can be
    constructed from a 1D array of values (implicit unit intervals $[i, i+1)$), from an
    explicit endpoint universe via
    [from_endpoints][spatial_trees.segment_tree.SegmentTree.from_endpoints], or directly
    from intervals via
    [from_intervals][spatial_trees.segment_tree.SegmentTree.from_intervals].

    Args:
        values: One-dimensional array-like of finite numeric values.
        op: Associative aggregate operation name.

    See Also:
        [IntervalTree][spatial_trees.segment_tree.IntervalTree],
        [union_area_2d][spatial_trees.segment_tree.union_area_2d],
        [union_perimeter_2d][spatial_trees.segment_tree.union_perimeter_2d]
    """

    def __init__(
        self,
        values: ArrayLike,
        *,
        op: SegmentOpName = "sum",
        _core: _SegmentTree | None = None,
    ) -> None:
        if _core is not None:
            self._core = _core
            return
        ensure(op in _VALID_OPS, f"unsupported SegmentTree op {op!r}")
        arr = _as_1d_float(values, name="values")
        self._core = _SegmentTree(arr, op=op)

    @classmethod
    def from_endpoints(
        cls,
        endpoints: ArrayLike,
        *,
        op: SegmentOpName = "sum",
    ) -> SegmentTree:
        """Build an elementary-interval segment tree over sorted unique endpoints $E$.

        This factory partitions $[e_0, e_{m-1}]$ into Lee's $2m - 1$ alternating closed
        point singletons $[e_i, e_i]$ (width $0$) and open gaps $(e_i, e_{i+1})$ (width
        $e_{i+1} - e_i$), supporting semi-dynamic interval insertion/deletion, stabbing,
        union measure, connected components, and coordinate-addressed lazy range updates.

        Args:
            endpoints: 1D numeric array-like of finite endpoint coordinates.
            op: Default aggregate operation for range queries.

        Returns:
            Initialized [SegmentTree][spatial_trees.segment_tree.SegmentTree] over $E$.
        """
        ensure(op in _VALID_OPS, f"unsupported SegmentTree op {op!r}")
        eps = _as_1d_float(endpoints, name="endpoints")
        core = _SegmentTree.from_endpoints(eps, op=op)
        return cls(np.empty(0, dtype=np.float64), _core=core)

    @classmethod
    def from_intervals(
        cls,
        intervals: ArrayLike,
        *,
        closed: BoundaryName = "both",
        weights: ArrayLike | None = None,
        op: SegmentOpName = "sum",
    ) -> SegmentTree:
        """Build an elementary-interval segment tree populated with geometric intervals.

        This factory extracts sorted unique endpoints, constructs the $2m - 1$ elementary
        partition, registers every interval into its $O(\\log m)$ canonical nodes, and
        accumulates per-interval weights (default ``1.0``) into the depth field.

        Args:
            intervals: ``(m, 2)`` numeric array of interval bounds ``[low, high]``.
            closed: Boundary inclusion convention (``"both"``, ``"left"``, ``"right"``,
                or ``"neither"``).
            weights: Optional ``(m,)`` finite per-interval scalar weights (default ``1.0``).
            op: Default aggregate operation for range queries.

        Returns:
            Populated [SegmentTree][spatial_trees.segment_tree.SegmentTree].
        """
        ensure(op in _VALID_OPS, f"unsupported SegmentTree op {op!r}")
        _validate_closed(closed)
        ivs = _as_intervals_2d(intervals)
        w_arr = None if weights is None else _as_1d_float(weights, name="weights")
        if w_arr is not None:
            ensure(
                w_arr.shape[0] == ivs.shape[0],
                f"weights length {w_arr.shape[0]} != intervals length {ivs.shape[0]}",
            )
        core = _SegmentTree.from_intervals(ivs, closed=closed, weights=w_arr, op=op)
        return cls(np.empty(0, dtype=np.float64), _core=core)

    def __len__(self) -> int:
        """Return the number of elementary leaves (``n`` or ``2m - 1``)."""
        return self._core.n

    def __repr__(self) -> str:
        """Return a concise summary representation of this segment tree."""
        if self._core.has_endpoints:
            return (
                f"SegmentTree(n_leaves={len(self)}, n_endpoints={len(self.endpoints)}, "
                f"n_intervals={self.n_intervals}, op={self.op!r})"
            )
        return f"SegmentTree(n={len(self)}, op={self.op!r})"

    @property
    def op(self) -> str:
        """Return the configured associative aggregate operation name."""
        return self._core.op

    @property
    def capacity(self) -> int:
        """Return the internal power-of-two leaf capacity (``0`` when empty)."""
        return self._core.capacity

    @property
    def endpoints(self) -> Distances:
        """Return sorted unique real endpoints (empty for discrete unit-grid trees)."""
        return self._core.endpoints()

    @property
    def n_intervals(self) -> int:
        """Return the number of currently active registered geometric intervals."""
        return self._core.n_intervals

    def __getitem__(self, key: int | slice) -> float:
        """Query a single element ``seg[i]`` or half-open range aggregate ``seg[l:r]``."""
        if isinstance(key, slice):
            start, stop = _normalize_slice(key, len(self))
            vals, _ = self._core.query(np.array([[start, stop]], dtype=np.int64))
            return float(vals[0])
        idx = key + len(self) if key < 0 else key
        ensure(0 <= idx < len(self), f"index {key} out of range", exc=IndexError)
        vals, _ = self._core.query(np.array([[idx, idx + 1]], dtype=np.int64))
        return float(vals[0])

    def __setitem__(self, key: int | slice, value: float) -> None:
        """Update a single element ``seg[i] = v`` or assign a range ``seg[l:r] = v``."""
        if isinstance(key, slice):
            start, stop = _normalize_slice(key, len(self))
            self.range_assign(start, stop, value)
            return
        idx = key + len(self) if key < 0 else key
        ensure(0 <= idx < len(self), f"index {key} out of range", exc=IndexError)
        self.update_point(idx, value)

    def query(
        self,
        start: int | ArrayLike,
        end: int | None = None,
    ) -> float | Distances:
        """Evaluate the scalar aggregate over one range ``[start, end)`` or an ``(m, 2)`` batch.

        Args:
            start: Inclusive start index (with ``end`` supplied), or ``(m, 2)`` integer
                array of half-open ``[start, end)`` bounds when ``end is None``.
            end: Exclusive end index for a single range query.

        Returns:
            Aggregated scalar float for a single range, or ``(m,)`` float64 array for a batch.
        """
        if end is not None:
            s = int(start)  # pyrefly: ignore[bad-argument-type]
            ensure(0 <= s <= end <= len(self), f"invalid range [{s}, {end})")
            vals, _ = self._core.query(np.array([[s, end]], dtype=np.int64))
            return float(vals[0])
        arr = np.ascontiguousarray(np.asarray(start, dtype=np.int64))
        ok = arr.ndim == 2 and arr.shape[1] == 2
        ensure(ok, f"ranges must have shape (m, 2), got {arr.shape}")
        vals, _ = self._core.query(arr)
        return vals

    def query_arg(
        self,
        start: int | ArrayLike,
        end: int | None = None,
    ) -> tuple[float, int | None] | tuple[Distances, Indices]:
        """Evaluate range aggregates and achieving indices for one range or an ``(m, 2)`` batch.

        Args:
            start: Inclusive start index (with ``end``), or ``(m, 2)`` array of ranges.
            end: Exclusive end index for a single range query.

        Returns:
            ``(value, index)`` for a single range, or ``(values, indices)`` arrays for a batch
            (with ``-1`` where no achieving index applies).
        """
        if end is not None:
            s = int(start)  # pyrefly: ignore[bad-argument-type]
            ensure(0 <= s <= end <= len(self), f"invalid range [{s}, {end})")
            vals, idxs = self._core.query(np.array([[s, end]], dtype=np.int64))
            idx_val = int(idxs[0])
            return float(vals[0]), (None if idx_val < 0 else idx_val)
        arr = np.ascontiguousarray(np.asarray(start, dtype=np.int64))
        ok = arr.ndim == 2 and arr.shape[1] == 2
        ensure(ok, f"ranges must have shape (m, 2), got {arr.shape}")
        return self._core.query(arr)

    def update_point(self, index: int, value: float) -> None:
        """Replace the scalar element at ``index`` in $O(\\log n)$ time.

        Args:
            index: Zero-based element index.
            value: Finite replacement value.
        """
        val = float(value)
        ensure(0 <= index < len(self), f"index {index} out of range for length {len(self)}")
        ensure(math.isfinite(val), f"value must be finite, got {value}")
        self._core.update_point(index, val)

    def range_add(self, start: int, end: int, delta: float) -> None:
        """Add ``delta`` to every element in ``[start, end)`` using lazy propagation.

        Args:
            start: Inclusive start index.
            end: Exclusive end index.
            delta: Finite additive offset.
        """
        d = float(delta)
        ensure(0 <= start <= end <= len(self), f"invalid range [{start}, {end})")
        ensure(math.isfinite(d), f"delta must be finite, got {delta}")
        self._core.range_add(start, end, d)

    def range_assign(self, start: int, end: int, value: float) -> None:
        """Assign ``value`` to every element in ``[start, end)`` using lazy propagation.

        Args:
            start: Inclusive start index.
            end: Exclusive end index.
            value: Finite scalar value.
        """
        val = float(value)
        ensure(0 <= start <= end <= len(self), f"invalid range [{start}, {end})")
        ensure(math.isfinite(val), f"value must be finite, got {value}")
        self._core.range_assign(start, end, val)

    def query_interval(
        self,
        low: float,
        high: float,
        *,
        closed: BoundaryName = "both",
    ) -> float:
        """Evaluate the configured aggregate over an arbitrary real coordinate window.

        For ``op="sum"``, this returns the exact piecewise-constant integral
        $\\int_{\\text{low}}^{\\text{high}} f(x)\\,dx$ including exact gap clipping.

        Args:
            low: Lower coordinate bound.
            high: Upper coordinate bound (must satisfy ``low <= high``).
            closed: Boundary inclusion convention (``"both"``, ``"left"``, ``"right"``,
                or ``"neither"``).

        Returns:
            Aggregated scalar float over the coordinate window.
        """
        _validate_closed(closed)
        val, _ = self._core.query_coord(float(low), float(high), closed=closed)
        return float(val)

    def range_add_interval(
        self,
        low: float,
        high: float,
        delta: float,
        *,
        closed: BoundaryName = "both",
    ) -> None:
        """Lazily add ``delta`` across an endpoint-aligned coordinate interval.

        Args:
            low: Lower endpoint coordinate (must lie in ``self.endpoints``).
            high: Upper endpoint coordinate (must lie in ``self.endpoints``).
            delta: Finite additive offset.
            closed: Boundary inclusion convention.
        """
        _validate_closed(closed)
        d = float(delta)
        ensure(math.isfinite(d), f"delta must be finite, got {delta}")
        self._core.range_add_coord(float(low), float(high), d, closed=closed)

    def range_assign_interval(
        self,
        low: float,
        high: float,
        value: float,
        *,
        closed: BoundaryName = "both",
    ) -> None:
        """Lazily assign ``value`` across an endpoint-aligned coordinate interval.

        Args:
            low: Lower endpoint coordinate (must lie in ``self.endpoints``).
            high: Upper endpoint coordinate (must lie in ``self.endpoints``).
            value: Finite replacement scalar value.
            closed: Boundary inclusion convention.
        """
        _validate_closed(closed)
        val = float(value)
        ensure(math.isfinite(val), f"value must be finite, got {value}")
        self._core.range_assign_coord(float(low), float(high), val, closed=closed)

    def insert(
        self,
        low: float,
        high: float,
        *,
        closed: BoundaryName = "both",
        weight: float = 1.0,
    ) -> int:
        """Semi-dynamically insert an endpoint-aligned interval and return its ID.

        Args:
            low: Lower endpoint coordinate (must lie in ``self.endpoints``).
            high: Upper endpoint coordinate (must lie in ``self.endpoints``).
            closed: Boundary inclusion convention.
            weight: Finite additive weight applied to the depth field (default ``1.0``).

        Returns:
            Zero-based integer interval identifier usable with ``remove``.
        """
        _validate_closed(closed)
        w = float(weight)
        ensure(math.isfinite(w), f"weight must be finite, got {weight}")
        return self._core.insert_interval(float(low), float(high), closed=closed, weight=w)

    def remove(self, interval_id: int) -> bool:
        """Semi-dynamically delete a previously inserted interval by identifier.

        Args:
            interval_id: Zero-based identifier returned by ``insert`` or assigned by
                ``from_intervals``.

        Returns:
            ``True`` if the interval was active and removed, ``False`` if already removed.
        """
        ensure(interval_id >= 0, f"interval_id must be non-negative, got {interval_id}")
        return self._core.delete_interval(interval_id)

    def stab(self, x: float | ArrayLike) -> Indices | tuple[Indptr, Indices]:
        """Return active interval IDs containing coordinate ``x`` (zero duplicates).

        Args:
            x: Single finite coordinate or 1D array-like of probe coordinates.

        Returns:
            Sorted 1D ``int64`` interval IDs for a scalar probe, or CSR
            ``(indptr, indices)`` for a 1D batch.
        """
        if isinstance(x, (int, float, np.number)):
            val = float(x)
            ensure(math.isfinite(val), f"probe x must be finite, got {x}")
            _, indices = self._core.stab(np.array([val], dtype=np.float64))
            return indices
        arr = _as_1d_float(x, name="x")
        return self._core.stab(arr)

    def stab_count(self, x: float | ArrayLike) -> float | Distances:
        """Return the stabbing multiplicity at coordinate ``x`` in $O(\\log m)$ time.

        Args:
            x: Single finite coordinate or 1D array-like of probe coordinates.

        Returns:
            Scalar count for a single probe, or ``(q,)`` float64 array for a batch.
        """
        if isinstance(x, (int, float, np.number)):
            val = float(x)
            ensure(math.isfinite(val), f"probe x must be finite, got {x}")
            return float(self._core.stab_count(np.array([val], dtype=np.float64))[0])
        arr = _as_1d_float(x, name="x")
        return self._core.stab_count(arr)

    def value_at(self, x: float | ArrayLike) -> float | Distances:
        """Return the scalar field value at coordinate ``x`` in $O(\\log m)$ time.

        Args:
            x: Single finite coordinate or 1D array-like of probe coordinates.

        Returns:
            Scalar value for a single probe, or ``(q,)`` float64 array for a batch.
        """
        if isinstance(x, (int, float, np.number)):
            val = float(x)
            ensure(math.isfinite(val), f"probe x must be finite, got {x}")
            return float(self._core.value_at(np.array([val], dtype=np.float64))[0])
        arr = _as_1d_float(x, name="x")
        return self._core.value_at(arr)

    def measure(self, low: float | None = None, high: float | None = None) -> float:
        """Return the exact Lebesgue measure (covered length where value $> 0$).

        Runs in $O(1)$ time for the full domain (``low=None, high=None``) and $O(\\log N)$
        time for any coordinate sub-window ``[low, high]``.

        Args:
            low: Optional lower coordinate bound of a sub-window.
            high: Optional upper coordinate bound of a sub-window.

        Returns:
            Non-negative total covered length.
        """
        lo = None if low is None else float(low)
        hi = None if high is None else float(high)
        return float(self._core.measure(lo, hi))

    def n_components(self) -> int:
        """Return the number of disjoint maximal connected components in the covered union."""
        return self._core.n_components()

    def max_depth(
        self,
        low: float | None = None,
        high: float | None = None,
    ) -> tuple[float, float | None]:
        """Return ``(max_value, representative_coord)`` over the domain or ``[low, high]``."""
        lo = None if low is None else float(low)
        hi = None if high is None else float(high)
        return self._core.max_depth(lo, hi)

    def find_first_ge(self, start: int, end: int, threshold: float) -> int | None:
        """Find the smallest leaf index in ``[start, end)`` with value $\\ge \\text{threshold}$.

        Runs in $O(\\log N)$ time via top-down tree descent.
        """
        thr = float(threshold)
        ensure(not math.isnan(thr), "threshold must not be NaN")
        ensure(0 <= start <= end <= len(self), f"invalid range [{start}, {end})")
        return self._core.find_first_ge(start, end, thr)

    def prefix_lower_bound(self, target: float) -> int | None:
        """Find the smallest leaf index $i$ with weighted prefix sum $\\ge \\text{target}$.

        Runs in $O(\\log N)$ time via top-down tree descent (requires non-negative values).
        """
        t = float(target)
        ensure(math.isfinite(t), f"target must be finite, got {target}")
        return self._core.prefix_lower_bound(t)

    def to_array(self) -> Distances:
        """Materialize all ``n`` current leaf values as a one-dimensional float64 array."""
        return self._core.to_array()

    def structure(self) -> SegmentTreeStructure:
        """Export a read-only structural snapshot for inspection and visualization."""
        (n, cap, op), (values, tree_values, endpoints, intervals) = self._core.structure()
        return SegmentTreeStructure(
            n=n,
            cap=cap,
            op=op,
            values=values,
            tree_values=tree_values,
            endpoints=endpoints,
            intervals=intervals,
        )


def union_area_2d(rectangles: ArrayLike) -> float:
    """Compute the exact union area of axis-aligned 2D rectangles in $O(n \\log n)$ time.

    This sweep-line solver uses a 1D elementary-interval
    [SegmentTree][spatial_trees.segment_tree.SegmentTree] along the $y$-axis (Klee's
    measure problem) without requiring a multi-level 2D tree.

    Args:
        rectangles: ``(n, 4)`` numeric array of rectangles ``[x0, y0, x1, y1]``.

    Returns:
        Exact non-negative union area.
    """
    return float(_union_area_2d(_as_rectangles_2d(rectangles)))


def union_perimeter_2d(rectangles: ArrayLike) -> float:
    """Compute the exact union perimeter of axis-aligned 2D rectangles in $O(n \\log n)$ time.

    This sweep-line solver uses a 1D elementary-interval
    [SegmentTree][spatial_trees.segment_tree.SegmentTree] tracking both covered measure
    and active connected components along the $y$-axis (Bentley 1977 / Lee Ch. 18).

    Args:
        rectangles: ``(n, 4)`` numeric array of rectangles ``[x0, y0, x1, y1]``.

    Returns:
        Exact non-negative union perimeter.
    """
    return float(_union_perimeter_2d(_as_rectangles_2d(rectangles)))


class IntervalTree:
    """Centered interval tree for 1D stabbing, overlap, and point membership queries.

    This class stores each closed interval $[a_k, b_k]$ once at the highest node whose
    median split coordinate lies inside $[a_k, b_k]$, using strictly $O(m)$ space to
    answer point stabbing, interval overlap, and optional 1D point membership queries
    in $O(\\log m + k)$ time without duplicate hits.

    Args:
        intervals: ``(m, 2)`` numeric array of closed interval endpoints ``[low, high]``.
        points: Optional ``(n,)`` one-dimensional point coordinates indexed for membership queries.

    See Also:
        [SegmentTree][spatial_trees.segment_tree.SegmentTree],
        [BTree][spatial_trees.btree.BTree]
    """

    def __init__(self, intervals: ArrayLike, *, points: ArrayLike | None = None) -> None:
        ivs = np.ascontiguousarray(np.asarray(intervals, dtype=np.float64))
        shape_ok = ivs.ndim == 2 and ivs.shape[1] == 2
        ensure(shape_ok, f"intervals must have shape (m, 2), got {ivs.shape}")
        all_finite = bool(np.all(np.isfinite(ivs)))
        ensure(all_finite, "intervals must contain only finite values")
        ordered = bool(np.all(ivs[:, 0] <= ivs[:, 1])) if ivs.shape[0] > 0 else True
        ensure(ordered, "each interval must satisfy low <= high")
        pts = None if points is None else _as_1d_float(points, name="points")
        self._core = _IntervalTree(ivs, points=pts)

    def __len__(self) -> int:
        """Return the number of indexed closed intervals."""
        return self._core.n_intervals

    def __repr__(self) -> str:
        """Return a concise summary representation of this interval tree."""
        return f"IntervalTree(n_intervals={self.n_intervals}, n_points={self.n_points})"

    @property
    def n_intervals(self) -> int:
        """Return the number of indexed closed intervals."""
        return self._core.n_intervals

    @property
    def n_points(self) -> int:
        """Return the number of attached 1D points."""
        return self._core.n_points

    @property
    def n_nodes(self) -> int:
        """Return the number of centered split nodes in the interval tree."""
        return self._core.n_nodes

    @property
    def height(self) -> int:
        """Return the maximum depth of the centered interval tree."""
        return self._core.height

    @property
    def bounds(self) -> tuple[float, float] | None:
        """Return ``(min_endpoint, max_endpoint)`` over indexed intervals, or ``None``."""
        return self._core.bounds

    @property
    def endpoints(self) -> Distances:
        """Return the sorted array of unique interval endpoints."""
        return self._core.endpoints()

    def stab(self, x: float | ArrayLike) -> Indices | tuple[Indptr, Indices]:
        """Return interval indices containing scalar ``x`` or a 1D batch of coordinates.

        Args:
            x: Finite scalar query coordinate or ``(q,)`` array-like of query coordinates.

        Returns:
            Sorted ``int64`` interval indices for scalar ``x``, or CSR ``(indptr, indices)``
            for a 1D batch.
        """
        if isinstance(x, (int, float, np.number)):
            val = float(x)
            ensure(math.isfinite(val), f"x must be finite, got {x}")
            _, ids = self._core.stab(np.array([val], dtype=np.float64))
            return ids
        arr = _as_1d_float(x, name="xs")
        return self._core.stab(arr)

    def query_overlap(self, low: float, high: float) -> Indices:
        """Return sorted indices of all indexed intervals intersecting ``[low, high]``.

        Args:
            low: Lower bound of the closed query interval.
            high: Upper bound of the closed query interval ($\\text{low} \\le \\text{high}$).

        Returns:
            Sorted 1D ``int64`` array of overlapping interval indices.
        """
        lo, hi = float(low), float(high)
        ensure(math.isfinite(lo) and math.isfinite(hi), "query bounds must be finite")
        ensure(lo <= hi, f"low {low} must be <= high {high}")
        return self._core.query_overlap(lo, hi)

    def query_points(self, low: float, high: float) -> Indices:
        """Return sorted original indices of attached 1D points inside ``[low, high]``.

        Args:
            low: Lower bound of the closed query interval.
            high: Upper bound of the closed query interval.

        Returns:
            Sorted 1D ``int64`` array of point indices in ``[low, high]``.
        """
        lo, hi = float(low), float(high)
        ensure(math.isfinite(lo) and math.isfinite(hi), "query bounds must be finite")
        ensure(lo <= hi, f"low {low} must be <= high {high}")
        return self._core.query_points(lo, hi)

    def interval_points(self, interval_id: int) -> Indices:
        """Return sorted indices of attached 1D points falling inside interval ``interval_id``.

        Args:
            interval_id: Zero-based index of an indexed interval.

        Returns:
            Sorted 1D ``int64`` array of point indices contained in that interval.
        """
        ensure(
            0 <= interval_id < self.n_intervals,
            f"interval_id {interval_id} out of range for {self.n_intervals} intervals",
        )
        return self._core.interval_points(interval_id)

    def structure(self) -> IntervalTreeStructure:
        """Export a read-only structural snapshot for inspection and visualization."""
        n_intervals, (endpoints, intervals, node_counts, points) = self._core.structure()
        return IntervalTreeStructure(
            n_intervals=n_intervals,
            endpoints=endpoints,
            intervals=intervals,
            node_counts=node_counts,
            points=points,
        )
