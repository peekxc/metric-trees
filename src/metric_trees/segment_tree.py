"""Contains iterative flat-array segment trees and elementary-interval stabbing indexes."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from ._core import _IntervalTree, _SegmentTree
from .types import (
    Distances,
    Indices,
    Indptr,
    IntervalTreeStructure,
    SegmentOpName,
    SegmentTreeStructure,
)
from .utility import ensure

_VALID_OPS = frozenset({"sum", "min", "max", "argmin", "argmax"})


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


class SegmentTree:
    """Iterative flat-array segment tree for associative range queries and lazy updates.

    This class indexes a one-dimensional sequence of real values in a contiguous binary
    heap supporting $O(\\log n)$ range queries (``"sum"``, ``"min"``, ``"max"``,
    ``"argmin"``, ``"argmax"``), single-element updates, and lazy range additions or
    range assignments.

    Args:
        values: One-dimensional array-like of finite numeric values.
        op: Associative aggregate operation name.

    See Also:
        [IntervalTree][metric_trees.segment_tree.IntervalTree],
        [BTree][metric_trees.btree.BTree]
    """

    def __init__(self, values: ArrayLike, *, op: SegmentOpName = "sum") -> None:
        ensure(op in _VALID_OPS, f"unsupported SegmentTree op {op!r}")
        arr = _as_1d_float(values, name="values")
        self._core = _SegmentTree(arr, op=op)

    def __len__(self) -> int:
        """Return the number of indexed elements."""
        return self._core.n

    def __repr__(self) -> str:
        """Return a concise summary representation of this segment tree."""
        return f"SegmentTree(n={len(self)}, op={self.op!r})"

    @property
    def op(self) -> str:
        """Return the configured associative aggregate operation name."""
        return self._core.op

    def __getitem__(self, key: int | slice) -> float:
        """Query a single element ``seg[i]`` or half-open range aggregate ``seg[l:r]``."""
        if isinstance(key, slice):
            start, stop = _normalize_slice(key, len(self))
            return self.query(start, stop)
        idx = key + len(self) if key < 0 else key
        ensure(0 <= idx < len(self), f"index {key} out of range", exc=IndexError)
        return self.query(idx, idx + 1)

    def __setitem__(self, key: int | slice, value: float) -> None:
        """Update a single element ``seg[i] = v`` or assign a range ``seg[l:r] = v``."""
        if isinstance(key, slice):
            start, stop = _normalize_slice(key, len(self))
            self.range_assign(start, stop, value)
            return
        idx = key + len(self) if key < 0 else key
        ensure(0 <= idx < len(self), f"index {key} out of range", exc=IndexError)
        self.update_point(idx, value)

    def query(self, start: int, end: int) -> float:
        """Evaluate the scalar range aggregate over the half-open index range ``[start, end)``.

        Args:
            start: Inclusive start index ($0 \\le \\text{start} \\le \\text{end} \\le n$).
            end: Exclusive end index.

        Returns:
            Aggregated scalar value (identity element when ``start == end``).
        """
        ensure(0 <= start <= end <= len(self), f"invalid range [{start}, {end})")
        val, _ = self._core.query(start, end)
        return val

    def query_arg(self, start: int, end: int) -> tuple[float, int | None]:
        """Evaluate the range aggregate and achieving index over ``[start, end)``.

        Args:
            start: Inclusive start index.
            end: Exclusive end index.

        Returns:
            Tuple ``(value, index)`` where ``index`` is the smallest achieving zero-based
            index for ``"argmin"`` or ``"argmax"``, and ``None`` for scalar-only ops or
            empty ranges.
        """
        ensure(0 <= start <= end <= len(self), f"invalid range [{start}, {end})")
        return self._core.query(start, end)

    def query_batch(self, ranges: ArrayLike) -> Distances:
        """Evaluate a batch of ``(m, 2)`` half-open index ranges ``[start, end)``.

        Args:
            ranges: ``(m, 2)`` integer array of ``[start, end)`` range bounds.

        Returns:
            ``(m,)`` float64 array of range aggregates.
        """
        arr = np.ascontiguousarray(np.asarray(ranges, dtype=np.int64))
        ok = arr.ndim == 2 and arr.shape[1] == 2
        ensure(ok, f"ranges must have shape (m, 2), got {arr.shape}")
        vals, _ = self._core.query_batch(arr)
        return vals

    def query_batch_arg(self, ranges: ArrayLike) -> tuple[Distances, Indices]:
        """Evaluate a batch of ``(m, 2)`` ranges returning both values and achieving indices.

        Args:
            ranges: ``(m, 2)`` integer array of ``[start, end)`` range bounds.

        Returns:
            Tuple ``(values, indices)`` where ``indices`` stores ``-1`` when absent.
        """
        arr = np.ascontiguousarray(np.asarray(ranges, dtype=np.int64))
        ok = arr.ndim == 2 and arr.shape[1] == 2
        ensure(ok, f"ranges must have shape (m, 2), got {arr.shape}")
        return self._core.query_batch(arr)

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

    def to_array(self) -> Distances:
        """Materialize all ``n`` current leaf values as a one-dimensional float64 array."""
        return self._core.to_array()

    def structure(self) -> SegmentTreeStructure:
        """Export a read-only structural snapshot for inspection and visualization."""
        (n, cap, op), (values, tree_values) = self._core.structure()
        return SegmentTreeStructure(n=n, cap=cap, op=op, values=values, tree_values=tree_values)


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
        [SegmentTree][metric_trees.segment_tree.SegmentTree],
        [BTree][metric_trees.btree.BTree]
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
    def endpoints(self) -> Distances:
        """Return the sorted array of unique interval endpoints."""
        return self._core.endpoints()

    def stab(self, x: float) -> Indices:
        """Return sorted indices of all closed intervals containing coordinate ``x``.

        Args:
            x: Finite scalar query coordinate.

        Returns:
            Sorted 1D ``int64`` array of interval indices satisfying $a_k \\le x \\le b_k$.
        """
        val = float(x)
        ensure(math.isfinite(val), f"x must be finite, got {x}")
        return self._core.stab(val)

    def stab_batch(self, xs: ArrayLike) -> tuple[Indptr, Indices]:
        """Evaluate stabbing queries for a 1D batch of coordinates in CSR format.

        Args:
            xs: ``(q,)`` array of finite query coordinates.

        Returns:
            Tuple ``(indptr, indices)`` where row ``i`` spans ``indptr[i]:indptr[i + 1]``.
        """
        arr = _as_1d_float(xs, name="xs")
        return self._core.stab_batch(arr)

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
