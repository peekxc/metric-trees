"""Contains the cache-conscious arena order-statistic B-tree and space-filling curve keys."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._core import (
    _BTree,
    _SpatialBTree,
    py_hilbert_decode_2d,
    py_hilbert_encode_2d,
    py_morton_decode_2d,
    py_morton_decode_3d,
    py_morton_encode_2d,
    py_morton_encode_3d,
)
from .types import BTreeStructure, Distances, Indices, Indptr, Points, as_points
from .utility import ensure


def _as_1d_float(data: ArrayLike, *, name: str) -> Distances:
    arr = np.ascontiguousarray(np.asarray(data, dtype=np.float64))
    ensure(arr.ndim == 1, f"{name} must be a 1D array, got {arr.ndim}D")
    all_finite = bool(np.all(np.isfinite(arr)))
    ensure(all_finite, f"{name} must contain only finite values")
    return arr


def _as_1d_i64(data: ArrayLike, *, name: str) -> Indices:
    arr = np.ascontiguousarray(np.asarray(data, dtype=np.int64))
    ensure(arr.ndim == 1, f"{name} must be a 1D array, got {arr.ndim}D")
    nonneg = bool(np.all(arr >= 0)) if arr.size > 0 else True
    ensure(nonneg, f"{name} must contain non-negative integer identifiers")
    return arr


class BTree:
    """Cache-conscious arena-allocated order-statistic B-tree for 1D numeric keys.

    This class stores sorted ``(key, value)`` pairs in contiguous arena nodes of branching
    order $B = 2t$, supporting $O(n)$ sorted bulk-loading, dynamic insertion and removal,
    and subtree-size augmentation for $O(\\log_B n)$ ``rank``, ``select``, ``predecessor``,
    ``successor``, and range scans.

    Args:
        keys: Optional ``(n,)`` initial finite numeric keys to bulk-load.
        values: Optional ``(n,)`` non-negative integer payloads (defaults to ``0..n - 1``).
        order: Branching order $B \\ge 4$ controlling keys per node (up to $2t - 1$).

    See Also:
        [SpatialBTree][spatial_trees.btree.SpatialBTree],
        [SegmentTree][spatial_trees.segment_tree.SegmentTree]
    """

    def __init__(
        self,
        keys: ArrayLike | None = None,
        values: ArrayLike | None = None,
        *,
        order: int = 16,
    ) -> None:
        ensure(order >= 4, f"BTree order must be at least 4, got {order}")
        if keys is None:
            ensure(values is None, "values cannot be provided without keys")
            self._core = _BTree(None, None, order=order)
            return
        k_arr = _as_1d_float(keys, name="keys")
        v_arr = None if values is None else _as_1d_i64(values, name="values")
        if v_arr is not None:
            ensure(v_arr.shape[0] == k_arr.shape[0], "values length must match keys length")
        self._core = _BTree(k_arr, v_arr, order=order)

    def __len__(self) -> int:
        """Return the number of stored entries."""
        return self._core.n_entries

    def __contains__(self, key: float) -> bool:
        """Return whether ``key`` is currently stored in this B-tree."""
        val = float(key)
        if not math.isfinite(val):
            return False
        return self._core.contains(val)

    def __repr__(self) -> str:
        """Return a concise summary representation of this B-tree."""
        return (
            f"BTree(n_entries={len(self)}, order={self.order}, "
            f"n_nodes={self.n_nodes}, height={self.height})"
        )

    @property
    def order(self) -> int:
        """Return the realized branching factor $B = 2t$."""
        return self._core.order

    @property
    def n_nodes(self) -> int:
        """Return the number of active nodes in the arena."""
        return self._core.n_nodes

    @property
    def height(self) -> int:
        """Return the height of the B-tree (0 when empty or a single leaf)."""
        return self._core.height

    @property
    def bounds(self) -> tuple[float, float] | None:
        """Return ``(min_key, max_key)`` in $O(\\log_B n)$ time, or ``None`` when empty."""
        return self._core.bounds

    def __getitem__(
        self,
        key: int | slice,
    ) -> tuple[float, int] | tuple[Distances, Indices]:
        """Select the ``key``-th smallest entry or return ``(keys, values)`` for a rank slice."""
        n = len(self)
        if isinstance(key, slice):
            ensure(key.step is None or key.step == 1, "BTree slices require step=1")
            start, stop, _ = key.indices(n)
            return self._core.slice(start, max(start, stop))
        idx = key + n if key < 0 else key
        ensure(0 <= idx < n, f"index {key} out of range", exc=IndexError)
        return self._core.select(idx)

    def insert(
        self,
        keys: float | ArrayLike,
        values: int | ArrayLike | None = None,
    ) -> None:
        """Insert one ``(key, value)`` pair or a 1D batch into the B-tree.

        Args:
            keys: Single finite numeric sort key or ``(m,)`` array-like of keys.
            values: Optional scalar payload (default ``0``) or ``(m,)`` non-negative
                integer payloads matching ``keys``.
        """
        if isinstance(keys, (int, float, np.number)):
            k = float(keys)
            ensure(math.isfinite(k), f"key must be finite, got {keys}")
            v = 0 if values is None else int(values)  # pyrefly: ignore[bad-argument-type]
            ensure(v >= 0, f"value must be non-negative, got {v}")
            self._core.insert(np.array([k], dtype=np.float64), np.array([v], dtype=np.int64))
            return
        k_arr = _as_1d_float(keys, name="keys")
        v_arr = None if values is None else _as_1d_i64(values, name="values")
        if v_arr is not None:
            ensure(v_arr.shape[0] == k_arr.shape[0], "values length must match keys length")
        self._core.insert(k_arr, v_arr)

    def remove(
        self,
        keys: float | ArrayLike,
        values: int | ArrayLike | None = None,
    ) -> bool | NDArray[np.bool_]:
        """Remove one matching entry or a 1D batch of targets from the B-tree.

        Args:
            keys: Single finite numeric key or ``(m,)`` array-like of keys to remove.
            values: Optional scalar or ``(m,)`` payload identifiers disambiguating duplicates.

        Returns:
            ``bool`` for a single key, or ``(m,)`` boolean array for a 1D batch.
        """
        if isinstance(keys, (int, float, np.number)):
            k = float(keys)
            ensure(math.isfinite(k), f"key must be finite, got {keys}")
            v_arr: Indices | None = None
            if values is not None:
                v_int = int(values)  # pyrefly: ignore[bad-argument-type]
                ensure(v_int >= 0, f"value must be non-negative, got {v_int}")
                v_arr = np.array([v_int], dtype=np.int64)
            return bool(self._core.remove(np.array([k], dtype=np.float64), v_arr)[0])
        k_arr = _as_1d_float(keys, name="keys")
        v_arr = None if values is None else _as_1d_i64(values, name="values")
        if v_arr is not None:
            ensure(v_arr.shape[0] == k_arr.shape[0], "values length must match keys length")
        return self._core.remove(k_arr, v_arr)

    def count_range(self, low: float, high: float) -> int:
        """Count stored entries satisfying ``low <= key <= high`` in $O(\\log_B n)$ time.

        This method uses subtree-size augmentation without scanning leaf entries.

        Args:
            low: Inclusive lower key bound.
            high: Inclusive upper key bound.

        Returns:
            Number of stored entries inside ``[low, high]``.
        """
        lo, hi = float(low), float(high)
        ensure(math.isfinite(lo) and math.isfinite(hi), "range bounds must be finite")
        ensure(lo <= hi, f"low {low} must be <= high {high}")
        return self._core.count_range(lo, hi)

    def rank(self, key: float) -> int:
        """Return the number of stored entries strictly less than ``key``.

        Args:
            key: Finite numeric query key.

        Returns:
            Zero-based order rank in ``0..=len(self)``.
        """
        k = float(key)
        ensure(math.isfinite(k), f"key must be finite, got {key}")
        return self._core.rank(k)

    def select(self, index: int) -> tuple[float, int]:
        """Return the ``index``-th smallest ``(key, value)`` pair in $O(\\log_B n)$ time.

        Args:
            index: Zero-based order statistic index ($0 \\le \\text{index} < n$).

        Returns:
            Tuple ``(key, value)`` at rank ``index``.
        """
        ensure(0 <= index < len(self), f"index {index} out of range", exc=IndexError)
        return self._core.select(index)

    def predecessor(self, key: float) -> tuple[float, int] | None:
        """Return the largest stored entry strictly less than ``key``, or ``None``.

        Args:
            key: Finite numeric query key.

        Returns:
            ``(key, value)`` tuple or ``None`` if no smaller key exists.
        """
        k = float(key)
        ensure(math.isfinite(k), f"key must be finite, got {key}")
        return self._core.predecessor(k)

    def successor(self, key: float) -> tuple[float, int] | None:
        """Return the smallest stored entry strictly greater than ``key``, or ``None``.

        Args:
            key: Finite numeric query key.

        Returns:
            ``(key, value)`` tuple or ``None`` if no larger key exists.
        """
        k = float(key)
        ensure(math.isfinite(k), f"key must be finite, got {key}")
        return self._core.successor(k)

    def range_scan(
        self,
        low: float | ArrayLike,
        high: float | ArrayLike,
    ) -> tuple[Distances, Indices] | tuple[Indptr, Distances, Indices]:
        """Return entries with ``low <= key <= high`` for one window or a 1D batch.

        Args:
            low: Inclusive scalar lower bound or ``(m,)`` array of lower bounds.
            high: Inclusive scalar upper bound or ``(m,)`` array of upper bounds.

        Returns:
            ``(keys, values)`` for scalar bounds, or CSR ``(indptr, keys, values)`` for 1D arrays.
        """
        if isinstance(low, (int, float, np.number)) and isinstance(high, (int, float, np.number)):
            lo, hi = float(low), float(high)
            ensure(math.isfinite(lo) and math.isfinite(hi), "range bounds must be finite")
            ensure(lo <= hi, f"low {low} must be <= high {high}")
            _, ks, vs = self._core.range_scan(
                np.array([lo], dtype=np.float64), np.array([hi], dtype=np.float64)
            )
            return ks, vs
        lo_arr = _as_1d_float(low, name="low")
        hi_arr = _as_1d_float(high, name="high")
        ensure(lo_arr.shape[0] == hi_arr.shape[0], "low and high must have equal length")
        ordered = bool(np.all(lo_arr <= hi_arr)) if lo_arr.size > 0 else True
        ensure(ordered, "every range must satisfy low <= high")
        return self._core.range_scan(lo_arr, hi_arr)

    def entries(self) -> tuple[Distances, Indices]:
        """Return all stored ``(keys, values)`` arrays in sorted key order."""
        return self._core.entries()

    def verify_invariants(self) -> None:
        """Verify sorted order, node occupancy bounds, uniform leaf depth, and subtree sizes."""
        self._core.verify_invariants()

    def structure(self) -> BTreeStructure:
        """Export a read-only structural snapshot for inspection and visualization."""
        (n_entries, n_nodes, order, height), arrays = self._core.structure()
        parent, depth, key_counts, subtree_sizes, min_keys, max_keys = arrays
        return BTreeStructure(
            n_entries=n_entries,
            n_nodes=n_nodes,
            order=order,
            height=height,
            parent=parent,
            depth=depth,
            key_counts=key_counts,
            subtree_sizes=subtree_sizes,
            min_keys=min_keys,
            max_keys=max_keys,
        )


def morton_encode(coords: ArrayLike) -> NDArray[np.uint64]:
    """Encode 2D or 3D unsigned integer grid coordinates into Morton (Z-order) keys.

    This function interleaves bits across coordinates (32 bits per axis in 2D, 21 bits per
    axis in 3D) to produce locality-preserving 64-bit unsigned integer keys.

    Args:
        coords: ``(n, 2)`` or ``(n, 3)`` non-negative integer grid coordinates.

    Returns:
        ``(n,)`` ``uint64`` array of Morton codes.
    """
    arr = np.asarray(coords)
    shape_ok = arr.ndim == 2 and arr.shape[1] in (2, 3)
    ensure(shape_ok, f"coords must have shape (n, 2) or (n, 3), got {arr.shape}")
    ensure(np.issubdtype(arr.dtype, np.integer), "coords must have an integer dtype")
    nonneg = bool(np.all(arr >= 0)) if arr.size > 0 else True
    ensure(nonneg, "coords must be non-negative")
    if arr.shape[1] == 2:
        max_ok = bool(np.all(arr <= 0xFFFF_FFFF)) if arr.size > 0 else True
        ensure(max_ok, "2D Morton coordinates must fit in uint32")
        u = np.ascontiguousarray(arr, dtype=np.uint32)
        return py_morton_encode_2d(np.ascontiguousarray(u[:, 0]), np.ascontiguousarray(u[:, 1]))
    max_ok = bool(np.all(arr <= 0x001F_FFFF)) if arr.size > 0 else True
    ensure(max_ok, "3D Morton coordinates must fit in 21-bit unsigned integers")
    u = np.ascontiguousarray(arr, dtype=np.uint32)
    return py_morton_encode_3d(
        np.ascontiguousarray(u[:, 0]),
        np.ascontiguousarray(u[:, 1]),
        np.ascontiguousarray(u[:, 2]),
    )


def morton_decode(codes: ArrayLike, *, dim: int = 2) -> NDArray[np.uint32]:
    """Decode 64-bit Morton (Z-order) keys back into 2D or 3D unsigned integer coordinates.

    Args:
        codes: ``(n,)`` array of ``uint64`` Morton codes.
        dim: Coordinate dimensionality (``2`` or ``3``).

    Returns:
        ``(n, dim)`` ``uint32`` coordinate array.
    """
    ensure(dim in (2, 3), f"dim must be 2 or 3, got {dim}")
    arr = np.ascontiguousarray(np.asarray(codes, dtype=np.uint64))
    ensure(arr.ndim == 1, f"codes must be 1D, got {arr.ndim}D")
    if dim == 2:
        xs, ys = py_morton_decode_2d(arr)
        return np.column_stack((xs, ys))
    xs, ys, zs = py_morton_decode_3d(arr)
    return np.column_stack((xs, ys, zs))


def hilbert_encode(coords: ArrayLike, *, bits: int = 16) -> NDArray[np.uint64]:
    """Encode 2D unsigned integer grid coordinates onto a planar Hilbert space-filling curve.

    Args:
        coords: ``(n, 2)`` integer coordinates in ``[0, 2**bits)``.
        bits: Resolution per axis in ``1..=31``.

    Returns:
        ``(n,)`` ``uint64`` array of Hilbert curve positions.
    """
    ensure(1 <= bits <= 31, f"bits must be in 1..=31, got {bits}")
    arr = np.asarray(coords)
    ensure(arr.ndim == 2 and arr.shape[1] == 2, f"coords must have shape (n, 2), got {arr.shape}")
    ensure(np.issubdtype(arr.dtype, np.integer), "coords must have an integer dtype")
    limit = 1 << bits
    in_bounds = bool(np.all((arr >= 0) & (arr < limit))) if arr.size > 0 else True
    ensure(in_bounds, f"coords must lie in [0, {limit}) for bits={bits}")
    u = np.ascontiguousarray(arr, dtype=np.uint32)
    return py_hilbert_encode_2d(np.ascontiguousarray(u[:, 0]), np.ascontiguousarray(u[:, 1]), bits)


def hilbert_decode(codes: ArrayLike, *, bits: int = 16) -> NDArray[np.uint32]:
    """Decode planar Hilbert curve positions back into 2D unsigned integer grid coordinates.

    Args:
        codes: ``(n,)`` ``uint64`` Hilbert curve positions in ``[0, 4**bits)``.
        bits: Resolution per axis in ``1..=31``.

    Returns:
        ``(n, 2)`` ``uint32`` coordinate array.
    """
    ensure(1 <= bits <= 31, f"bits must be in 1..=31, got {bits}")
    arr = np.ascontiguousarray(np.asarray(codes, dtype=np.uint64))
    ensure(arr.ndim == 1, f"codes must be 1D, got {arr.ndim}D")
    xs, ys = py_hilbert_decode_2d(arr, bits)
    return np.column_stack((xs, ys))


class SpatialBTree:
    """Dynamic 2D spatial index backed by a Morton-keyed arena B-tree.

    This class maps planar coordinates onto 64-bit Morton (Z-order) keys inside an arena
    B-tree, supporting streaming point insertion, point deletion, and exact axis-aligned
    box range queries via Morton sub-box interval decomposition.

    Args:
        points: ``(n, 2)`` initial planar point coordinates.
        bounds: Optional ``(min_x, min_y, max_x, max_y)`` quantization domain bounds.
        order: Underlying B-tree branching order $B \\ge 4$.

    See Also:
        [BTree][spatial_trees.btree.BTree], [QuadTree][spatial_trees.quadtree.QuadTree]
    """

    def __init__(
        self,
        points: ArrayLike,
        *,
        bounds: tuple[float, float, float, float] | None = None,
        order: int = 16,
    ) -> None:
        pts = as_points(points, name="points")
        ensure(pts.shape[1] == 2, f"points must have shape (n, 2), got {pts.shape}")
        ensure(order >= 4, f"order must be at least 4, got {order}")
        if bounds is not None:
            x0, y0, x1, y1 = (float(v) for v in bounds)
            finite = all(math.isfinite(v) for v in (x0, y0, x1, y1))
            ensure(finite and x0 <= x1 and y0 <= y1, f"invalid domain bounds {bounds}")
            bounds = (x0, y0, x1, y1)
        self._core = _SpatialBTree(pts, bounds=bounds, order=order)

    def __len__(self) -> int:
        """Return the number of active planar points stored in the index."""
        return self._core.n_points

    def __repr__(self) -> str:
        """Return a concise summary representation of this spatial B-tree."""
        return f"SpatialBTree(n_points={len(self)}, order={self.order})"

    @property
    def n_points(self) -> int:
        """Return the number of active planar points stored in the index."""
        return self._core.n_points

    @property
    def dim(self) -> int:
        """Return the spatial dimensionality (always ``2``)."""
        return 2

    @property
    def order(self) -> int:
        """Return the underlying B-tree branching order."""
        return self._core.order

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """Return the ``(min_x, min_y, max_x, max_y)`` quantization domain."""
        return self._core.bounds

    @property
    def n_nodes(self) -> int:
        """Return the number of active nodes in the backing B-tree arena."""
        return self._core.n_nodes

    @property
    def height(self) -> int:
        """Return the height of the backing B-tree."""
        return self._core.height

    def active_points(self) -> tuple[Indices, Points]:
        """Return ``(point_ids, points)`` for all active points in ascending ID order."""
        return self._core.active_points()

    def insert(self, points: ArrayLike) -> int | Indices:
        """Insert one 2D point ``(2,)`` or a batch ``(m, 2)`` and return assigned IDs.

        Args:
            points: Single ``(2,)`` planar coordinate vector or ``(m, 2)`` coordinate array.

        Returns:
            Zero-based integer ID for a single point, or ``(m,)`` ``int64`` IDs for a batch.
        """
        arr = np.ascontiguousarray(np.asarray(points, dtype=np.float64))
        if arr.ndim == 1:
            valid = arr.shape == (2,) and bool(np.all(np.isfinite(arr)))
            ensure(valid, "point must be a finite (2,) array")
            return int(self._core.insert(arr.reshape(1, 2))[0])
        pts = as_points(arr, name="points")
        ensure(pts.shape[1] == 2, f"points must have shape (m, 2), got {pts.shape}")
        return self._core.insert(pts)

    def remove(self, point_ids: int | ArrayLike) -> bool | NDArray[np.bool_]:
        """Remove one active point ID or a 1D batch of point identifiers.

        Args:
            point_ids: Single zero-based point ID or ``(m,)`` non-negative ID array.

        Returns:
            ``bool`` for a single ID, or ``(m,)`` boolean removal mask for a 1D batch.
        """
        if isinstance(point_ids, (int, np.integer)):
            pid = int(point_ids)
            ensure(pid >= 0, f"point_id must be non-negative, got {pid}")
            return bool(self._core.remove(np.array([pid], dtype=np.int64))[0])
        ids = _as_1d_i64(point_ids, name="point_ids")
        return self._core.remove(ids)

    def query_box(
        self,
        low: ArrayLike,
        high: ArrayLike,
    ) -> Indices | tuple[Indptr, Indices]:
        """Return active point IDs inside one rectangle ``(2,)`` or a batch ``(m, 2)``.

        Args:
            low: ``(2,)`` lower-left corner or ``(m, 2)`` lower-left corners.
            high: ``(2,)`` upper-right corner or ``(m, 2)`` upper-right corners.

        Returns:
            Sorted ``int64`` point IDs for a single box, or CSR ``(indptr, indices)`` for a batch.
        """
        lo_arr = np.ascontiguousarray(np.asarray(low, dtype=np.float64))
        hi_arr = np.ascontiguousarray(np.asarray(high, dtype=np.float64))
        if lo_arr.ndim == 1 and hi_arr.ndim == 1:
            ensure(
                lo_arr.shape == (2,) and hi_arr.shape == (2,),
                "low and high must each have shape (2,)",
            )
            finite = bool(np.all(np.isfinite(lo_arr)) and np.all(np.isfinite(hi_arr)))
            ordered = bool(lo_arr[0] <= hi_arr[0] and lo_arr[1] <= hi_arr[1])
            ensure(finite and ordered, "box bounds must be finite with low <= high")
            _, ids = self._core.query_box(lo_arr.reshape(1, 2), hi_arr.reshape(1, 2))
            return ids
        lo = as_points(lo_arr, name="low")
        hi = as_points(hi_arr, name="high")
        shape_ok = lo.shape == hi.shape and lo.shape[1] == 2
        ensure(shape_ok, "low and high must both have matching shape (m, 2)")
        ordered = bool(np.all(lo <= hi)) if lo.shape[0] > 0 else True
        ensure(ordered, "every box must satisfy low <= high along both axes")
        return self._core.query_box(lo, hi)
