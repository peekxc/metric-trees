"""Oracle and degeneracy tests for `SegmentTree` and `IntervalTree`."""

from __future__ import annotations

import math

import numpy as np
import pytest

from spatial_trees import IntervalTree, SegmentTree, union_area_2d, union_perimeter_2d
from spatial_trees.types import BoundaryName, SegmentOpName


def test_segment_tree_all_ops_and_lazy_updates_match_numpy_oracle() -> None:
    rng = np.random.default_rng(101)
    ops: tuple[SegmentOpName, ...] = ("sum", "min", "max", "argmin", "argmax")

    for n in (1, 5, 16, 33):
        init = rng.integers(-10, 11, size=n).astype(np.float64)
        for op in ops:
            arr = init.copy()
            seg = SegmentTree(arr, op=op)
            assert len(seg) == n and seg.op == op

            for step in range(90):
                a = int(rng.integers(0, n))
                b = int(rng.integers(0, n))
                lo, hi = min(a, b), max(a, b) + 1
                mode = step % 5
                if mode == 0:
                    val = float(rng.integers(-8, 9))
                    arr[a] = val
                    seg[a] = val
                elif mode == 1:
                    delta = float(rng.integers(-4, 5))
                    arr[lo:hi] += delta
                    seg.range_add(lo, hi, delta)
                elif mode == 2:
                    val = float(rng.integers(-8, 9))
                    arr[lo:hi] = val
                    seg[lo:hi] = val
                elif mode == 3:
                    got_val, got_idx = seg.query_arg(lo, hi)
                    slc = arr[lo:hi]
                    if op == "sum":
                        assert got_val == pytest.approx(float(np.sum(slc)), abs=1e-9)
                        assert got_idx is None
                    elif op == "min":
                        assert got_val == pytest.approx(float(np.min(slc)), abs=1e-9)
                    elif op == "max":
                        assert got_val == pytest.approx(float(np.max(slc)), abs=1e-9)
                    elif op == "argmin":
                        assert got_val == pytest.approx(float(np.min(slc)), abs=1e-9)
                        assert got_idx == lo + int(np.argmin(slc))
                    else:
                        assert got_val == pytest.approx(float(np.max(slc)), abs=1e-9)
                        assert got_idx == lo + int(np.argmax(slc))
                else:
                    assert seg[lo:hi] == pytest.approx(seg.query(lo, hi), abs=1e-12)

            assert np.allclose(seg.to_array(), arr, atol=1e-9)
            assert seg[-1] == pytest.approx(float(arr[-1]), abs=1e-9)

            # Batch query verification.
            qs = np.column_stack((rng.integers(0, n, size=10), rng.integers(0, n, size=10)))
            qs = np.column_stack(
                (np.minimum(qs[:, 0], qs[:, 1]), np.maximum(qs[:, 0], qs[:, 1]) + 1)
            )
            b_vals = seg.query(qs)
            assert isinstance(b_vals, np.ndarray)
            b_vals2, b_idxs = seg.query_arg(qs)
            assert isinstance(b_vals2, np.ndarray) and isinstance(b_idxs, np.ndarray)
            assert np.allclose(b_vals, b_vals2, atol=1e-12)
            for row_i, (lo, hi) in enumerate(qs):
                v, idx = seg.query_arg(int(lo), int(hi))
                assert b_vals[row_i] == pytest.approx(v, abs=1e-12)
                assert int(b_idxs[row_i]) == (-1 if idx is None else idx)


def test_interval_tree_stabbing_overlap_and_point_membership() -> None:
    rng = np.random.default_rng(113)
    lo_raw = np.round(rng.uniform(-10.0, 10.0, size=35), 1)
    widths = np.round(rng.uniform(0.0, 5.0, size=35), 1)
    widths[::6] = 0.0  # degenerate point intervals [a, a]
    intervals = np.column_stack((lo_raw, lo_raw + widths))
    points = rng.uniform(-12.0, 16.0, size=90)

    tree = IntervalTree(intervals, points=points)
    assert len(tree) == 35 and tree.n_points == 90
    assert tree.endpoints.ndim == 1
    assert "IntervalTree(" in repr(tree)

    mids = 0.5 * (intervals[:, 0] + intervals[:, 1])
    probes = np.concatenate(([-20.0, 25.0], intervals[:, 0], intervals[:, 1], mids))
    stab_res = tree.stab(probes)
    assert isinstance(stab_res, tuple)
    indptr, indices = stab_res
    for pi, x in enumerate(probes):
        got = tree.stab(float(x))
        batch_row = indices[int(indptr[pi]) : int(indptr[pi + 1])]
        exp = np.flatnonzero((intervals[:, 0] <= x) & (x <= intervals[:, 1]))
        assert np.array_equal(got, exp)
        assert np.array_equal(batch_row, exp)

    for _ in range(30):
        u, v = rng.uniform(-12.0, 16.0, size=2)
        qlo, qhi = float(min(u, v)), float(max(u, v))
        got_ov = tree.query_overlap(qlo, qhi)
        exp_ov = np.flatnonzero((intervals[:, 0] <= qhi) & (intervals[:, 1] >= qlo))
        assert np.array_equal(got_ov, exp_ov)

        got_pts = tree.query_points(qlo, qhi)
        exp_pts = np.flatnonzero((points >= qlo) & (points <= qhi))
        assert np.array_equal(got_pts, exp_pts)

    for iid in range(len(tree)):
        lo, hi = intervals[iid]
        exp_m = np.flatnonzero((points >= lo) & (points <= hi))
        assert np.array_equal(tree.interval_points(iid), exp_m)


def test_segment_and_interval_degeneracies_and_validation() -> None:
    empty_seg = SegmentTree([], op="sum")
    assert len(empty_seg) == 0
    assert empty_seg.query(0, 0) == 0.0
    assert empty_seg.to_array().size == 0
    assert "SegmentTree(" in repr(empty_seg)

    seg = SegmentTree([1.0, 2.0, 3.0], op="min")
    assert seg.query(1, 1) == math.inf

    empty_iv = IntervalTree(np.zeros((0, 2)))
    assert len(empty_iv) == 0
    empty_stab = empty_iv.stab(0.0)
    assert isinstance(empty_stab, np.ndarray) and empty_stab.size == 0
    assert empty_iv.query_overlap(0.0, 1.0).size == 0

    invalid_calls = (
        lambda: SegmentTree([1.0], op="median"),  # pyrefly: ignore[bad-argument-type]
        lambda: SegmentTree([math.nan]),
        lambda: seg.query(2, 1),
        lambda: seg.update_point(5, 1.0),
        lambda: seg.range_add(0, 2, math.inf),
        lambda: seg.range_assign(0, 2, math.nan),
        lambda: seg[::2],
        lambda: IntervalTree([[2.0, 1.0]]),
        lambda: IntervalTree([1.0, 2.0]),
        lambda: empty_iv.query_overlap(2.0, 1.0),
        lambda: empty_iv.interval_points(0),
    )
    for fn in invalid_calls:
        with pytest.raises((ValueError, IndexError)):
            fn()


def _in_interval(x: float, lo: float, hi: float, closed: BoundaryName) -> bool:
    if closed == "both":
        return lo <= x <= hi
    if closed == "left":
        return lo <= x < hi
    if closed == "right":
        return lo < x <= hi
    return lo < x < hi


def _stab_oracle(
    x: float,
    ivs: np.ndarray,
    active: list[bool],
    closed: BoundaryName,
) -> list[int]:
    return [
        i
        for i in range(len(ivs))
        if active[i] and _in_interval(x, float(ivs[i, 0]), float(ivs[i, 1]), closed)
    ]


def test_segment_tree_elementary_intervals_boundaries_and_semidynamic_oracle() -> None:
    rng = np.random.default_rng(2026)
    boundaries: tuple[BoundaryName, ...] = ("both", "left", "right", "neither")
    grid_pts = np.round(rng.integers(-6, 7, size=(24, 2)).astype(np.float64), 1)
    lo_col = np.minimum(grid_pts[:, 0], grid_pts[:, 1])
    hi_col = np.maximum(grid_pts[:, 0], grid_pts[:, 1])
    ivs = np.column_stack((lo_col, hi_col))
    ivs[0] = [1.0, 1.0]  # explicit degenerate point interval

    for closed in boundaries:
        seg = SegmentTree.from_intervals(ivs, closed=closed, op="sum")
        eps = seg.endpoints
        assert len(seg) == 2 * len(eps) - 1
        assert seg.n_intervals == len(ivs)

        # Build test probes: all endpoints, all gap midpoints, and outside bounds.
        mids = 0.5 * (eps[:-1] + eps[1:])
        probes = np.concatenate(([eps[0] - 1.0, eps[-1] + 1.0], eps, mids))

        active = [True] * len(ivs)
        for step in range(4):
            indptr, flat_ids = seg.stab(probes)
            batch_counts = seg.stab_count(probes)
            assert isinstance(batch_counts, np.ndarray)
            for pi, x in enumerate(probes):
                xf = float(x)
                exp = _stab_oracle(xf, ivs, active, closed)
                got = seg.stab(xf)
                assert isinstance(got, np.ndarray)
                assert got.tolist() == exp
                assert flat_ids[int(indptr[pi]) : int(indptr[pi + 1])].tolist() == exp
                assert seg.stab_count(xf) == pytest.approx(float(len(exp)), abs=1e-12)
                assert float(batch_counts[pi]) == pytest.approx(float(len(exp)), abs=1e-12)

            # Exact measure over full domain and unaligned sub-window [a, b].
            oracle_meas = 0.0
            for j in range(len(eps) - 1):
                mid = 0.5 * float(eps[j] + eps[j + 1])
                if _stab_oracle(mid, ivs, active, closed):
                    oracle_meas += float(eps[j + 1] - eps[j])
            assert seg.measure() == pytest.approx(oracle_meas, abs=1e-11)

            wlo, whi = -3.25, 3.75
            oracle_sub = 0.0
            for j in range(len(eps) - 1):
                a, b = max(wlo, float(eps[j])), min(whi, float(eps[j + 1]))
                if a < b and _stab_oracle(0.5 * (a + b), ivs, active, closed):
                    oracle_sub += b - a
            assert seg.measure(wlo, whi) == pytest.approx(oracle_sub, abs=1e-11)

            # Connected components on the 2m - 1 elementary partition.
            elem_cov: list[bool] = []
            for j in range(len(eps)):
                elem_cov.append(bool(_stab_oracle(float(eps[j]), ivs, active, closed)))
                if j + 1 < len(eps):
                    mid = 0.5 * float(eps[j] + eps[j + 1])
                    elem_cov.append(bool(_stab_oracle(mid, ivs, active, closed)))
            starts = [c and (idx == 0 or not elem_cov[idx - 1]) for idx, c in enumerate(elem_cov)]
            assert seg.n_components() == sum(starts)

            # Delete a subset of intervals semi-dynamically.
            for rm_id in range(step * 4, min(len(ivs), (step + 1) * 4)):
                assert seg.remove(rm_id) is True
                assert seg.remove(rm_id) is False
                active[rm_id] = False


def test_segment_tree_coord_lazy_tree_descent_and_klee_2d() -> None:
    # Coordinate-addressed lazy updates + weighted integral + measure under range_assign.
    seg = SegmentTree.from_endpoints([0.0, 2.0, 5.0, 9.0], op="sum")
    seg.range_add_interval(0.0, 5.0, 3.0, closed="left")
    assert seg.query_interval(0.0, 5.0) == pytest.approx(15.0, abs=1e-12)
    assert seg.query_interval(1.0, 4.0) == pytest.approx(9.0, abs=1e-12)
    assert seg.measure() == pytest.approx(5.0, abs=1e-12)

    seg.range_assign_interval(2.0, 9.0, 2.0, closed="both")
    assert seg.value_at(2.0) == pytest.approx(2.0, abs=1e-12)
    assert seg.query_interval(0.0, 9.0) == pytest.approx(3.0 * 2.0 + 2.0 * 7.0, abs=1e-12)
    assert seg.measure() == pytest.approx(9.0, abs=1e-12)
    seg.range_assign_interval(2.0, 5.0, 0.0, closed="neither")
    assert seg.measure() == pytest.approx(6.0, abs=1e-12)

    # Tree-descent O(log n) search against naive scan.
    vals = np.array([2.0, 1.0, 5.0, 3.0, 8.0, 0.0, 4.0], dtype=np.float64)
    arr_seg = SegmentTree(vals, op="sum")
    assert arr_seg.find_first_ge(0, 7, 5.0) == 2
    assert arr_seg.find_first_ge(3, 7, 5.0) == 4
    assert arr_seg.find_first_ge(5, 7, 5.0) is None
    assert arr_seg.prefix_lower_bound(0.0) == 0
    assert arr_seg.prefix_lower_bound(2.5) == 1
    assert arr_seg.prefix_lower_bound(8.0) == 2
    assert arr_seg.prefix_lower_bound(24.0) is None

    # Klee 2D union area & perimeter vs exact coordinate-grid oracle on random integer rects.
    rng = np.random.default_rng(77)
    for trial in range(8):
        n_rects = 12 + trial * 3
        x0 = rng.integers(0, 12, size=n_rects)
        y0 = rng.integers(0, 10, size=n_rects)
        x1 = x0 + rng.integers(0, 5, size=n_rects)  # includes degenerate zero-width
        y1 = y0 + rng.integers(0, 5, size=n_rects)
        rects = np.column_stack((x0, y0, x1, y1)).astype(np.float64)

        grid = np.zeros((17, 15), dtype=bool)
        for rx0, ry0, rx1, ry1 in zip(x0, y0, x1, y1, strict=True):
            if rx0 < rx1 and ry0 < ry1:
                grid[rx0:rx1, ry0:ry1] = True
        oracle_area = float(np.sum(grid))
        # Count unit boundary edges between occupied and unoccupied cells.
        padded = np.pad(grid, 1, constant_values=False)
        horiz = np.sum(padded[:, 1:] != padded[:, :-1])
        vert = np.sum(padded[1:, :] != padded[:-1, :])
        oracle_perim = float(horiz + vert)

        assert union_area_2d(rects) == pytest.approx(oracle_area, abs=1e-11)
        assert union_perimeter_2d(rects) == pytest.approx(oracle_perim, abs=1e-11)

    assert union_area_2d(np.zeros((0, 4))) == 0.0
    assert union_perimeter_2d(np.zeros((0, 4))) == 0.0
