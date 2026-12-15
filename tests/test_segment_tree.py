"""Oracle and degeneracy tests for `SegmentTree` and `IntervalTree`."""

from __future__ import annotations

import math

import numpy as np
import pytest

from metric_trees import IntervalTree, SegmentTree
from metric_trees.types import SegmentOpName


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
            b_vals = seg.query_batch(qs)
            b_vals2, b_idxs = seg.query_batch_arg(qs)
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
    indptr, indices = tree.stab_batch(probes)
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
    assert empty_iv.stab(0.0).size == 0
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
