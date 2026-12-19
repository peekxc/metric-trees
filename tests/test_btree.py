"""Oracle, invariant, and space-filling curve tests for `BTree` and `SpatialBTree`."""

from __future__ import annotations

import math

import numpy as np
import pytest

from spatial_trees import (
    BTree,
    SpatialBTree,
    hilbert_decode,
    hilbert_encode,
    morton_decode,
    morton_encode,
)


def test_btree_bulk_load_mutations_and_order_statistics() -> None:
    rng = np.random.default_rng(127)
    for order in (4, 8, 16):
        keys = np.round(rng.uniform(-50.0, 50.0, size=100), 1)
        vals = np.arange(100, dtype=np.int64)
        bt = BTree(keys, vals, order=order)
        bt.verify_invariants()
        assert len(bt) == 100 and bt.order == order
        assert "BTree(" in repr(bt)

        oracle = sorted(zip(keys.tolist(), vals.tolist(), strict=True))

        # Dynamic inserts and removals checking invariants on every step.
        for step in range(40):
            k = float(np.round(rng.uniform(-50.0, 50.0), 1))
            v = 100 + step
            bt.insert(k, v)
            oracle.append((k, v))
            oracle.sort()
            bt.verify_invariants()

        for _ in range(50):
            pick = int(rng.integers(0, len(oracle)))
            k, v = oracle.pop(pick)
            assert bt.remove(k, v) is True
            bt.verify_invariants()

        assert bt.remove(9999.0) is False
        got_k, got_v = bt.entries()
        assert list(zip(got_k.tolist(), got_v.tolist(), strict=True)) == oracle

        # Order statistics: rank, select, select(rank(k)) == k, predecessor, successor.
        for idx, (k, v) in enumerate(oracle):
            assert bt.select(idx) == (k, v)
            assert k in bt
            exp_rank = sum(1 for ok, _ in oracle if ok < k)
            assert bt.rank(k) == exp_rank
            assert bt.select(bt.rank(k))[0] == k

        for probe in (-100.0, -25.0, 0.0, 12.3, 49.9, 100.0):
            exp_pred = next(((ok, ov) for ok, ov in reversed(oracle) if ok < probe), None)
            exp_succ = next(((ok, ov) for ok, ov in oracle if ok > probe), None)
            assert bt.predecessor(probe) == exp_pred
            assert bt.successor(probe) == exp_succ

        # Range scans (single and batch).
        lows = np.array([-40.0, -5.0, 20.0, 60.0])
        highs = np.array([-10.0, 15.0, 45.0, 70.0])
        res = bt.range_scan(lows, highs)
        assert len(res) == 3
        indptr, b_keys, b_vals = res
        for qi, (lo, hi) in enumerate(zip(lows.tolist(), highs.tolist(), strict=True)):
            scan = bt.range_scan(lo, hi)
            assert len(scan) == 2
            rk, rv = scan
            exp = [(ok, ov) for ok, ov in oracle if lo <= ok <= hi]
            assert list(zip(rk.tolist(), rv.tolist(), strict=True)) == exp
            s0, s1 = int(indptr[qi]), int(indptr[qi + 1])
            assert np.array_equal(rk, b_keys[s0:s1])
            assert np.array_equal(rv, b_vals[s0:s1])


def test_morton_hilbert_and_spatial_btree() -> None:
    rng = np.random.default_rng(139)

    coords_2d = rng.integers(0, 65536, size=(80, 2), dtype=np.uint32)
    m2 = morton_encode(coords_2d)
    assert np.array_equal(morton_decode(m2, dim=2), coords_2d)

    coords_3d = rng.integers(0, 1 << 20, size=(60, 3), dtype=np.uint32)
    m3 = morton_encode(coords_3d)
    assert np.array_equal(morton_decode(m3, dim=3), coords_3d)

    h_codes = hilbert_encode(coords_2d, bits=16)
    assert np.array_equal(hilbert_decode(h_codes, bits=16), coords_2d)

    # Dynamic SpatialBTree streaming insert, remove, and exact box queries.
    pts_init = rng.uniform(-10.0, 10.0, size=(60, 2))
    sbt = SpatialBTree(pts_init, order=8)
    assert len(sbt) == 60 and sbt.order == 8
    assert len(sbt.bounds) == 4 and "SpatialBTree(" in repr(sbt)

    live: list[np.ndarray | None] = [row.copy() for row in pts_init]
    for _ in range(25):
        p = rng.uniform(-10.0, 10.0, size=2)
        pid = sbt.insert(p)
        assert pid == len(live)
        live.append(p)
    for rm_id in (0, 3, 15, 44, 70):
        assert sbt.remove(rm_id) is True
        live[rm_id] = None
    assert sbt.remove(0) is False
    assert len(sbt) == sum(p is not None for p in live)

    for _ in range(25):
        xs = rng.uniform(-10.0, 10.0, size=2)
        ys = rng.uniform(-10.0, 10.0, size=2)
        lo = np.array([min(xs), min(ys)])
        hi = np.array([max(xs), max(ys)])
        got = sbt.query_box(lo, hi)
        exp = np.array(
            [
                i
                for i, p in enumerate(live)
                if p is not None and lo[0] <= p[0] <= hi[0] and lo[1] <= p[1] <= hi[1]
            ],
            dtype=np.int64,
        )
        assert np.array_equal(got, exp)


def test_btree_degeneracies_and_validation() -> None:
    empty = BTree(order=8)
    assert len(empty) == 0 and empty.n_nodes == 0 and empty.height == 0
    assert (1.0 in empty) is False
    assert (math.nan in empty) is False
    assert empty.rank(0.0) == 0
    assert empty.predecessor(0.0) is None
    assert empty.successor(0.0) is None
    assert empty.remove(0.0) is False
    empty.verify_invariants()

    bt = BTree([1.0, 1.0, 2.0], order=4)
    assert bt.remove(1.0) is True
    assert len(bt) == 2

    invalid_calls = (
        lambda: BTree(order=3),
        lambda: BTree(values=[0, 1]),
        lambda: BTree([1.0, 2.0], [0]),
        lambda: bt.select(10),
        lambda: bt.range_scan(5.0, 1.0),
        lambda: morton_encode(np.zeros((2, 4), dtype=np.uint32)),
        lambda: morton_decode([0], dim=4),
        lambda: hilbert_encode(np.array([[16, 0]], dtype=np.uint32), bits=4),
        lambda: SpatialBTree(np.zeros((2, 3))),
        lambda: SpatialBTree(np.zeros((2, 2)), bounds=(1.0, 0.0, 0.0, 1.0)),
    )
    for fn in invalid_calls:
        with pytest.raises((ValueError, IndexError)):
            fn()
