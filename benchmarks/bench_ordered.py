"""Benchmark SegmentTree, IntervalTree, and BTree against naive NumPy/Python baselines."""

from __future__ import annotations

import argparse
import bisect
import time

import numpy as np

from metric_trees import BTree, IntervalTree, SegmentTree


def _time_ms(fn) -> float:
    t0 = time.perf_counter()
    fn()
    return (time.perf_counter() - t0) * 1e3


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark SegmentTree, IntervalTree, and BTree")
    parser.add_argument("--n", type=int, default=20_000, help="Number of elements/intervals/keys")
    parser.add_argument("--q", type=int, default=1_000, help="Number of queries")
    args = parser.parse_args()

    rng = np.random.default_rng(5)
    vals = rng.normal(size=args.n)
    lo = rng.integers(0, args.n, size=args.q)
    hi = rng.integers(0, args.n, size=args.q)
    ranges = np.column_stack((np.minimum(lo, hi), np.maximum(lo, hi) + 1))

    seg = SegmentTree(vals, op="sum")
    t_seg = _time_ms(lambda: seg.query_batch(ranges))
    t_np = _time_ms(lambda: [float(np.sum(vals[a:b])) for a, b in ranges])
    print(
        f"SegmentTree sum batch (n={args.n}, q={args.q}): {t_seg:.2f}ms vs NumPy loop {t_np:.2f}ms"
    )

    a = rng.uniform(0.0, 1000.0, size=args.n)
    ivs = np.column_stack((a, a + rng.uniform(0.1, 2.0, size=args.n)))
    probes = rng.uniform(0.0, 1000.0, size=args.q)
    itree = IntervalTree(ivs)
    t_iv = _time_ms(lambda: itree.stab_batch(probes))
    t_iv_np = _time_ms(
        lambda: [np.flatnonzero((ivs[:, 0] <= x) & (x <= ivs[:, 1])) for x in probes]
    )
    print(
        f"IntervalTree stab batch (m={args.n}, q={args.q}): "
        f"{t_iv:.2f}ms vs NumPy scan {t_iv_np:.2f}ms"
    )

    keys = rng.uniform(0.0, 1000.0, size=args.n)
    bt = BTree(keys, order=16)
    r_lo = rng.uniform(0.0, 990.0, size=args.q)
    r_hi = r_lo + rng.uniform(1.0, 10.0, size=args.q)
    t_bt = _time_ms(lambda: bt.batch_range_scan(r_lo, r_hi))
    sorted_keys = np.sort(keys).tolist()
    t_bisect = _time_ms(
        lambda: [
            sorted_keys[bisect.bisect_left(sorted_keys, lo) : bisect.bisect_right(sorted_keys, hi)]
            for lo, hi in zip(r_lo.tolist(), r_hi.tolist(), strict=True)
        ]
    )
    print(
        f"BTree batch range scan (n={args.n}, q={args.q}): {t_bt:.2f}ms vs bisect {t_bisect:.2f}ms"
    )


if __name__ == "__main__":
    main()
