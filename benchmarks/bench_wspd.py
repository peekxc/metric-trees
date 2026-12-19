"""Benchmark SplitTree (worst-case O(d n log n)) and WSPD geometric algorithms."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from spatial_trees import (
    KdTree,
    SplitTree,
    Wspd,
    approx_diameter,
    approx_mst,
    closest_pair,
    k_closest_pairs,
    mst,
    prim_mst,
    t_spanner,
)


def _median_ms(fn: Callable[[], object], reps: int = 3) -> float:
    fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(ts))


def _clustered(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    c = rng.uniform(-10.0, 10.0, size=(12, d))
    return np.ascontiguousarray(c[rng.integers(0, 12, size=n)] + rng.normal(0.0, 0.8, size=(n, d)))


def main() -> None:
    rng = np.random.default_rng(42)

    print("=== W1. SplitTree Build: Clustered vs Adversarial Exponential (x_i = 2^-i) ===")
    for n in (1_000, 4_000, 16_000):
        pts = _clustered(rng, n, 2)
        adv = np.column_stack([2.0 ** (-np.arange(n, dtype=np.float64)), np.zeros(n)])
        t_st = _median_ms(lambda p=pts: SplitTree(p))
        t_kd = _median_ms(lambda p=pts: KdTree(p))
        t_adv = _median_ms(lambda p=adv: SplitTree(p))
        print(
            f"n={n:5d} | SplitTree={t_st:5.2f} ms | "
            f"KdTree={t_kd:5.2f} ms | adv 2^-i={t_adv:5.2f} ms"
        )

    print("\n=== W2. WSPD Applications (2D clustered, n=2000, validated against oracles) ===")
    pts = _clustered(rng, 2_000, 2)
    st = SplitTree(pts)
    w = Wspd(st, s=2.5)
    dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    np.fill_diagonal(dmat, np.inf)
    true_cp = float(np.min(dmat))
    np.fill_diagonal(dmat, 0.0)
    true_diam = float(np.max(dmat))
    true_mst = prim_mst(pts).total_weight

    cp = closest_pair(w)
    assert cp is not None and abs(cp[2] - true_cp) <= 1e-11
    diam = approx_diameter(st, eps=0.05)
    assert 0.95 * true_diam - 1e-10 <= diam.distance <= true_diam + 1e-10
    mst_app = approx_mst(st, eps=0.1)
    assert true_mst - 1e-10 <= mst_app.total_weight <= 1.1 * true_mst + 1e-10
    mst_bcp = w.mst(method="bcp")
    assert abs(mst_bcp.total_weight - true_mst) <= 1e-10
    mst_dt = mst(st)
    assert abs(mst_dt.total_weight - true_mst) <= 1e-10

    t_w = _median_ms(lambda: Wspd(st, s=2.5))
    t_cp = _median_ms(lambda: w.closest_pair())
    t_kcp = _median_ms(lambda: k_closest_pairs(w, 25))
    t_sp = _median_ms(lambda: t_spanner(st, t=2.0))
    t_dm = _median_ms(lambda: approx_diameter(st, eps=0.05))
    t_amst = _median_ms(lambda: approx_mst(st, eps=0.1))
    t_bcp = _median_ms(lambda: w.mst(method="bcp"))
    t_dt = _median_ms(lambda: mst(st))
    print(f"Wspd(s=2.5):          {t_w:6.2f} ms (pairs={w.n_pairs})")
    print(f"closest_pair:         {t_cp:6.2f} ms (exact={cp[2]:.6f})")
    print(f"k_closest_pairs(25):  {t_kcp:6.2f} ms")
    print(f"t_spanner(t=2.0):     {t_sp:6.2f} ms")
    diam_err = 100.0 * (1.0 - diam.distance / true_diam)
    print(f"approx_diameter(5%):  {t_dm:6.2f} ms (err={diam_err:.3f}%)")
    print(
        f"approx_mst(10%):     {t_amst:6.2f} ms "
        f"(err={100 * (mst_app.total_weight / true_mst - 1):.3f}%)"
    )
    print(f"wspd.mst(bcp):       {t_bcp:6.2f} ms (exact)")
    print(f"mst(SplitTree DTB):  {t_dt:6.2f} ms (exact)")


if __name__ == "__main__":
    main()
