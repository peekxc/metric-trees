"""Expanded multi-dimensional benchmark suite for `spatial-trees` documentation."""

from __future__ import annotations

import bisect
import math
import time
from collections.abc import Callable

import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist, pdist, squareform

from spatial_trees import (
    BTree,
    Cauchy,
    CoverTree,
    Gaussian,
    GreedyTree,
    IntervalTree,
    InverseSquare,
    KdTree,
    Logarithmic,
    MutualReachability,
    QuadTree,
    SegmentTree,
    SpatialBTree,
    mst,
    prim_mst,
)


def _median_ms(fn: Callable[[], object], reps: int = 3) -> float:
    fn()  # warmup
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def _clustered_cloud(rng: np.random.Generator, n: int, d: int, centers: int = 12) -> np.ndarray:
    means = rng.uniform(-10.0, 10.0, size=(centers, d))
    labels = rng.integers(0, centers, size=n)
    return means[labels] + rng.normal(0.0, 0.8, size=(n, d))


def _embedded_manifold(rng: np.random.Generator, n: int, ambient_d: int) -> np.ndarray:
    """2D torus embedded isometrically into R^ambient_d via an orthogonal projection."""
    u = rng.uniform(0.0, 2.0 * math.pi, size=n)
    v = rng.uniform(0.0, 2.0 * math.pi, size=n)
    r_maj, r_min = 3.0, 1.0
    low = np.column_stack(
        [
            (r_maj + r_min * np.cos(v)) * np.cos(u),
            (r_maj + r_min * np.cos(v)) * np.sin(u),
            r_min * np.sin(v),
        ]
    )
    q, _ = np.linalg.qr(rng.normal(size=(ambient_d, 3)))
    return np.ascontiguousarray(low @ q.T, dtype=np.float64)


def run_proximity() -> None:
    print("\n=== 1A. Ambient Dimension Sweep (n=10000, m=512, k=10, clustered) ===")
    rng = np.random.default_rng(1)
    for d in (2, 3, 4, 8, 12, 16):
        pts = _clustered_cloud(rng, 10_000, d)
        qs = _clustered_cloud(rng, 512, d)
        kd_build = _median_ms(lambda p=pts: KdTree(p, leaf_size=16))
        kd = KdTree(pts, leaf_size=16)
        kd_q = _median_ms(lambda t=kd, q=qs: t.query_knn(q, k=10))
        kd_veb = KdTree(pts, leaf_size=16, layout="veb")
        kd_veb_q = _median_ms(lambda t=kd_veb, q=qs: t.query_knn(q, k=10))
        ct_build = _median_ms(lambda p=pts: CoverTree(p, base=1.3), reps=2)
        ct = CoverTree(pts, base=1.3)
        ct_q = _median_ms(lambda t=ct, q=qs: t.query_knn(q, k=10), reps=2)
        sp_build = _median_ms(lambda p=pts: cKDTree(p, leafsize=16))
        sp = cKDTree(pts, leafsize=16)
        sp_q = _median_ms(lambda t=sp, q=qs: t.query(q, k=10))
        bf_q = _median_ms(lambda p=pts, q=qs: np.argpartition(cdist(q, p), 10, axis=1)[:, :10], 2)
        print(
            f"d={d:2d} | kd_b={kd_build:5.2f} kd_q={kd_q:6.2f} veb_q={kd_veb_q:6.2f} | "
            f"ct_b={ct_build:6.2f} ct_q={ct_q:6.2f} | sp_b={sp_build:5.2f} sp_q={sp_q:6.2f} | "
            f"bf={bf_q:6.2f}"
        )

    print("\n=== 1B. Embedded 2D Torus in High Ambient Dimension (n=4000, m=256, k=10) ===")
    for d in (20, 40, 64, 100):
        pts = _embedded_manifold(rng, 4_000, d)
        qs = _embedded_manifold(rng, 256, d)
        ct_b = _median_ms(lambda p=pts: CoverTree(p, base=1.3), reps=2)
        ct = CoverTree(pts, base=1.3)
        ct_q = _median_ms(lambda t=ct, q=qs: t.query_knn(q, k=10))
        kd_b = _median_ms(lambda p=pts: KdTree(p, leaf_size=16), reps=2)
        kd = KdTree(pts, leaf_size=16)
        kd_q = _median_ms(lambda t=kd, q=qs: t.query_knn(q, k=10))
        gt_b = _median_ms(lambda p=pts: GreedyTree(p), reps=1)
        gt = GreedyTree(pts)
        gt_q = _median_ms(lambda t=gt, q=qs: t.query_knn(q, k=10))
        sp_b = _median_ms(lambda p=pts: cKDTree(p, leafsize=16))
        sp = cKDTree(pts, leafsize=16)
        sp_q = _median_ms(lambda t=sp, q=qs: t.query(q, k=10))
        bf_q = _median_ms(lambda p=pts, q=qs: np.argpartition(cdist(q, p), 10, axis=1)[:, :10], 2)
        print(
            f"d={d:3d} | ct_b={ct_b:5.2f} ct_q={ct_q:5.2f} | kd_b={kd_b:6.2f} kd_q={kd_q:5.2f} | "
            f"gt_b={gt_b:6.2f} gt_q={gt_q:5.2f} | sp_b={sp_b:5.2f} sp_q={sp_q:5.2f} | "
            f"bf={bf_q:5.2f}"
        )

    print("\n=== 1C. Non-Lp Metrics (n=4000, m=256, k=10) ===")
    geo_p = np.column_stack([rng.uniform(-1.5, 1.5, 4000), rng.uniform(-3.1, 3.1, 4000)])
    geo_q = np.column_stack([rng.uniform(-1.5, 1.5, 256), rng.uniform(-3.1, 3.1, 256)])
    cos_p = rng.normal(size=(4000, 16))
    cos_q = rng.normal(size=(256, 16))
    hist_p = rng.dirichlet(np.ones(10), size=4000)
    hist_q = rng.dirichlet(np.ones(10), size=256)
    for name, p, q in (
        ("haversine", geo_p, geo_q),
        ("cosine", cos_p, cos_q),
        ("jensen_shannon", hist_p, hist_q),
        ("hellinger", hist_p, hist_q),
    ):
        ct_b = _median_ms(lambda p=p, m=name: CoverTree(p, metric=m), reps=2)
        ct = CoverTree(p, metric=name)
        ct_q = _median_ms(lambda t=ct, q=q: t.query_knn(q, k=10), reps=2)
        gt = GreedyTree(p, metric=name)
        gt_q = _median_ms(lambda t=gt, q=q: t.query_knn(q, k=10), reps=2)
        print(f"{name:15s} | ct_b={ct_b:6.2f} ct_q={ct_q:6.2f} | gt_q={gt_q:6.2f}")

    print("\n=== 1D. KdTree Layout Compaction (q=2000, d=3, k=10, leaf=4) ===")
    for n in (8_000, 32_000, 64_000):
        pts = _clustered_cloud(rng, n, 3)
        qs = _clustered_cloud(rng, 2_000, 3)
        res = {}
        for lay in ("dfs", "bfs", "veb"):
            t = KdTree(pts, leaf_size=4, layout=lay)
            res[lay] = _median_ms(lambda t=t, q=qs: t.query_knn(q, k=10), reps=3)
        print(f"n={n:6d} | dfs={res['dfs']:5.2f} bfs={res['bfs']:5.2f} veb={res['veb']:5.2f}")


def run_mst() -> None:
    print("\n=== 2A. MST Scaling in 2D Clustered Data ===")
    rng = np.random.default_rng(2)
    for n in (1_000, 3_000, 8_000):
        pts = _clustered_cloud(rng, n, 2)
        t_dtb = _median_ms(lambda p=pts: mst(p), reps=2)
        res = mst(pts)
        pct = 100.0 * res.stats.base_cases / (n * n)
        t_mr = _median_ms(lambda p=pts: mst(p, metric=MutualReachability(k=5)), reps=2)
        t_prim = _median_ms(lambda p=pts: prim_mst(p), reps=2)
        if n <= 3_000:
            t_sp = _median_ms(lambda p=pts: minimum_spanning_tree(squareform(pdist(p))), reps=1)
        else:
            t_sp = float("nan")
        print(
            f"n={n:5d} | dtb={t_dtb:6.2f} ({pct:5.2f}% n^2, r={res.stats.rounds}) | "
            f"mreach={t_mr:6.2f} | prim={t_prim:6.2f} | scipy_dense={t_sp:7.2f}"
        )

    print("\n=== 2B. MST Dimensionality Sweep (n=2500, clustered) ===")
    for d in (2, 3, 4, 8, 12, 16):
        pts = _clustered_cloud(rng, 2_500, d)
        t_kd = _median_ms(lambda p=pts: mst(p, tree="kdtree"), reps=2)
        r_kd = mst(pts, tree="kdtree")
        t_ct = _median_ms(lambda p=pts: mst(p, tree="covertree"), reps=2)
        r_ct = mst(pts, tree="covertree")
        t_pr = _median_ms(lambda p=pts: prim_mst(p), reps=2)
        print(
            f"d={d:2d} | kd={t_kd:6.2f} ({100.0 * r_kd.stats.base_cases / 6.25e6:5.1f}%) | "
            f"ct={t_ct:6.2f} ({100.0 * r_ct.stats.base_cases / 6.25e6:5.1f}%) | prim={t_pr:5.2f}"
        )

    print("\n=== 2C. MST on Embedded 2D Torus (n=2500, ambient d=20, 40, 64) ===")
    for d in (20, 40, 64):
        pts = _embedded_manifold(rng, 2_500, d)
        t_kd = _median_ms(lambda p=pts: mst(p, tree="kdtree"), reps=2)
        t_ct = _median_ms(lambda p=pts: mst(p, tree="covertree"), reps=2)
        t_pr = _median_ms(lambda p=pts: prim_mst(p), reps=2)
        print(f"d={d:2d} | ct={t_ct:6.2f} | kd={t_kd:6.2f} | prim={t_pr:6.2f}")


def run_kernel_sums() -> None:
    print("\n=== 3A. Barnes-Hut Scaling (InverseSquare, theta=0.5) ===")
    rng = np.random.default_rng(3)
    for n in (1_000, 2_000, 5_000, 10_000):
        pts = _clustered_cloud(rng, n, 2)
        qt = QuadTree(pts, leaf_size=8)
        t0 = _median_ms(lambda t=qt: t.barnes_hut(kernel=InverseSquare(1e-2), order=0, theta=0.5))
        t2 = _median_ms(lambda t=qt: t.barnes_hut(kernel=InverseSquare(1e-2), order=2, theta=0.5))
        if n <= 5_000:
            td = _median_ms(
                lambda t=qt: t.barnes_hut(kernel=InverseSquare(1e-2), order=0, theta=0.0), reps=1
            )
        else:
            td = float("nan")
        print(f"n={n:5d} | direct={td:7.2f} | order0={t0:6.2f} | order2={t2:6.2f}")

    print("\n=== 3B. Accuracy vs Runtime (n=3000, InverseSquare) ===")
    pts = _clustered_cloud(rng, 3_000, 2)
    qt = QuadTree(pts, leaf_size=8)
    exact = qt.barnes_hut(kernel=InverseSquare(1e-2), order=0, theta=0.0).values
    norm_ex = float(np.linalg.norm(exact))
    for order in (0, 2):
        for theta in (0.3, 0.5, 0.8):
            t_ms = _median_ms(
                lambda o=order, th=theta: qt.barnes_hut(
                    kernel=InverseSquare(1e-2), order=o, theta=th
                )
            )
            res = qt.barnes_hut(kernel=InverseSquare(1e-2), order=order, theta=theta)
            err = float(np.linalg.norm(res.values - exact) / norm_ex)
            print(f"order={order} theta={theta:.1f} | {t_ms:5.2f} ms | rel_l2_err={err:.2e}")

    print("\n=== 3C. Kernel Comparison (n=3000, theta=0.5, order=2) ===")
    for name, kern in (
        ("InverseSquare", InverseSquare(1e-2)),
        ("Cauchy", Cauchy(1.0)),
        ("Gaussian", Gaussian(1.5)),
        ("Logarithmic", Logarithmic(1e-2)),
    ):
        ex = qt.barnes_hut(kernel=kern, order=0, theta=0.0).values
        t_dir = _median_ms(lambda k=kern: qt.barnes_hut(kernel=k, order=0, theta=0.0), reps=1)
        t_bh = _median_ms(lambda k=kern: qt.barnes_hut(kernel=k, order=2, theta=0.5))
        bh = qt.barnes_hut(kernel=kern, order=2, theta=0.5).values
        err = float(np.linalg.norm(bh - ex) / max(float(np.linalg.norm(ex)), 1e-12))
        print(f"{name:14s} | direct={t_dir:6.2f} | bh_o2={t_bh:5.2f} | rel_l2_err={err:.2e}")


def run_ordered() -> None:
    print("\n=== 4. Ordered 1D, Interval, & Spatial B-Tree Scaling (q=1000) ===")
    rng = np.random.default_rng(4)
    q = 1_000
    for n in (5_000, 20_000, 100_000):
        vals = rng.uniform(-10.0, 10.0, size=n)
        starts = rng.integers(0, n - 10, size=q)
        ends = np.minimum(n, starts + rng.integers(5, max(10, n // 5), size=q))
        ranges = np.column_stack((starts, ends))
        seg = SegmentTree(vals, op="sum")
        t_seg = _median_ms(lambda s=seg, r=ranges: s.query(r))
        t_np_seg = _median_ms(
            lambda v=vals, st=starts, en=ends: [
                float(v[a:b].sum()) for a, b in zip(st, en, strict=True)
            ]
        )

        lo = rng.uniform(0.0, 100.0, size=n)
        hi = lo + rng.uniform(0.1, 2.0, size=n)
        ivs = np.column_stack((lo, hi))
        probes = rng.uniform(0.0, 102.0, size=q)
        it = IntervalTree(ivs)
        t_iv = _median_ms(lambda t=it, p=probes: t.stab(p))
        t_np_iv = _median_ms(
            lambda lo_v=lo, hi_v=hi, p=probes: [
                np.flatnonzero((lo_v <= x) & (x <= hi_v)) for x in p
            ],
            reps=1,
        )

        keys = rng.uniform(0.0, 100.0, size=n)
        bt = BTree(keys, order=32)
        sk = np.sort(keys)
        r_lo = rng.uniform(0.0, 95.0, size=q)
        r_hi = r_lo + rng.uniform(0.2, 2.0, size=q)
        t_bt = _median_ms(lambda t=bt, a=r_lo, b=r_hi: t.range_scan(a, b))
        t_cnt = _median_ms(
            lambda t=bt, a=r_lo, b=r_hi: [
                t.count_range(float(x), float(y)) for x, y in zip(a, b, strict=True)
            ]
        )
        t_bi = _median_ms(
            lambda s=sk, a=r_lo, b=r_hi: [
                s[bisect.bisect_left(s, float(x)) : bisect.bisect_right(s, float(y))]
                for x, y in zip(a, b, strict=True)
            ]
        )

        pts2 = rng.uniform(0.0, 100.0, size=(n, 2))
        b_lo = rng.uniform(0.0, 85.0, size=(200, 2))
        b_hi = b_lo + rng.uniform(2.0, 10.0, size=(200, 2))
        sbt = SpatialBTree(pts2, bounds=(0.0, 0.0, 100.0, 100.0), order=32)
        kd2 = KdTree(pts2, leaf_size=16)
        qt2 = QuadTree(pts2, leaf_size=16)
        t_sbt = _median_ms(lambda t=sbt, a=b_lo, b=b_hi: t.query_box(a, b))
        t_kd2 = _median_ms(
            lambda t=kd2, a=b_lo, b=b_hi: [t.query_box(x, y) for x, y in zip(a, b, strict=True)]
        )
        t_qt2 = _median_ms(
            lambda t=qt2, a=b_lo, b=b_hi: [t.query_box(x, y) for x, y in zip(a, b, strict=True)]
        )
        t_np2 = _median_ms(
            lambda p=pts2, a=b_lo, b=b_hi: [
                np.flatnonzero(np.all((p >= x) & (p <= y), axis=1))
                for x, y in zip(a, b, strict=True)
            ],
            reps=1,
        )
        print(
            f"n={n:6d} | seg={t_seg:5.2f} (np={t_np_seg:6.2f}) | "
            f"iv={t_iv:5.2f} (np={t_np_iv:7.2f}) | "
            f"bt={t_bt:5.2f} cnt={t_cnt:4.2f} (bi={t_bi:5.2f}) | "
            f"sbt2={t_sbt:5.2f} kd2={t_kd2:5.2f} qt2={t_qt2:5.2f} (np={t_np2:6.2f})"
        )


if __name__ == "__main__":
    run_proximity()
    run_mst()
    run_kernel_sums()
    run_ordered()
