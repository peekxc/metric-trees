"""Cross-library Python CPU benchmark with mandatory exactness validation.

Run in an isolated environment without adding runtime dependencies to `pyproject.toml`:

    uv run --no-project --with-editable . --with scipy --with pykdtree \\
        --with scikit-learn --with pykeops --with intervaltree \\
        --with sortedcontainers --with fast-hdbscan python benchmarks/bench_ecosystem.py
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable

import keopscore
import numpy as np
from intervaltree import IntervalTree as PyIntervalTree
from pykdtree.kdtree import KDTree as PyKDTree
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform
from sklearn.neighbors import BallTree as SkBallTree
from sklearn.neighbors import KDTree as SkKDTree
from sortedcontainers import SortedList

from spatial_trees import (
    BTree,
    CoverTree,
    Gaussian,
    GreedyTree,
    IntervalTree,
    InverseSquare,
    KdTree,
    Laplace,
    Matern32,
    MutualReachability,
    QuadTree,
    ScalarCauchy,
    mst,
    prim_mst,
)

# Disable OpenMP on Apple Clang where PyKeOps omits `-lomp` by default.
keopscore.config.cpp_flags = keopscore.config.get_cpp_flags().replace("-Xpreprocessor -fopenmp", "")
from pykeops.numpy import LazyTensor  # noqa: E402


def _median_ms(fn: Callable[[], object], reps: int = 3) -> float:
    fn()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def _clustered(rng: np.random.Generator, n: int, d: int, centers: int = 12) -> np.ndarray:
    means = rng.uniform(-10.0, 10.0, size=(centers, d))
    labels = rng.integers(0, centers, size=n)
    return np.ascontiguousarray(means[labels] + rng.normal(0.0, 0.8, size=(n, d)), dtype=np.float64)


def _torus(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    u = rng.uniform(0.0, 2.0 * math.pi, size=n)
    v = rng.uniform(0.0, 2.0 * math.pi, size=n)
    low = np.column_stack([(3.0 + np.cos(v)) * np.cos(u), (3.0 + np.cos(v)) * np.sin(u), np.sin(v)])
    q, _ = np.linalg.qr(rng.normal(size=(d, 3)))
    return np.ascontiguousarray(low @ q.T, dtype=np.float64)


def _rel_l2(approx: np.ndarray, exact: np.ndarray) -> float:
    return float(np.linalg.norm(approx - exact) / np.linalg.norm(exact))


def bench_proximity() -> None:
    print("=== E1. Proximity Search Ecosystem (n=10000, m=512, k=10, clustered) ===")
    rng = np.random.default_rng(1)
    for d in (2, 3, 8, 16):
        pts = _clustered(rng, 10_000, d)
        qs = _clustered(rng, 512, d)

        st_kd = KdTree(pts, leaf_size=16, layout="veb")
        sp_kd = cKDTree(pts, leafsize=16)
        pk_kd = PyKDTree(pts, leafsize=16)
        sk_kd = SkKDTree(pts, leaf_size=16)
        sk_bt = SkBallTree(pts, leaf_size=16)

        def _keops_knn(p: np.ndarray = pts, q: np.ndarray = qs) -> np.ndarray:
            qi = LazyTensor(q[:, None, :])
            pj = LazyTensor(p[None, :, :])
            return ((qi - pj) ** 2).sum(-1).argKmin(10, dim=1)

        # Validate exact neighbor agreement across all six implementations.
        r_st = st_kd.query_knn(qs, k=10)
        sp_d, sp_i = sp_kd.query(qs, k=10)
        pk_d, pk_i = pk_kd.query(qs, k=10)
        sk_d, sk_i = sk_kd.query(qs, k=10)
        sb_d, sb_i = sk_bt.query(qs, k=10)
        ke_i = _keops_knn()
        assert np.array_equal(r_st.indices, sp_i)
        assert np.array_equal(r_st.indices, pk_i)
        assert np.array_equal(r_st.indices, sk_i)
        assert np.array_equal(r_st.indices, sb_i)
        assert np.array_equal(r_st.indices, ke_i)
        assert np.allclose(r_st.distances, sp_d, atol=1e-11)
        assert np.allclose(r_st.distances, pk_d, atol=1e-11)
        assert np.allclose(r_st.distances, sk_d, atol=1e-11)
        assert np.allclose(r_st.distances, sb_d, atol=1e-11)

        st_q = _median_ms(lambda t=st_kd, q=qs: t.query_knn(q, k=10))
        sp_q = _median_ms(lambda t=sp_kd, q=qs: t.query(q, k=10))
        pk_q = _median_ms(lambda t=pk_kd, q=qs: t.query(q, k=10))
        sk_kd_q = _median_ms(lambda t=sk_kd, q=qs: t.query(q, k=10))
        sk_bt_q = _median_ms(lambda t=sk_bt, q=qs: t.query(q, k=10))
        keops_q = _median_ms(_keops_knn, reps=2)
        print(
            f"d={d:2d} | spatial_trees={st_q:6.2f} | scipy={sp_q:6.2f} | pykdtree={pk_q:5.2f} | "
            f"sk_kd={sk_kd_q:6.2f} | sk_ball={sk_bt_q:6.2f} | pykeops={keops_q:6.2f} [OK]"
        )

    print("\n=== E2. Embedded 2D Torus (n=4000, m=256, k=10) ===")
    for d in (40, 100):
        pts = _torus(rng, 4_000, d)
        qs = _torus(rng, 256, d)
        st_gt = GreedyTree(pts)
        st_ct = CoverTree(pts)
        sp_kd = cKDTree(pts, leafsize=16)
        pk_kd = PyKDTree(pts, leafsize=16)
        sk_bt = SkBallTree(pts, leaf_size=16)

        def _keops_knn(p: np.ndarray = pts, q: np.ndarray = qs) -> np.ndarray:
            qi = LazyTensor(q[:, None, :])
            pj = LazyTensor(p[None, :, :])
            return ((qi - pj) ** 2).sum(-1).argKmin(10, dim=1)

        r_gt = st_gt.query_knn(qs, k=10)
        r_ct = st_ct.query_knn(qs, k=10)
        sp_d, sp_i = sp_kd.query(qs, k=10)
        _, pk_i = pk_kd.query(qs, k=10)
        _, sb_i = sk_bt.query(qs, k=10)
        ke_i = _keops_knn()
        assert np.array_equal(r_gt.indices, sp_i)
        assert np.array_equal(r_ct.indices, sp_i)
        assert np.array_equal(r_gt.indices, pk_i)
        assert np.array_equal(r_gt.indices, sb_i)
        assert np.array_equal(r_gt.indices, ke_i)
        assert np.allclose(r_gt.distances, sp_d, atol=1e-11)

        gt_q = _median_ms(lambda t=st_gt, q=qs: t.query_knn(q, k=10))
        ct_q = _median_ms(lambda t=st_ct, q=qs: t.query_knn(q, k=10))
        sp_q = _median_ms(lambda t=sp_kd, q=qs: t.query(q, k=10))
        pk_q = _median_ms(lambda t=pk_kd, q=qs: t.query(q, k=10))
        sk_bt_q = _median_ms(lambda t=sk_bt, q=qs: t.query(q, k=10))
        keops_q = _median_ms(_keops_knn, reps=2)
        print(
            f"d={d:3d} | greedy={gt_q:5.2f} | cover={ct_q:5.2f} | scipy={sp_q:5.2f} | "
            f"pykdtree={pk_q:5.2f} | sk_ball={sk_bt_q:5.2f} | pykeops={keops_q:6.2f} [OK]"
        )

    print("\n=== E3. Non-Lp Metrics vs scikit-learn BallTree (n=4000, m=256, k=10) ===")
    geo_p = np.column_stack([rng.uniform(-1.5, 1.5, 4000), rng.uniform(-3.1, 3.1, 4000)])
    geo_q = np.column_stack([rng.uniform(-1.5, 1.5, 256), rng.uniform(-3.1, 3.1, 256)])
    can_p = rng.uniform(-5.0, 5.0, size=(4000, 4))
    can_q = rng.uniform(-5.0, 5.0, size=(256, 4))
    for name, p, q in (("haversine", geo_p, geo_q), ("canberra", can_p, can_q)):
        ct = CoverTree(p, metric=name)
        gt = GreedyTree(p, metric=name)
        sk = SkBallTree(p, metric=name, leaf_size=16)
        r_ct = ct.query_knn(q, k=10)
        r_gt = gt.query_knn(q, k=10)
        sk_d, sk_i = sk.query(q, k=10)
        assert np.array_equal(r_ct.indices, sk_i)
        assert np.array_equal(r_gt.indices, sk_i)
        assert np.allclose(r_ct.distances, sk_d, atol=1e-11)
        t_ct = _median_ms(lambda t=ct, qq=q: t.query_knn(qq, k=10))
        t_gt = _median_ms(lambda t=gt, qq=q: t.query_knn(qq, k=10))
        t_sk = _median_ms(lambda t=sk, qq=q: t.query(qq, k=10))
        print(
            f"{name:10s} | cover={t_ct:5.2f} | greedy={t_gt:5.2f} | sklearn_ball={t_sk:5.2f} [OK]"
        )


def bench_kernels() -> None:
    print("\n=== E4. 2D Kernel Sums vs PyKeOps CPU (weighted, exclude_self=False, θ=0.5) ===")
    rng = np.random.default_rng(2)
    sigma = 1.5
    c3 = math.sqrt(3.0) / sigma

    # Part A: Scaling on Gaussian & InverseSquare across n = 1k..10k.
    for n in (1_000, 2_000, 5_000, 10_000):
        pts = _clustered(rng, n, 2)
        w = rng.uniform(0.5, 1.5, size=n)
        w_col = np.ascontiguousarray(w[:, None])
        qt = QuadTree(pts, weights=w, leaf_size=8)

        def _keops_gauss(p: np.ndarray = pts, b: np.ndarray = w_col) -> np.ndarray:
            xi = LazyTensor(p[:, None, :])
            xj = LazyTensor(p[None, :, :])
            bj = LazyTensor(b[None, :, :])
            return ((-((xi - xj) ** 2).sum(-1) / (2.0 * sigma * sigma)).exp() * bj).sum(1)

        def _keops_invsq(p: np.ndarray = pts, b: np.ndarray = w_col) -> np.ndarray:
            xi = LazyTensor(p[:, None, :])
            xj = LazyTensor(p[None, :, :])
            bj = LazyTensor(b[None, :, :])
            d = xi - xj
            r2 = (d**2).sum(-1) + 1e-4
            return (d * bj / (r2 * r2.sqrt())).sum(1)

        g0_res = qt.barnes_hut(kernel=Gaussian(sigma), order=0, theta=0.5, exclude_self=False)
        g2_res = qt.barnes_hut(kernel=Gaussian(sigma), order=2, theta=0.5, exclude_self=False)
        i2_res = qt.barnes_hut(kernel=InverseSquare(1e-2), order=2, theta=0.5, exclude_self=False)
        kg_ref = _keops_gauss().ravel()
        ki_ref = _keops_invsq()
        err_g2 = _rel_l2(g2_res.values, kg_ref)
        err_i2 = _rel_l2(i2_res.values, ki_ref)
        assert err_g2 < 5e-3 and err_i2 < 5e-3
        assert err_g2 < _rel_l2(g0_res.values, kg_ref)

        reps = 3 if n <= 5_000 else 2
        t_g0 = _median_ms(
            lambda t=qt: t.barnes_hut(
                kernel=Gaussian(sigma), order=0, theta=0.5, exclude_self=False
            ),
            reps=reps,
        )
        t_g2 = _median_ms(
            lambda t=qt: t.barnes_hut(
                kernel=Gaussian(sigma), order=2, theta=0.5, exclude_self=False
            ),
            reps=reps,
        )
        t_i2 = _median_ms(
            lambda t=qt: t.barnes_hut(
                kernel=InverseSquare(1e-2), order=2, theta=0.5, exclude_self=False
            ),
            reps=reps,
        )
        t_kg = _median_ms(_keops_gauss, reps=max(1, reps - 1))
        t_ki = _median_ms(_keops_invsq, reps=max(1, reps - 1))
        print(
            f"n={n:5d} | gauss bh0={t_g0:5.2f} bh2={t_g2:5.2f} (err={err_g2:.1e}) "
            f"pykeops={t_kg:6.2f} | invsq bh2={t_i2:5.2f} (err={err_i2:.1e}) pykeops={t_ki:6.2f}"
        )

    # Part B: All four kernox scalar kernels (n=5000, weighted, distinct targets m=5000).
    print("\n=== E4b. Kernox Scalar Kernels (n=5000 sources -> m=5000 targets, θ=0.5) ===")
    src = _clustered(rng, 5_000, 2)
    tgt = _clustered(rng, 5_000, 2)
    w = rng.uniform(0.5, 1.5, size=5_000)
    w_col = np.ascontiguousarray(w[:, None])
    qt = QuadTree(src, weights=w, leaf_size=8)

    def _k_gauss() -> np.ndarray:
        xi, yj, bj = (
            LazyTensor(tgt[:, None, :]),
            LazyTensor(src[None, :, :]),
            LazyTensor(w_col[None, :, :]),
        )
        return ((-((xi - yj) ** 2).sum(-1) / (2.0 * sigma * sigma)).exp() * bj).sum(1)

    def _k_laplace() -> np.ndarray:
        xi, yj, bj = (
            LazyTensor(tgt[:, None, :]),
            LazyTensor(src[None, :, :]),
            LazyTensor(w_col[None, :, :]),
        )
        r = (((xi - yj) ** 2).sum(-1) + 1e-24).sqrt()
        return ((-r / sigma).exp() * bj).sum(1)

    def _k_cauchy() -> np.ndarray:
        xi, yj, bj = (
            LazyTensor(tgt[:, None, :]),
            LazyTensor(src[None, :, :]),
            LazyTensor(w_col[None, :, :]),
        )
        r2 = ((xi - yj) ** 2).sum(-1)
        return (bj / (1.0 + r2 / (sigma * sigma))).sum(1)

    def _k_matern32() -> np.ndarray:
        xi, yj, bj = (
            LazyTensor(tgt[:, None, :]),
            LazyTensor(src[None, :, :]),
            LazyTensor(w_col[None, :, :]),
        )
        s = c3 * (((xi - yj) ** 2).sum(-1) + 1e-24).sqrt()
        return ((1.0 + s) * (-s).exp() * bj).sum(1)

    specs = (
        ("Gaussian", Gaussian(sigma), _k_gauss),
        ("Laplace", Laplace(sigma), _k_laplace),
        ("ScalarCauchy", ScalarCauchy(sigma), _k_cauchy),
        ("Matern32", Matern32(sigma), _k_matern32),
    )
    for label, ker, keops_fn in specs:
        ref = keops_fn().ravel()
        r0 = qt.barnes_hut(targets=tgt, kernel=ker, order=0, theta=0.5)
        r2 = qt.barnes_hut(targets=tgt, kernel=ker, order=2, theta=0.5)
        e0 = _rel_l2(r0.values, ref)
        e2 = _rel_l2(r2.values, ref)
        assert e2 < e0 and e2 < 5e-3
        t0 = _median_ms(lambda k=ker: qt.barnes_hut(targets=tgt, kernel=k, order=0, theta=0.5))
        t2 = _median_ms(lambda k=ker: qt.barnes_hut(targets=tgt, kernel=k, order=2, theta=0.5))
        tk = _median_ms(keops_fn, reps=2)
        print(
            f"{label:13s} | bh0={t0:5.2f} (err={e0:.1e}) | bh2={t2:5.2f} (err={e2:.1e}) | "
            f"pykeops={tk:6.2f} | speedup={tk / t2:4.1f}x"
        )


def bench_ordered() -> None:
    print("\n=== E5. Ordered & Interval Trees vs PyPI intervaltree & sortedcontainers (q=1000) ===")
    rng = np.random.default_rng(3)
    q = 1_000
    for n in (5_000, 20_000, 100_000):
        lo = rng.uniform(0.0, 100.0, size=n)
        hi = lo + rng.uniform(0.1, 2.0, size=n)
        ivs = np.column_stack((lo, hi))
        probes = rng.uniform(0.0, 102.0, size=q)

        st_iv_b = _median_ms(lambda iv=ivs: IntervalTree(iv), reps=2)
        st_iv = IntervalTree(ivs)
        py_iv_b = _median_ms(
            lambda a=lo, b=hi: PyIntervalTree.from_tuples(
                [(float(x), float(y), i) for i, (x, y) in enumerate(zip(a, b, strict=True))]
            ),
            reps=1,
        )
        py_iv = PyIntervalTree.from_tuples(
            [(float(x), float(y), i) for i, (x, y) in enumerate(zip(lo, hi, strict=True))]
        )

        # Validate exact stabbing hit sets on first 50 probes.
        indptr, hits = st_iv.stab(probes[:50])
        for j in range(50):
            s_st = set(hits[indptr[j] : indptr[j + 1]].tolist())
            s_py = {iv.data for iv in py_iv[float(probes[j])]}
            assert s_st == s_py

        st_iv_q = _median_ms(lambda t=st_iv, p=probes: t.stab(p))
        py_iv_q = _median_ms(lambda t=py_iv, p=probes: [t[float(x)] for x in p], reps=2)

        keys = rng.uniform(0.0, 100.0, size=n)
        r_lo = rng.uniform(0.0, 95.0, size=q)
        r_hi = r_lo + rng.uniform(0.2, 2.0, size=q)
        st_bt = BTree(keys, order=32)
        sl = SortedList(keys.tolist())

        # Validate exact range scan keys on first 50 windows.
        b_ptr, b_keys, _ = st_bt.range_scan(r_lo[:50], r_hi[:50])
        for j in range(50):
            got = b_keys[b_ptr[j] : b_ptr[j + 1]].tolist()
            exp = list(sl.irange(float(r_lo[j]), float(r_hi[j])))
            assert got == exp

        st_bt_q = _median_ms(lambda t=st_bt, a=r_lo, b=r_hi: t.range_scan(a, b))
        sl_q = _median_ms(
            lambda s=sl, a=r_lo, b=r_hi: [
                list(s.irange(float(x), float(y))) for x, y in zip(a, b, strict=True)
            ],
            reps=2,
        )
        print(
            f"n={n:6d} | iv_build st={st_iv_b:5.2f} py={py_iv_b:7.2f} | "
            f"iv_stab st={st_iv_q:5.2f} py={py_iv_q:6.2f} | "
            f"bt_scan st={st_bt_q:5.2f} sortedlist={sl_q:6.2f} [OK]"
        )


def bench_mst() -> None:
    print("\n=== E6. Metric Spanning Trees (n=2000, validated against Prim & SciPy) ===")
    rng = np.random.default_rng(42)
    n = 2_000
    pts_2d = _clustered(rng, n, 2)
    geo = np.column_stack([rng.uniform(-1.4, 1.4, n), rng.uniform(-3.0, 3.0, n)])
    sphere = rng.normal(size=(n, 6))
    sphere /= np.linalg.norm(sphere, axis=1, keepdims=True)
    simp = rng.dirichlet(np.ones(6), size=n)
    can = _clustered(rng, n, 4)

    metric_cases: tuple[tuple[str, str, np.ndarray, bool, str | None], ...] = (
        ("manhattan", "R^2", pts_2d, True, "cityblock"),
        ("chebyshev", "R^2", pts_2d, True, "chebyshev"),
        ("haversine", "S^2", geo, False, None),
        ("cosine", "S^5", sphere, False, None),
        ("hellinger", "Delta^5", simp, False, None),
        ("canberra", "R^4", can, False, "canberra"),
    )
    for metric, dom, data, has_kd, sp_metric in metric_cases:
        res_ct = mst(data, metric=metric, tree="covertree")
        res_gt = mst(data, metric=metric, tree="greedytree")
        res_pr = prim_mst(data, metric=metric)
        assert abs(res_ct.total_weight - res_pr.total_weight) <= 1e-8
        assert abs(res_gt.total_weight - res_pr.total_weight) <= 1e-8

        t_ct = _median_ms(lambda d=data, m=metric: mst(d, metric=m, tree="covertree"))
        t_gt = _median_ms(lambda d=data, m=metric: mst(d, metric=m, tree="greedytree"))
        t_pr = _median_ms(lambda d=data, m=metric: prim_mst(d, metric=m))
        if has_kd:
            res_kd = mst(data, metric=metric, tree="kdtree")
            assert abs(res_kd.total_weight - res_pr.total_weight) <= 1e-8
            t_kd = _median_ms(lambda d=data, m=metric: mst(d, metric=m, tree="kdtree"))
            kd_str = f"{t_kd:6.2f}"
        else:
            kd_str = "   —  "
        if sp_metric is not None:
            dmat = squareform(pdist(data, metric=sp_metric))
            sp_w = float(minimum_spanning_tree(dmat).sum())
            assert abs(sp_w - res_pr.total_weight) <= 1e-8
            t_sp = _median_ms(
                lambda d=data, sm=sp_metric: minimum_spanning_tree(squareform(pdist(d, metric=sm))),
                reps=2,
            )
            sp_str = f"{t_sp:6.2f}"
        else:
            sp_str = "   —  "
        print(
            f"{metric:10s} ({dom:7s}) | kd={kd_str} | cover={t_ct:6.2f} | "
            f"greedy={t_gt:6.2f} | prim={t_pr:6.2f} | scipy={sp_str} [OK]"
        )

    try:
        import fast_hdbscan.hdbscan as fh
        import numba
    except ImportError:
        print("\n=== E7. Mutual-Reachability MST (install `fast-hdbscan` to run) ===")
        return

    # Note: fast_hdbscan(min_samples=5) uses the 5th non-self neighbor (= 6th inclusive neighbor),
    # which matches spatial_trees MutualReachability(k=6).
    default_threads = int(numba.get_num_threads())
    print(f"\n=== E7. Mutual-Reachability MST (k=6 <-> min_samples=5, {default_threads}T) ===")
    for d in (2, 8):
        for n_pts in (1_000, 3_000, 8_000):
            pts = _clustered(rng, n_pts, d)
            st_res = mst(pts, metric=MutualReachability(k=6), tree="kdtree")
            fh_edges, _, _ = fh.compute_minimum_spanning_tree(pts, min_samples=5)
            rel_diff = abs(st_res.total_weight - float(fh_edges[:, 2].sum())) / st_res.total_weight
            assert rel_diff < 1e-4, f"MR-MST mismatch: rel_diff={rel_diff}"

            t_st = _median_ms(lambda p=pts: mst(p, metric=MutualReachability(k=6), tree="kdtree"))
            numba.set_num_threads(1)
            t_f1 = _median_ms(lambda p=pts: fh.compute_minimum_spanning_tree(p, min_samples=5))
            numba.set_num_threads(default_threads)
            t_fm = _median_ms(lambda p=pts: fh.compute_minimum_spanning_tree(p, min_samples=5))
            print(
                f"d={d} n={n_pts:5d} | spatial_trees(1T, f64)={t_st:6.2f} | "
                f"fast_hdbscan(1T, f32)={t_f1:6.2f} | "
                f"fast_hdbscan({default_threads}T, f32)={t_fm:6.2f} (rel_diff={rel_diff:.1e}) [OK]"
            )


if __name__ == "__main__":
    bench_proximity()
    bench_kernels()
    bench_ordered()
    bench_mst()
