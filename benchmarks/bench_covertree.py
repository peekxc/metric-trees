"""Benchmark CoverTree vs. KdTree and SciPy cKDTree on a 2D manifold in high ambient dimension."""

from __future__ import annotations

import argparse
import time

import numpy as np

from spatial_trees import CoverTree, KdTree


def _time_ms(fn) -> float:
    t0 = time.perf_counter()
    fn()
    return (time.perf_counter() - t0) * 1e3


def _manifold_points(rng: np.random.Generator, n: int, ambient_d: int) -> np.ndarray:
    t = rng.uniform(0.0, 6.0 * np.pi, size=(n, 1))
    s = rng.uniform(-1.0, 1.0, size=(n, 1))
    phases = np.arange(ambient_d, dtype=np.float64)[None, :] * 0.37
    return np.ascontiguousarray(np.sin(t + phases) + 0.5 * s * np.cos(t + phases))


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark CoverTree on high-d manifold data")
    parser.add_argument("--n", type=int, default=4_000, help="Number of reference points")
    parser.add_argument("--m", type=int, default=256, help="Number of query points")
    parser.add_argument("--d", type=int, default=40, help="Ambient dimension")
    parser.add_argument("--k", type=int, default=10, help="Number of nearest neighbors")
    args = parser.parse_args()

    rng = np.random.default_rng(13)
    refs = _manifold_points(rng, args.n, args.d)
    queries = _manifold_points(rng, args.m, args.d)

    ct_box: list[CoverTree] = []
    t_ct_build = _time_ms(lambda: ct_box.append(CoverTree(refs, metric="euclidean", base=1.3)))
    t_ct_knn = _time_ms(lambda: ct_box[0].query_knn(queries, k=args.k))

    kd_box: list[KdTree] = []
    t_kd_build = _time_ms(lambda: kd_box.append(KdTree(refs, metric="euclidean", leaf_size=16)))
    t_kd_knn = _time_ms(lambda: kd_box[0].query_knn(queries, k=args.k))

    print(
        f"spatial_trees.CoverTree (n={args.n}, m={args.m}, d={args.d}): "
        f"build={t_ct_build:.2f}ms  knn(k={args.k})={t_ct_knn:.2f}ms"
    )
    print(
        f"spatial_trees.KdTree    (n={args.n}, m={args.m}, d={args.d}): "
        f"build={t_kd_build:.2f}ms  knn(k={args.k})={t_kd_knn:.2f}ms"
    )

    try:
        from scipy.spatial import cKDTree  # type: ignore[import-not-found]
    except ImportError:
        return
    sp_box: list[object] = []
    t_sp_build = _time_ms(lambda: sp_box.append(cKDTree(refs, leafsize=16)))
    t_sp_knn = _time_ms(lambda: sp_box[0].query(queries, k=args.k))  # type: ignore[attr-defined]
    print(
        f"scipy.cKDTree          (n={args.n}, m={args.m}, d={args.d}): "
        f"build={t_sp_build:.2f}ms  knn(k={args.k})={t_sp_knn:.2f}ms"
    )


if __name__ == "__main__":
    main()
