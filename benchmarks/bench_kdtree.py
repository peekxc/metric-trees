"""End-to-end KdTree benchmark script compatible with hyperfine and memray profiling.

Run directly with:
    python benchmarks/bench_kdtree.py --n 10000 --d 3 --k 10
Or profile with hyperfine / memray:
    hyperfine 'python benchmarks/bench_kdtree.py --mode mt --n 20000 --d 3'
    memray run benchmarks/bench_kdtree.py --mode mt --n 20000 --d 3
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from spatial_trees import KdTree


def _time_ms(fn) -> float:
    t0 = time.perf_counter()
    fn()
    return (time.perf_counter() - t0) * 1e3


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark spatial_trees.KdTree")
    parser.add_argument("--n", type=int, default=10_000, help="Number of reference points")
    parser.add_argument("--m", type=int, default=512, help="Number of query points")
    parser.add_argument("--d", type=int, default=3, help="Ambient dimension")
    parser.add_argument("--k", type=int, default=10, help="Number of nearest neighbors")
    parser.add_argument("--radius", type=float, default=0.15, help="Radius search ball")
    parser.add_argument(
        "--mode",
        choices=("all", "mt", "scipy", "numpy"),
        default="all",
        help="Backend to run (use single mode for hyperfine/memray)",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    refs = rng.uniform(-1.0, 1.0, size=(args.n, args.d))
    queries = rng.uniform(-1.0, 1.0, size=(args.m, args.d))

    if args.mode in ("all", "mt"):
        tree_box: list[KdTree] = []
        t_build = _time_ms(lambda: tree_box.append(KdTree(refs, leaf_size=16)))
        tree = tree_box[0]
        t_knn = _time_ms(lambda: tree.query_knn(queries, k=args.k))
        t_rad = _time_ms(lambda: tree.query_radius(queries, radius=args.radius))
        print(
            f"spatial_trees.KdTree (n={args.n}, m={args.m}, d={args.d}): "
            f"build={t_build:.2f}ms  knn(k={args.k})={t_knn:.2f}ms  "
            f"radius(r={args.radius})={t_rad:.2f}ms"
        )

    if args.mode in ("all", "scipy"):
        try:
            from scipy.spatial import cKDTree  # type: ignore[import-not-found]
        except ImportError:
            if args.mode == "scipy":
                raise SystemExit("scipy is not installed in the current environment") from None
        else:
            sp_box: list[object] = []
            t_build = _time_ms(lambda: sp_box.append(cKDTree(refs, leafsize=16)))
            sp_tree = sp_box[0]
            t_knn = _time_ms(lambda: sp_tree.query(queries, k=args.k))  # type: ignore[attr-defined]
            t_rad = _time_ms(lambda: sp_tree.query_ball_point(queries, r=args.radius))  # type: ignore[attr-defined]
            print(
                f"scipy.cKDTree       (n={args.n}, m={args.m}, d={args.d}): "
                f"build={t_build:.2f}ms  knn(k={args.k})={t_knn:.2f}ms  "
                f"radius(r={args.radius})={t_rad:.2f}ms"
            )

    if args.mode in ("all", "numpy") and args.n * args.m <= 10_000_000:

        def _naive() -> None:
            d2 = np.sum((queries[:, None, :] - refs[None, :, :]) ** 2, axis=2)
            np.argpartition(d2, args.k, axis=1)[:, : args.k]

        t_knn = _time_ms(_naive)
        print(f"numpy brute-force   (n={args.n}, m={args.m}, d={args.d}): knn={t_knn:.2f}ms")


if __name__ == "__main__":
    main()
