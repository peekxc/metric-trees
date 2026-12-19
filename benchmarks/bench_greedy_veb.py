"""Benchmark GreedyTree vs. CoverTree vs. KdTree and DFS/BFS/vEB compaction layouts."""

from __future__ import annotations

import argparse
import time

import numpy as np

from spatial_trees import CoverTree, GreedyTree, KdTree


def _time_ms(fn) -> float:
    t0 = time.perf_counter()
    fn()
    return (time.perf_counter() - t0) * 1e3


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark GreedyTree and vEB arena compaction")
    parser.add_argument("--n", type=int, default=4_000, help="Number of reference points")
    parser.add_argument("--q", type=int, default=1_000, help="Number of query points")
    parser.add_argument("--d", type=int, default=4, help="Coordinate dimension")
    args = parser.parse_args()

    rng = np.random.default_rng(29)
    pts = rng.normal(size=(args.n, args.d))
    queries = rng.normal(size=(args.q, args.d))

    print(f"=== Metric trees comparison (n={args.n}, q={args.q}, d={args.d}, k=10) ===")
    t_ct = _time_ms(lambda: CoverTree(pts, base=1.3))
    ct = CoverTree(pts, base=1.3)
    q_ct = _time_ms(lambda: ct.query_knn(queries, k=10))
    print(f"  CoverTree  build={t_ct:6.2f}ms  knn(k=10)={q_ct:6.2f}ms")

    t_gt = _time_ms(lambda: GreedyTree(pts, layout="veb"))
    gt = GreedyTree(pts, layout="veb")
    q_gt0 = _time_ms(lambda: gt.query_knn(queries, k=10, eps=0.0))
    q_gt2 = _time_ms(lambda: gt.query_knn(queries, k=10, eps=0.25))
    print(
        f"  GreedyTree build={t_gt:6.2f}ms  knn(eps=0)={q_gt0:6.2f}ms  knn(eps=0.25)={q_gt2:6.2f}ms"
    )

    print(f"\n=== KdTree memory layouts (n={args.n * 4}, q={args.q * 2}, d=3, leaf=4) ===")
    big_pts = rng.normal(size=(args.n * 4, 3))
    big_q = rng.normal(size=(args.q * 2, 3))
    for layout in ("dfs", "bfs", "veb"):
        kd = KdTree(big_pts, leaf_size=4, layout=layout)
        # Warm once, then average 3 runs.
        kd.query_knn(big_q, k=10)
        ms = sum(_time_ms(lambda tree=kd: tree.query_knn(big_q, k=10)) for _ in range(3)) / 3.0
        print(f"  KdTree layout={layout:3s}: avg knn(k=10)={ms:6.2f}ms")


if __name__ == "__main__":
    main()
