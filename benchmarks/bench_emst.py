"""Benchmark Dual-Tree Borůvka EMST vs. On-Demand Prim, Precomputed Prim, and Sparse eps-Graph."""

from __future__ import annotations

import argparse
import time

import numpy as np

from metric_trees import KdTree, MutualReachability, dual_knn, dual_radius_graph, emst, prim_emst


def _time_ms(fn) -> float:
    t0 = time.perf_counter()
    fn()
    return (time.perf_counter() - t0) * 1e3


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Dual-Tree Borůvka vs. Prim MST")
    parser.add_argument("--n", type=int, default=3_000, help="Number of points")
    parser.add_argument("--d", type=int, default=2, help="Ambient dimension")
    parser.add_argument("--k", type=int, default=5, help="Mutual-reachability core order")
    parser.add_argument("--clustered", action="store_true", help="Use 5 separated clusters")
    parser.add_argument(
        "--mode",
        choices=("all", "mt", "scipy"),
        default="all",
        help="Backend to run (use single mode for hyperfine/memray)",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(7)
    if args.clustered:
        per_cluster = args.n // 5
        blocks = []
        for c in range(5):
            center = np.zeros(args.d, dtype=np.float64)
            center[0] = c * 10.0
            blocks.append(rng.normal(loc=center, scale=0.8, size=(per_cluster, args.d)))
        pts = np.vstack(blocks)
    else:
        pts = rng.uniform(0.0, 10.0, size=(args.n, args.d))

    n = pts.shape[0]
    if args.mode in ("all", "mt"):
        res_box = []
        t_emst = _time_ms(lambda: res_box.append(emst(pts, leaf_size=16)))
        res = res_box[0]
        t_mr = _time_ms(lambda: emst(pts, metric=MutualReachability(k=args.k), leaf_size=16))
        t_prim_od = _time_ms(lambda: prim_emst(pts))
        n2 = n * n
        ratio = res.stats.base_cases / n2
        print(
            f"Dual-Tree Boruvka   (n={n}, d={args.d}): {t_emst:7.2f}ms  "
            f"mreach(k={args.k})={t_mr:7.2f}ms  rounds={res.stats.rounds}  "
            f"base_cases={res.stats.base_cases} ({ratio:.2%} of n^2)"
        )
        print(
            f"Prim on-demand O(n) (n={n}, d={args.d}): {t_prim_od:7.2f}ms  "
            f"weight_diff={abs(prim_emst(pts).total_weight - res.total_weight):.2e}"
        )

        # Evaluate 1-NN max edge vs. longest EMST edge (connectivity threshold).
        tree = KdTree(pts, leaf_size=16)
        r1 = float(np.max(dual_knn(tree, k=1, exclude_self=True).distances))
        w_max = float(np.max(res.weights))
        rad_g = dual_radius_graph(tree, radius=w_max * (1.0 + 1e-9), exclude_self=True)
        print(
            f"Radius sparsity     : max_1nn={r1:.4f}, max_emst_edge={w_max:.4f}, "
            f"G(max_emst) nnz={rad_g.nnz} ({rad_g.nnz / n2:.2%} of n^2)"
        )

    if args.mode in ("all", "scipy") and n <= 5_000:
        try:
            from scipy.sparse import csr_array  # type: ignore[import-not-found]
            from scipy.sparse.csgraph import (  # type: ignore[import-not-found]
                minimum_spanning_tree,
            )
            from scipy.spatial.distance import pdist, squareform  # type: ignore[import-not-found]
        except ImportError:
            if args.mode == "scipy":
                raise SystemExit("scipy is not installed in the current environment") from None
        else:
            condensed = pdist(pts)
            t_prim_pre = _time_ms(lambda: prim_emst(condensed, precomputed=True))
            t_sp_dense = _time_ms(lambda: minimum_spanning_tree(squareform(pdist(pts))))
            tree = KdTree(pts, leaf_size=16)
            w_max = float(np.max(emst(tree).weights))

            def _sparse_mst() -> None:
                rg = dual_radius_graph(tree, radius=w_max * (1.0 + 1e-9), exclude_self=True)
                mat = csr_array((rg.data, rg.indices, rg.indptr), shape=(n, n))
                minimum_spanning_tree(mat)

            t_sp_sparse = _time_ms(_sparse_mst)
            print(f"Prim precomputed    (n={n}, d={args.d}): {t_prim_pre:7.2f}ms (excl. pdist)")
            print(f"SciPy sparse G(w*)  (n={n}, d={args.d}): {t_sp_sparse:7.2f}ms")
            print(f"SciPy dense MST     (n={n}, d={args.d}): {t_sp_dense:7.2f}ms")


if __name__ == "__main__":
    main()
