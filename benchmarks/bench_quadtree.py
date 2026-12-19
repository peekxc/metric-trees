"""Benchmark QuadTree Barnes-Hut (Order-0 vs. Order-2) accuracy and runtime across theta."""

from __future__ import annotations

import argparse
import time

import numpy as np

from spatial_trees import QuadTree


def _time_ms(fn) -> float:
    t0 = time.perf_counter()
    fn()
    return (time.perf_counter() - t0) * 1e3


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark QuadTree Barnes-Hut kernel sums")
    parser.add_argument("--n", type=int, default=2_000, help="Number of 2D points")
    parser.add_argument(
        "--kernel",
        choices=("inverse_square", "inverse_distance", "cauchy", "gaussian", "logarithmic"),
        default="inverse_square",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(11)
    pts = rng.normal(scale=4.0, size=(args.n, 2))
    weights = rng.uniform(0.5, 2.0, size=args.n)
    tree = QuadTree(pts, weights=weights, leaf_size=8, max_depth=24)

    exact_box = []
    t_exact = _time_ms(
        lambda: exact_box.append(tree.barnes_hut(kernel=args.kernel, order=0, theta=0.0, eps=0.2))
    )
    exact = exact_box[0].values
    print(f"direct O(n^2) (n={args.n}, kernel={args.kernel}): {t_exact:.2f}ms")

    for order in (0, 2):
        for theta in (0.3, 0.5, 0.8):
            t0 = time.perf_counter()
            res = tree.barnes_hut(kernel=args.kernel, order=order, theta=theta, eps=0.2)
            ms = (time.perf_counter() - t0) * 1e3
            rel_err = float(np.linalg.norm(res.values - exact) / np.linalg.norm(exact))
            print(
                f"  order={order} theta={theta:.1f}: {ms:6.2f}ms  "
                f"rel_l2_err={rel_err:.2e}  direct={res.direct_evals}  far={res.far_field_evals}"
            )


if __name__ == "__main__":
    main()
