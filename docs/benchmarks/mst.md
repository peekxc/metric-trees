# Spanning Trees (MST) Benchmarks

--8<-- "docs/_includes/attribution.html"

Exact minimum spanning tree benchmarks comparing Dual-Tree Borůvka ([mst][spatial_trees.mst.mst]) across $L_p$, spherical, statistical, and density-weighted metrics against [Wspd.mst][spatial_trees.wspd.Wspd.mst], matrix-free $O(n)$-memory [prim_mst][spatial_trees.mst.prim_mst], `scipy.sparse.csgraph.minimum_spanning_tree`, and `fast-hdbscan`, with total tree weights verified identical across solvers[^env].

## Scaling in 2D clustered data

12-cluster Gaussian mixture in $\mathbb{R}^2$. Evaluated pairs drop from $18.2\%$ to $3.17\%$ of $n^2$ as $n$ scales from $1{,}000$ to $8{,}000$.

| $n$ | Dual-Tree Borůvka (ms) | Pairs (% $n^2$) | Rounds | `MutualReachability(k=5)` (ms) | `prim_mst` (ms) | `scipy.csgraph` (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | **2.51** | 18.20% | 6 | 2.84 | 4.17 | 133.54 |
| 3,000 | **10.20** | 8.03% | 7 | 11.28 | 33.93 | 1626.72 |
| 8,000 | **29.29** | 3.17% | 8 | 30.52 | 261.66 | — (OOM/slow) |

```python exec="on" html="1"
from docs._viz_gallery import render_bar_chart

print(
    render_bar_chart(
        "Exact 2D MST at n=8,000 — Dual-Tree Borůvka vs On-Demand Prim (lower is better)",
        [
            ("Dual-Tree Borůvka (3.17% n²)", 29.29, "#dc2626"),
            ("Mutual-Reachability (k=5)", 30.52, "#ea580c"),
            ("Prim on-demand O(n) mem", 261.66, "#2563eb"),
        ],
    )
)
```

## Metric spanning trees

$n = 2{,}000$ points across $L_1$, $L_\infty$, spherical geodesic, angular, statistical, and weighted metrics (`benchmarks/bench_ecosystem.py`). Low-intrinsic spaces (`manhattan`, `chebyshev`, `haversine`) benefit directly from dual-tree pruning, whereas isotropic higher-dimensional metrics (`cosine` on $S^5$, `hellinger` on $\Delta^5$) favor `prim_mst`'s flat $O(n^2)$ inner loop at $n = 2{,}000$.

| Metric | Domain | `KdTree` (ms) | `GreedyTree` (ms) | `CoverTree` (ms) | `prim_mst` (ms) | `scipy.csgraph` (ms) |
|---|---|---:|---:|---:|---:|---:|
| `manhattan` | $\mathbb{R}^2$ | **5.80** | 8.96 | 26.92 | 14.60 | 624.32 |
| `chebyshev` | $\mathbb{R}^2$ | **5.67** | 9.28 | 28.67 | 14.30 | 640.35 |
| `haversine` | $S^2$ | — | **23.59** | 76.15 | 59.34 | — |
| `canberra` | $\mathbb{R}^4$ | — | 29.75 | 79.98 | **17.71** | 630.93 |
| `hellinger` | $\Delta^5$ | — | 162.68 | 197.53 | **32.11** | — |
| `cosine` | $S^5$ | — | 200.79 | 282.77 | **46.94** | — |

## Ambient dimension sweep ($d = 2 \dots 16$)

$n = 2{,}500$ clustered Euclidean points. `KdTree` Borůvka leads for $d \le 8$; above $d \approx 10$, box pruning weakens and `prim_mst` overtakes.

| $d$ | `KdTree` Borůvka (ms) | `KdTree` pairs | `CoverTree` Borůvka (ms) | `CoverTree` pairs | `prim_mst` (ms) |
|---:|---:|---:|---:|---:|---:|
| 2 | **8.15** | 9.2% | 43.10 | 1.0% | 24.52 |
| 3 | **10.45** | 14.1% | 59.88 | 1.0% | 23.69 |
| 4 | **15.91** | 19.3% | 79.50 | 0.8% | 25.27 |
| 8 | **21.30** | 23.8% | 140.36 | 0.8% | 22.69 |
| 12 | 43.19 | 38.2% | 174.53 | 0.7% | **27.56** |
| 16 | 60.27 | 52.6% | 181.13 | 0.7% | **26.60** |

```python exec="on" html="1"
from docs._viz_gallery import render_line_chart

print(
    render_line_chart(
        "Exact MST Runtime Across Ambient Dimension (n=2,500, clustered)",
        ["d=2", "d=3", "d=4", "d=8", "d=12", "d=16"],
        [
            ("KdTree Borůvka", [8.15, 10.45, 15.91, 21.30, 43.19, 60.27], "#dc2626"),
            ("Prim on-demand", [24.52, 23.69, 25.27, 22.69, 27.56, 26.60], "#2563eb"),
        ],
        x_title="Ambient Euclidean dimension d",
    )
)
```

## Embedded low-intrinsic manifold ($d = 20 \dots 64$)

$n = 2{,}500$ points on a 2D torus isometrically embedded in $\mathbb{R}^d$; low intrinsic dimension preserves a $1.74\times$ speedup over `prim_mst` up to $d = 64$.

| Ambient $d$ | `KdTree` Borůvka (ms) | `prim_mst` (ms) | `CoverTree` Borůvka (ms) |
|---:|---:|---:|---:|
| 20 | **19.85** | 34.54 | 75.21 |
| 40 | **29.31** | 50.96 | 81.47 |
| 64 | **46.16** | 80.22 | 112.30 |

## Density-weighted metric baseline (`fast-hdbscan`)

12-cluster mixture in $\mathbb{R}^d$ comparing `spatial_trees.mst(..., MutualReachability(k=6))` against `fast_hdbscan.hdbscan.compute_minimum_spanning_tree(..., min_samples=5)` (equivalent core-distance definitions; total MST weights verified within `2.4e-8` relative difference). Single-threaded `spatial-trees` (`float64`) leads 1T `fast-hdbscan` (`float32`) across all 2D sizes and 8D up to $n = 3{,}000$; multi-threaded Numba scaling is listed for reference.

| $d$ | $n$ | `spatial-trees` (1T, `f64`, ms) | `fast-hdbscan` (1T, `f32`, ms) | `fast-hdbscan` (MT, `f32`, ms) |
|---:|---:|---:|---:|---:|
| 2 | 1,000 | **2.58** | 4.37 | 2.43 |
| 2 | 3,000 | **9.87** | 14.34 | 3.97 |
| 2 | 8,000 | **30.52** | 45.77 | 8.11 |
| 8 | 1,000 | **6.33** | 8.49 | 2.71 |
| 8 | 3,000 | **31.67** | 39.18 | 5.69 |
| 8 | 8,000 | 137.18 | **104.16** | 10.71 |

## WSPD vs. Dual-Tree Borůvka

2D clustered mixture ($n = 2{,}000$, `benchmarks/bench_wspd.py`). Building a fair [SplitTree][spatial_trees.split_tree.SplitTree] takes `1.1 ms` (and only `0.92 ms` on $n = 16{,}000$ adversarial exponential points $x_i = 2^{-i}$). At $s = 2.5$, `Wspd.mst(method="bcp")` evaluates bichromatic closest pairs per well-separated pair and computes the **exact MST in `5.13 ms`**—outpacing both `SplitTree` Dual-Tree Borůvka (`10.64 ms`) and large-$s$ `approx_mst(eps=0.1)` (`25.92 ms`, which requires $s = 40$).

| Method | Exact | Time (ms) | Notes |
|---|---:|---:|---|
| `Wspd(s=2.5).mst(method="bcp")` | <span class="mt-yes">✓</span> | **5.13** | 22,449 pairs (`0.90 ms` WSPD build) |
| `mst(SplitTree)` (Dual-Tree Borůvka) | <span class="mt-yes">✓</span> | 10.64 | No pair list stored |
| `approx_mst(eps=0.1)` ($s = 40$) | <span class="mt-no">✗</span> | 25.92 | Certified $\le 1.1\times$ (realized `0.000%` error) |

[^env]: Measured on Apple Silicon (macOS arm64, 18 logical cores), Python 3.12, Rust `--release`; single-threaded unless marked MT (all cores).
