# Proximity Search Benchmarks

--8<-- "docs/_includes/attribution.html"

Exact $k$-NN latency across ambient Euclidean dimensions ($d = 2 \dots 16$), obliquely embedded 2D tori ($\mathbb{R}^{20}$–$\mathbb{R}^{100}$), non-$L_p$ metrics, and arena layouts, with all neighbor indices and distances validated against reference baselines[^env].

## Ambient dimension sweep ($d = 2 \dots 16$)

$n = 10{,}000$ clustered points (12 centers), $m = 512$ queries, exact $k = 10$ (`leaf_size=16`).

| $d$ | `KdTree` build | `KdTree` (DFS) | `KdTree` (vEB) | `CoverTree` build / query | `scipy.cKDTree` | NumPy brute |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | **1.30** | 0.57 | **0.49** | 7.52 / 2.61 | 0.58 | 51.46 |
| 3 | **1.53** | 1.12 | **1.02** | 7.34 / 4.64 | 1.57 | 54.80 |
| 4 | 2.03 | 1.99 | **1.95** | 7.21 / 6.86 | 4.03 | 53.54 |
| 8 | 3.24 | 4.71 | **4.66** | 6.70 / 21.87 | 19.77 | 51.25 |
| 12 | 5.14 | 12.91 | **12.52** | 6.70 / 39.00 | 45.39 | 58.84 |
| 16 | 7.59 | **20.57** | 20.68 | 6.89 / 48.11 | 62.44 | 66.75 |

*Timings in ms (lower is better).*

```python exec="on" html="1"
from docs._viz_gallery import render_line_chart

print(
    render_line_chart(
        "Exact k-NN Query Time Across Ambient Dimension (n=10,000, m=512, k=10)",
        ["d=2", "d=3", "d=4", "d=8", "d=12", "d=16"],
        [
            ("KdTree (vEB)", [0.49, 1.02, 1.95, 4.66, 12.52, 20.68], "#dc2626"),
            ("CoverTree", [2.61, 4.64, 6.86, 21.87, 39.00, 48.11], "#0d9488"),
            ("scipy.cKDTree", [0.58, 1.57, 4.03, 19.77, 45.39, 62.44], "#2563eb"),
            ("NumPy brute force", [51.46, 54.80, 53.54, 51.25, 58.84, 66.75], "#94a3b8"),
        ],
        x_title="Ambient Euclidean dimension d",
    )
)
```

## Embedded low-intrinsic manifold ($d = 20 \dots 100$)

$n = 4{,}000$ points on an obliquely rotated 2D torus in $\mathbb{R}^d$, $m = 256$ queries, exact $k = 10$. Metric ball hierarchies ([GreedyTree][spatial_trees.greedy_tree.GreedyTree], [CoverTree][spatial_trees.covertree.CoverTree]) adapt to intrinsic dimension $d_D = 2$ where axis-aligned splits degrade.

| Ambient $d$ | `GreedyTree` query | `CoverTree` build / query | `KdTree` build / query | `scipy.cKDTree` | NumPy brute |
|---:|---:|---:|---:|---:|---:|
| 20 | 7.12 | 3.41 / 9.34 | 2.78 / **4.22** | 9.42 | 14.03 |
| 40 | **9.09** | 4.94 / 13.08 | 6.55 / 10.11 | 16.92 | 18.29 |
| 64 | **15.71** | 6.88 / 22.76 | 12.37 / 22.68 | 24.97 | 23.09 |
| 100 | **17.29** | 10.30 / 29.15 | 19.89 / 31.67 | 36.20 | 35.03 |

```python exec="on" html="1"
from docs._viz_gallery import render_line_chart

print(
    render_line_chart(
        "2D Torus Embedded in High Ambient Dimension (n=4,000, m=256, k=10)",
        ["d=20", "d=40", "d=64", "d=100"],
        [
            ("GreedyTree", [7.12, 9.09, 15.71, 17.29], "#7c3aed"),
            ("CoverTree", [9.34, 13.08, 22.76, 29.15], "#0d9488"),
            ("KdTree", [4.22, 10.11, 22.68, 31.67], "#dc2626"),
            ("scipy.cKDTree", [9.42, 16.92, 24.97, 36.20], "#2563eb"),
            ("NumPy brute force", [14.03, 18.29, 23.09, 35.03], "#94a3b8"),
        ],
        x_title="Ambient dimension d (intrinsic dim = 2)",
    )
)
```

## Non-$L_p$ metric spaces

$n = 4{,}000$, $m = 256$, exact $k = 10$ on $S^2$, $S^{15}$, and $\Delta^9$.

| Metric | Domain | `CoverTree` build (ms) | `CoverTree` query (ms) | `GreedyTree` query (ms) |
|---|---|---:|---:|---:|
| `haversine` | $S^2$ | 6.34 | 2.61 | **1.53** |
| `hellinger` | $\Delta^9$ | 4.43 | **37.15** | 43.72 |
| `cosine` | $S^{15}$ | 5.25 | **62.37** | 90.48 |
| `jensen_shannon` | $\Delta^9$ | 47.70 | 122.54 | **112.23** |

## Arena compaction (`layout="veb"`)

Static `KdTree` ($d = 3$, `leaf_size=4`, $q = 2{,}000$, $k = 10$); vEB compaction improves cache locality once the node arena outgrows L2 cache.

| $n$ | `layout="dfs"` (ms) | `layout="bfs"` (ms) | `layout="veb"` (ms) |
|---:|---:|---:|---:|
| 8,000 | 4.59 | **4.33** | 4.58 |
| 32,000 | **5.45** | 5.84 | 5.67 |
| 64,000 | 6.97 | 6.90 | **6.26** |

## Python ecosystem comparison

Exact $k = 10$ query latency (`benchmarks/bench_ecosystem.py`; all neighbor indices verified identical). `pykdtree` leads Euclidean $k$-NN via OpenMP parallelism, while single-threaded `spatial-trees` outpaces `scipy.cKDTree` and `PyKeOps` CPU and wins at $d = 100$ on the 2D torus via `GreedyTree`.

| $d$ ($n=10\text{k}, m=512$) | `KdTree` | `scipy.cKDTree` | `pykdtree` (OpenMP) | `sklearn.KDTree` | `sklearn.BallTree` | `PyKeOps` CPU |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.71 | 0.63 | **0.17** | 0.56 | 1.12 | 3.89 |
| 3 | 1.27 | 1.56 | **0.24** | 1.01 | 2.44 | 6.13 |
| 8 | 7.19 | 22.57 | **1.50** | 5.08 | 6.01 | 10.99 |
| 16 | 18.90 | 66.02 | **3.54** | 12.84 | 10.92 | 21.47 |

| Torus $d$ ($n=4\text{k}, m=256$) | `GreedyTree` | `CoverTree` | `pykdtree` (OpenMP) | `sklearn.BallTree` | `scipy.cKDTree` | `PyKeOps` CPU |
|---:|---:|---:|---:|---:|---:|---:|
| 40 | 12.24 | 17.46 | **6.80** | 6.95 | 17.15 | 11.28 |
| 100 | **18.67** | 30.76 | 19.57 | 23.02 | 35.68 | 54.65 |

```python exec="on" html="1"
from docs._viz_gallery import render_bar_chart

print(
    render_bar_chart(
        "2D Torus Embedded in R^100 — Ecosystem k-NN Query Time (n=4,000, m=256, k=10)",
        [
            ("spatial-trees GreedyTree (1T)", 18.67, "#7c3aed"),
            ("pykdtree (OpenMP)", 19.57, "#0d9488"),
            ("sklearn.BallTree (1T)", 23.02, "#2563eb"),
            ("spatial-trees CoverTree (1T)", 30.76, "#dc2626"),
            ("scipy.cKDTree (1T)", 35.68, "#f59e0b"),
            ("PyKeOps CPU (1T)", 54.65, "#94a3b8"),
        ],
    )
)
```

| Non-$L_p$ metric ($n=4\text{k}, m=256$) | `CoverTree` (ms) | `GreedyTree` (ms) | `sklearn.BallTree` (ms) |
|---|---:|---:|---:|
| `haversine` ($S^2$) | 2.50 | 1.50 | **1.07** |
| `canberra` ($\mathbb{R}^4$) | 7.25 | 8.55 | **4.02** |

## Rust crate comparison

Pure-Rust exact $k$-NN ($n = 10{,}000$ uniform, $m = 512$, $k = 10$, distances verified identical). `kiddo` leverages compile-time `const D` arrays for faster builds, while dynamic-dimension `spatial_trees::KdTree` records the lowest query latency at $d = 8$.

| $d$ | `spatial_trees::KdTree` build / query | `kiddo 5.3` build / query | `rstar 0.12` build / query |
|---:|---:|---:|---:|
| 2 | 1.19 / 0.59 | **0.28** / **0.45** | 0.94 / 0.59 |
| 3 | 1.49 / 0.85 | **0.29** / **0.67** | 1.75 / 1.12 |
| 8 | 2.11 / **5.67** | **0.48** / 6.30 | 3.55 / 33.40 |

[^env]: Measured on Apple Silicon (macOS arm64, 18 logical cores), Python 3.12, Rust `--release`; single-threaded unless marked OpenMP.
