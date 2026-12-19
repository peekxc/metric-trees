# Ordered & Interval Tree Benchmarks

--8<-- "docs/_includes/attribution.html"

Scaling benchmarks ($n = 5{,}000 \dots 100{,}000$) for [SegmentTree][spatial_trees.segment_tree.SegmentTree], [IntervalTree][spatial_trees.segment_tree.IntervalTree], [BTree][spatial_trees.btree.BTree], and dynamic [SpatialBTree][spatial_trees.btree.SpatialBTree], with every query output validated against reference baselines[^env].

## 1D folds, stabbing, and order statistics

$q = 1{,}000$ random range queries, stabbing probes, or key windows.

| $n$ | `SegmentTree` / NumPy (ms) | `IntervalTree` / NumPy (ms) | `BTree` scan / `count_range` / `bisect` (ms) |
|---:|---:|---:|---:|
| 5,000 | **0.07** / 0.54 ($7.7\times$) | **0.49** / 5.97 ($12.2\times$) | **0.63** / 1.23 / 1.02 |
| 20,000 | **0.06** / 0.75 ($12.5\times$) | **1.88** / 19.20 ($10.2\times$) | 1.55 / 1.28 / **1.14** |
| 100,000 | **0.07** / 2.01 (**$28.7\times$**) | **9.96** / 89.08 ($8.9\times$) | 8.18 / 1.38 / **1.28** |

## Dynamic 2D box queries (`SpatialBTree`)

$200$ closed rectangles over $n$ uniform points in $[0, 100]^2$. Dynamic `SpatialBTree` matches static `QuadTree` and runs **$153\times$ faster than NumPy masking** at $n = 100{,}000$.

| $n$ | `SpatialBTree` (dynamic, ms) | `QuadTree` (static, ms) | `KdTree` (static, ms) | NumPy mask (ms) |
|---:|---:|---:|---:|---:|
| 5,000 | **0.33** | 0.71 | 0.87 | 14.41 |
| 20,000 | **0.61** | 0.91 | 1.07 | 56.02 |
| 100,000 | 1.78 | **1.74** | 2.01 | 272.15 |

```python exec="on" html="1"
from docs._viz_gallery import render_bar_chart

print(
    render_bar_chart(
        "2D Rectangular Box Range Queries (n=100,000, 200 boxes — NumPy: 272.15 ms)",
        [
            ("QuadTree.query_box (static)", 1.74, "#0d9488"),
            ("SpatialBTree.query_box (dynamic)", 1.78, "#dc2626"),
            ("KdTree.query_box (static)", 2.01, "#2563eb"),
        ],
    )
)
```

## Python ecosystem comparison (`intervaltree`, `sortedcontainers`)

$q = 1{,}000$ probes or windows (`benchmarks/bench_ecosystem.py`; hit sets and sorted key slices verified identical). At $n = 100{,}000$, `IntervalTree` builds **$35.7\times$ faster** and stabs **$43.8\times$ faster** than PyPI `intervaltree`, while `BTree.range_scan` runs **$2.6\times$–$3.5\times$ faster** than `SortedList.irange`.

| $n$ | `IntervalTree` / PyPI build (ms) | `IntervalTree` / PyPI stab (ms) | `BTree` / `SortedList` scan (ms) |
|---:|---:|---:|---:|
| 5,000 | **0.74** / 18.39 | **0.53** / 19.95 | **0.59** / 1.85 |
| 20,000 | **2.95** / 97.40 | **1.91** / 80.91 | **1.58** / 5.49 |
| 100,000 | **15.14** / 540.62 | **10.31** / 451.96 | **8.27** / 21.84 |

## Rust crate comparison (`quadtree_rs`, `rstar`)

Pure-Rust 2D box range queries ($n = 20{,}000$ uniform planar points, $q = 500$ boxes; exact hit counts verified across `QuadTree`, `KdTree`, and `rstar`).

| Crate / structure | Coordinate domain | Build (ms) | 500 box queries (ms) |
|---|---|---:|---:|
| `rstar 0.12` (`RTree::bulk_load`) | Continuous `f64` | **2.11** | **0.68** |
| `spatial_trees::KdTree` | Continuous `f64` | 2.62 | 0.92 |
| `spatial_trees::QuadTree` | Continuous `f64` | 2.80 | 1.06 |
| `quadtree_rs 0.1` (`Quadtree`) | Discrete `u64` grid | 34.57 | 13.55 |

[^env]: Measured on Apple Silicon (macOS arm64, 18 logical cores), Python 3.12, Rust `--release`; single-threaded execution.
