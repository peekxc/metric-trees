# Kernel Sums (Barnes-Hut) Benchmarks

--8<-- "docs/_includes/attribution.html"

Planar $O(n \log n)$ summation via [QuadTree.barnes_hut][spatial_trees.quadtree.QuadTree.barnes_hut] using centroid (`order=0`) and second-moment (`order=2`) Taylor expansions—see [Kernel Sums](../guides/kernel_sums.md#cell-summaries-and-taylor-expansion) for why the linear (`order=1`) moment vanishes identically about the weighted centroid. Every run reports verified relative $L_2$ error against exact $O(n^2)$ summation[^env].

## Scaling with $n$

12-cluster planar mixture, `InverseSquare(eps=1e-2)`, opening angle $\theta = 0.5$.

| $n$ | Direct $O(n^2)$ (ms) | Order 0 (ms) | Order 2 (ms) | Order-2 Speedup |
|---:|---:|---:|---:|---:|
| 1,000 | 2.66 | **0.48** | 0.57 | $4.7\times$ |
| 2,000 | 13.04 | **1.34** | 1.57 | $8.3\times$ |
| 5,000 | 96.67 | **4.93** | 5.79 | **$16.7\times$** |
| 10,000 | — | **12.69** | 15.02 | — |

```python exec="on" html="1"
from docs._viz_gallery import render_line_chart

print(
    render_line_chart(
        "Barnes-Hut Scaling vs Direct O(n²) Summation (InverseSquare, θ=0.5)",
        ["n=1k", "n=2k", "n=5k", "n=10k"],
        [
            ("Order 0 (centroid)", [0.48, 1.34, 4.93, 12.69], "#0d9488"),
            ("Order 2 (quadratic)", [0.57, 1.57, 5.79, 15.02], "#2563eb"),
            ("Direct O(n²)", [2.66, 13.04, 96.67, float("nan")], "#dc2626"),
        ],
        x_title="Number of planar points n",
    )
)
```

## Accuracy vs. runtime tradeoff

$n = 3{,}000$ clustered planar points (`InverseSquare(1e-2)`). Raising expansion order from `0` to `2` adds ~12% runtime while cutting relative $L_2$ error by **$8\times$–$17\times$**.

| Order | $\theta$ | Runtime (ms) | Relative $L_2$ error |
|---:|---:|---:|---:|
| 0 | 0.8 | **1.45** | `1.07e-02` |
| 2 | 0.8 | 1.71 | `2.99e-03` |
| 0 | 0.5 | 2.39 | `2.79e-03` |
| 2 | 0.5 | 2.73 | **`3.57e-04`** |
| 0 | 0.3 | 4.10 | `6.41e-04` |
| 2 | 0.3 | 4.40 | **`3.83e-05`** |

## Ecosystem comparison (`PyKeOps` CPU and `kernox`)

Weighted 2D kernel sums (`benchmarks/bench_ecosystem.py`, `exclude_self=False`, $\sigma = 1.5$, $\theta = 0.5$) comparing $O(n \log n)$ Barnes-Hut against exact fused $O(n^2)$ `PyKeOps` CPU reductions after JIT warm-up (`kernox 1.2.0` supports GPU and Linux x86-64 CPUs only and requires PyTorch + `symox`).

**Four scalar kernels ($n = 5{,}000$ sources $\to m = 5{,}000$ targets, weighted):** order-2 Barnes-Hut reduces error by **$20\times$–$51\times$** over order-0 and runs **$24\times$–$29\times$ faster** than exact `PyKeOps` CPU with relative $L_2$ error below $8 \times 10^{-4}$.

| Kernel ($\sigma = 1.5$) | BH-0 (ms / rel $L_2$) | BH-2 (ms / rel $L_2$) | `PyKeOps` CPU (ms) | BH-2 Speedup |
|---|---:|---:|---:|---:|
| `Gaussian` | 2.64 / `1.5e-02` | **2.89** / `7.6e-04` | 71.27 | **$24.7\times$** |
| `Laplace` | 2.56 / `1.2e-02` | **2.87** / `2.4e-04` | 82.67 | **$28.8\times$** |
| `ScalarCauchy` | 1.60 / `7.7e-03` | **1.83** / `1.5e-04` | 43.73 | **$23.9\times$** |
| `Matern32` | 2.73 / `1.4e-02` | **2.88** / `3.8e-04` | 82.47 | **$28.7\times$** |

**Scaling ($n = 1\text{k} \dots 10\text{k}$, weighted self-sums, `exclude_self=False`):**

| $n$ | `Gaussian` BH-2 (ms / rel $L_2$) | `PyKeOps` CPU (ms) | `InverseSquare` BH-2 (ms / rel $L_2$) | `PyKeOps` CPU (ms) |
|---:|---:|---:|---:|---:|
| 1,000 | **0.84** / `4.1e-04` | 3.02 | **0.57** / `1.4e-04` | 1.87 |
| 2,000 | **1.81** / `2.9e-04` | 11.46 | **1.33** / `2.4e-04` | 7.26 |
| 5,000 | **6.99** / `2.8e-04` | 71.33 | **5.61** / `4.8e-04` | 44.95 |
| 10,000 | **16.88** / `2.7e-04` | 284.96 | **14.54** / `6.8e-04` | 179.68 |

```python exec="on" html="1"
from docs._viz_gallery import render_line_chart

print(
    render_line_chart(
        "Weighted 2D Kernel Sums on CPU — Barnes-Hut Order-2 vs Exact PyKeOps O(n²)",
        ["n=1k", "n=2k", "n=5k", "n=10k"],
        [
            ("Barnes-Hut order-2 (Gaussian)", [0.84, 1.81, 6.99, 16.88], "#0d9488"),
            ("Barnes-Hut order-2 (InverseSq)", [0.57, 1.33, 5.61, 14.54], "#2563eb"),
            ("PyKeOps CPU (InverseSq)", [1.87, 7.26, 44.95, 179.68], "#f59e0b"),
            ("PyKeOps CPU (Gaussian)", [3.02, 11.46, 71.33, 284.96], "#dc2626"),
        ],
        x_title="Number of planar points n",
    )
)
```

[^env]: Measured on Apple Silicon (macOS arm64, 18 logical cores), Python 3.12, Rust `--release`; single-threaded CPU execution.
