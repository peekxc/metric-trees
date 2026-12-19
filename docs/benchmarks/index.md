---
hide:
  - toc
---

# Benchmarks

--8<-- "docs/_includes/attribution.html"

`spatial-trees` prioritizes a **small, consistent API**, **Rust/Python/WASM portability**, a **1.7 MB compiled extension** (zero runtime dependencies beyond NumPy), and **competitive single-threaded CPU speed** over winning every specialized OpenMP or GPU microbenchmark. Every benchmark below validates output equivalence against its baselines before recording median wall-clock milliseconds[^env].

## Suites

<div class="grid cards" markdown>

- **[Proximity Search](proximity.md)**

    Euclidean ($d = 2 \dots 16$), 2D tori in $\mathbb{R}^{20}$–$\mathbb{R}^{100}$, non-$L_p$ metrics, vEB compaction, and comparisons against `pykdtree`, `scikit-learn`, `PyKeOps`, `kiddo`, and `rstar`.

- **[Spanning Trees (MST)](mst.md)**

    Euclidean, general metric (`manhattan`, `chebyshev`, `haversine`, `cosine`, `hellinger`, `canberra`, `MutualReachability`), and `Wspd` / `SplitTree` MSTs vs. `prim_mst`, `scipy.csgraph`, and `fast-hdbscan`.

- **[Kernel Sums (Barnes-Hut)](kernel_sums.md)**

    Order-0 and order-2 planar Barnes-Hut scaling, accuracy tradeoffs, and weighted comparisons on `Gaussian`, `Laplace`, `ScalarCauchy`, `Matern32`, and `InverseSquare` vs. `PyKeOps` CPU.

- **[Ordered & Interval Trees](ordered.md)**

    `SegmentTree`, `IntervalTree`, `BTree`, and dynamic `SpatialBTree` up to $n = 100{,}000$ vs. NumPy, `bisect`, `intervaltree`, `sortedcontainers`, `quadtree_rs`, and `rstar`.

</div>

## Ecosystem matrix

| Library | Lang | WASM | Proximity | MST | Kernels | Ordered | Footprint |
|---|---|---:|---:|---:|---:|---:|---|
| **`spatial-trees`** | Rust + Py + WASM | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | **1.7 MB** Py / **186.1 KB** gzip WASM |
| `scipy.spatial` | C++ + Py | <span class="mt-no">✗</span> | <span class="mt-yes">✓</span> | <span class="mt-part">~</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | ~40 MB (`scipy`) |
| `pykdtree` | C + Py | <span class="mt-no">✗</span> | <span class="mt-part">~</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | ~0.2 MB (OpenMP) |
| `scikit-learn` | Cython + Py | <span class="mt-no">✗</span> | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span> | <span class="mt-part">~</span> | <span class="mt-no">✗</span> | ~9 MB (+ `scipy`) |
| `PyKeOps` | C++/CUDA + Py | <span class="mt-no">✗</span> | <span class="mt-part">~</span> | <span class="mt-no">✗</span> | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span> | Runtime C++ JIT |
| `kernox` | C++/Triton + Py | <span class="mt-no">✗</span> | <span class="mt-part">~</span> | <span class="mt-no">✗</span> | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span> | ~133 MB (`torch` + `symox`) |
| `fast-hdbscan` | Numba + Py | <span class="mt-no">✗</span> | <span class="mt-part">~</span> | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | ~41 MB (`llvmlite` + `numba`) |
| `intervaltree` | Python | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | <span class="mt-part">~</span> | Pure Python |
| `sortedcontainers` | Python | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | <span class="mt-part">~</span> | Pure Python |
| `kiddo` | Rust | <span class="mt-yes">✓</span> | <span class="mt-part">~</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | Rust crate (`const D`) |
| `rstar` | Rust | <span class="mt-yes">✓</span> | <span class="mt-part">~</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | <span class="mt-part">~</span> | Rust crate (R*-tree) |
| `quadtree_rs` | Rust | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | <span class="mt-part">~</span> | Rust crate (`u64` grid) |

??? info "Scope and platform notes"
    - `pykdtree`: C + OpenMP limited to Euclidean $k$-NN (no radius, box, non-$L_p$, MST, or Rust/WASM).
    - `PyKeOps`: Exact $O(n^2)$ fused symbolic reductions (requires a runtime C++ compiler per `(formula, dim)` signature; OpenMP flags stripped where `libomp` is absent).
    - `kernox 1.2.0`: Targets GPU and Linux x86-64 CPUs (`kernox.diagnostics()` reports `darwin/arm64` CPU unsupported for `float32`/`float64`).
    - `fast-hdbscan`: Numba `float32` parallel KD-tree Borůvka for Euclidean mutual-reachability MSTs.
    - `kiddo` / `rstar` / `quadtree_rs`: Focused Rust crates (`const D` KD-tree, dynamic R\*-tree, and `u64` integer-grid quadtree).

## Highlights

| Workload | `spatial-trees` | Baseline | Ratio |
|---|---:|---:|---:|
| `KdTree` ($d=8$, $n=10\text{k}$, $k=10$) | **7.19 ms** | 22.57 ms (`scipy.cKDTree`) | **$3.1\times$** |
| `GreedyTree` (2D torus in $\mathbb{R}^{100}$, $k=10$) | **18.67 ms** | 19.57 ms (`pykdtree`) / 35.68 ms (`scipy`) | **Fastest** |
| `KdTree` Rust $k$-NN ($d=8$, $n=10\text{k}$, $k=10$) | **5.67 ms** | 6.30 ms (`kiddo`) / 33.40 ms (`rstar`) | **Fastest** |
| Metric MST (`haversine` $S^2$, $n=2\text{k}$) | **23.59 ms** | 59.34 ms (`prim_mst`) | **$2.5\times$** |
| Mutual-Reachability MST (2D, $n=8\text{k}$, 1T) | **30.52 ms** | 45.77 ms (`fast-hdbscan` 1T) | **$1.5\times$** |
| Barnes-Hut order-2 `Laplace` ($5\text{k} \to 5\text{k}$) | **2.87 ms** | 82.67 ms (`PyKeOps` CPU) | **$28.8\times$** |
| `IntervalTree` stabbing ($n=100\text{k}$, $q=1\text{k}$) | **10.31 ms** | 451.96 ms (PyPI `intervaltree`) | **$43.8\times$** |
| `QuadTree` Rust 2D box ($n=20\text{k}$, $q=500$) | **1.06 ms** | 13.55 ms (`quadtree_rs`) / 0.68 ms (`rstar`) | **$12.8\times$ vs `quadtree_rs`** |

## Reproducing

```bash
just bench benchmarks/bench_suite.py
just rust-bench

uv run --no-project --with-editable . --with scipy --with pykdtree \
    --with scikit-learn --with pykeops --with intervaltree \
    --with sortedcontainers --with fast-hdbscan python benchmarks/bench_ecosystem.py
```

[^env]: Measured on Apple Silicon (macOS arm64, 18 logical cores), Python 3.12, Rust `--release`; single-threaded unless marked OpenMP or multi-threaded (MT).
