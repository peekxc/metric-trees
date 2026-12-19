# AGENTS.md — `spatial_trees`

## Project Intent

`spatial_trees` is a foundational Layer-0 spatial and metric indexing library backed by a pure-Rust core (`crates/spatial_trees-core`) with zero-copy Python/NumPy bindings (`crates/spatial_trees-py`) and WebAssembly support (`crates/spatial_trees-wasm`).

It serves as the geometric and spatial-indexing bedrock for downstream topological, clustering, and graph-layout packages (`covers`, `clustertree`, `morse`, `mapper`, `graph-embed`, `ph-dynamic`). Its central thesis is to unify **cache-friendly arena-allocated trees**, a **generic dual-tree traversal engine**, **fast exact EMST (Dual-Tree Borůvka)**, and **1D/ordered interval trees** under one clean, composable, mathematically verified API.

---

## Workspace & Tooling Conventions

- **Decoupled Rust Core, WASM, & Pythonic Surface**:
  - `crates/spatial_trees-core`: Pure-Rust (Edition 2024) data structures and algorithms with zero Python/FFI dependencies (`ndarray` views). **Must compile cleanly to `wasm32-unknown-unknown`** (no unconditional OS threads, filesystem I/O, or platform-only crates; gate any optional `rayon` parallelism behind a non-WASM Cargo feature).
  - `crates/spatial_trees-py`: PyO3 (`abi3-py312`) + `rust-numpy` extension compiled to `spatial_trees._core`. Release the GIL (`py.detach(...)`) during heavy tree construction and dual-tree traversals.
  - `crates/spatial_trees-wasm`: `wasm-bindgen` bindings exposing core spatial structures and traversals to JS/WebGL/browser visualizations.
  - `src/spatial_trees/`: Typed Python API surface (`py.typed` and `_core.pyi`), returning canonical NumPy arrays and CSR tuples (`indptr`, `indices`, `data`) rather than opaque wrapper objects.
  - `src/spatial_trees/utility.py`: Centralized `ensure(condition, message, *, exc=ValueError)` precondition helper.
- **Layered Module DAG**: Enforced via `import-linter` in `pyproject.toml`. Update `[[tool.importlinter.contracts]]` as new Python modules are added so imports remain strictly acyclic.
- **Coding & Documentation Standards**: Follow [.agents/rules/coding-conventions.md](.agents/rules/coding-conventions.md) and [.agents/rules/documentation-guides.md](.agents/rules/documentation-guides.md):
  - Never delete or truncate existing comments, mathematical derivations, references, or docstrings.
  - Validate mathematical invariants in `tests/` and `crates/spatial_trees-core` using standard Python loops (never `@pytest.mark.parametrize`, custom pytest fixtures, or implementation-specific mocks).
  - Run all quality gates, builds, and docs exclusively via standalone `just` recipes (`just check`, `just rust-check`, `just develop`, `just test`, `just lint`, `just types`, `just imports`, `just complexity`, `just coverage`, `just docs`) without `&&` chaining.

---

## Core Architectural Philosophy

1. **Arena Allocation & Cache Locality (No Pointer Chasing)**:
   - Store all tree nodes in contiguous `Vec<Node>` arenas addressed by compact indices (`pub type NodeId = u32; pub const NULL_NODE: NodeId = u32::MAX;`).
   - Reorder point indices in-place during construction (`partition_in_place` / quickselect) so every node owns a contiguous slice `points_begin..points_end` of an internal permutation `order: Vec<u32>` (preserving a bidirectional map to caller point indices).
   - Store per-node geometric bounds and cached pruning statistics (e.g., `max_dist`, `furthest_descendant_dist`, bounding box/ball, `component_id`) contiguously for $O(1)$ cache-local access during dual-tree scoring.
   - Support an optional $O(n)$ **van Emde Boas (vEB) / breadth-first contiguous compaction** layout pass for read-heavy static trees (minimizing cache misses during deep dual-tree traversals and enabling SIMD distance loops).
2. **Orthogonal Separation of Trees, Metrics, Traversals, & Pruning Rules**:
   - Follow the Curtin–March–Ram–Gray dual-tree abstraction: a dual-tree algorithm is completely specified by **(Query Tree, Reference Tree, Metric, Traversal Order, BaseCase + Pruning Rule)**.
   - Never hardcode `kNN`, `radius`, or `EMST` separately inside each tree type. Implement the `MetricTree` trait once per spatial tree (`KdTree`, `CoverTree`, `QuadTree`), and run every dual-tree algorithm across *all* compatible trees automatically.
3. **Clean Separation Between Metric/Spatial Trees and Ordered 1D/Interval Trees**:
   - `KdTree`, `CoverTree`, and `QuadTree` implement the `MetricTree` trait and participate in single-tree and dual-tree traversals.
   - `SegmentTree` and `BTree` are ordered 1D / interval / space-filling-key structures with their own crisp traits (`RangeAggregate`, `IntervalIndex`, `OrderedIndex`)—do **not** force artificial metric-space methods onto them.
4. **Zero-Copy Scientific Outputs & Degenerate Input Safety**:
   - Return flat NumPy arrays (`(n, k)` indices/distances for $k$-NN, CSR `(indptr, indices, distances)` for variable-degree radius graphs, `(n - 1, 2)` int32/int64 edges + `(n - 1,)` float64 weights for EMST).
   - Every tree and algorithm must handle $n = 0$ (empty), $n = 1$ (singleton), $n < k$, duplicate/coincident points ($d(x, y) = 0$), collinear points, $d = 1$, and mixed integer/float32/float64 inputs gracefully.

---

## Target Capabilities & Tree Taxonomy

### 1. Core Primitives (`types`, `metrics`, `bounds`, `dsu`)
- **`Metric` Trait**:
  - Built-in exact metrics: `Euclidean` (using squared-distance fast paths where monotone), `Manhattan` ($L_1$), `Chebyshev` ($L_\infty$), `Minkowski(p)` ($L_p$, $p \ge 1$), `Cosine` / angular metric, and `Precomputed` (condensed or full distance matrix for arbitrary finite metric spaces).
  - **Mutual-Reachability Wrapper** ($d_{\text{mreach}, k}(x, y) = \max\{\text{core}_k(x), \text{core}_k(y), d(x, y)\}$): computes or accepts per-point core distances so Dual-Tree Borůvka can directly compute HDBSCAN / Empirical Cluster Tree mutual-reachability MSTs.
- **`Bound` Primitives**:
  - `Aabb` (axis-aligned hyper-rectangle: `min`, `max`, `min_dist_point`, `max_dist_point`, `min_dist_aabb`, `max_dist_aabb`, union `|`, containment).
  - `Ball` (center + radius, triangle-inequality `min_dist` / `max_dist`).
- **`DisjointSet` (`dsu`)**:
  - Flat `Vec<u32>` Union-Find with path halving/compression and union by rank/size for Dual-Tree Borůvka EMST.

### 2. Metric & Spatial Trees (Implement `MetricTree`)
- **`KdTree` (`kdtree`)**:
  - Axis-aligned binary space-partitioning tree for $\mathbb{R}^d$ ($L_p$ metrics).
  - Splitting rules: `SlidingMidpoint` (default—guarantees bounded aspect ratio and prevents degenerate splits on clustered data) and `Median` (guarantees $O(\log n)$ height).
  - Configurable `leaf_size` (default `16`–`32`), per-node tight `Aabb` (optionally storing cached `furthest_descendant_dist`), exact single-tree and dual-tree k-NN, fixed-radius queries, and fast EMST for low-to-moderate dimensions.
- **`CoverTree` (`covertree`)**:
  - General metric-space tree (works for *any* metric satisfying the triangle inequality; complexity scales with intrinsic doubling dimension / expansion constant $c$, not ambient $d$).
  - Implement the **Simplified / Nearest-Ancestor Cover Tree** (Izbicki & Shelton 2015, refining Beygelzimer–Kakade–Langford 2006) with configurable scale base $b > 1$ (default $b = 1.3$ or $2.0$):
    - **Nesting**: Every node at scale $i$ is also represented at scale $i - 1$ (implicitly via single-node-per-point compressed representation).
    - **Covering**: For every child $c$ of parent $p$ at level $i$, $d(p, c) \le b^i$.
    - **Separation**: For distinct sibling/level-$i$ nodes $p, q$, $d(p, q) > b^i$.
    - **Nearest-Ancestor Invariant**: Every descendant $q$ of $p$ is closer to $p$ than to any sibling of $p$.
  - Store cached `max_dist` (exact furthest descendant distance $\le \frac{b}{b-1} b^i$) per node for tighter pruning than the worst-case geometric series bound.
  - Support bulk construction, dynamic insertion/deletion (for 1-parameter time-varying metric spaces), and $O(n)$ flat arena / vEB compaction for fast read-only dual-tree passes.
- **`QuadTree` (`quadtree`, with optional 3D `OctTree`)**:
  - Arena-allocated 2D (and optionally 3D) hierarchical bounding-box tree built via in-place quadrant partitioning (`partition_in_place` by $y$ then $x$, configurable `leaf_size` and `max_depth`).
  - Stores per-node `BBox`, point slice, `count` / total `mass`, and `center_of_mass` (multipole summary) so the same tree supports:
    - Exact 2D/3D range, box-intersection, and k-NN queries (and dual-tree traversal).
    - Fast $O(n \log n)$ **Barnes-Hut N-body repulsive force evaluation** ($\theta$-MAC opening criterion `side / dist < theta`), directly powering downstream force-directed graph layouts.

### 3. Generic Dual-Tree Engine & Fast EMST (`dual_tree`, `emst`)
- **`MetricTree` Trait**:
  - Exposes `root() -> NodeId`, `children(node)`, `is_leaf(node)`, `point_slice(node) -> &[PointId]`, `num_descendants(node)`, `furthest_descendant_dist(node)`, `min_distance(q_node, r_node)`, `max_distance(q_node, r_node)`, and `min_distance_point(node, pt)`.
- **`DualTreeRule` Trait & Pluggable `Traverser`**:
  - `base_case(q_pt, r_pt) -> f64`
  - `score(q_node, r_node) -> f64` (returns `f64::INFINITY` to prune)
  - `rescore(q_node, r_node, old_score) -> f64` (cheap re-check against tightened bounds before descending)
  - Traversers: **Depth-First** (lowest memory, great for EMST & radius search), **Best-First / Priority-Queue** (optimal node visits for k-NN), and **Breadth-First / Level-Synchronous** (natural for CoverTree).
- **Dual-Tree Algorithms**:
  - **All-$k$-NN & Bichromatic $k$-NN** (exact, plus optional $\epsilon$-approximate pruning factor).
  - **Fixed-Radius / $\epsilon$-Ball Neighbor Graph** (monochromatic & bichromatic, returning CSR arrays).
  - **Fast EMST via Dual-Tree Borůvka** (March, Ram & Gray, KDD 2010):
    - Maintains a `DisjointSet` across $O(\log n)$ Borůvka rounds until 1 component remains (or disconnected components stabilize).
    - Caches a per-node `component_id: u32` (equal to the shared DSU root when all descendants of a node belong to the same component, else `UNMIXED`), enabling immediate subtree pruning whenever `q_comp == r_comp != UNMIXED` or `min_dist(q, r) >= bound(q)`.
    - Supports both **Euclidean/Metric MST** (defaulting to `KdTree` for low-$d$ Euclidean and `CoverTree` for high-$d$ / general metrics) and **Mutual-Reachability EMST** (for HDBSCAN / `clustertree`).
  - **Kernel Density / Barnes-Hut Dual-Tree Sums** (optional extension for kernel filtrations & N-body).

### 4. Ordered 1D & Interval Index Trees (`segment_tree`, `btree`)
- **`SegmentTree` (`segment_tree`)**:
  - Iterative bottom-up flat array layout ($2n$ storage, Ai.Cash / Al.Cash style, zero recursion overhead, $O(n)$ build, $O(\log n)$ query/update):
    - **Monoid Segment Tree**: associative range queries (`sum`, `min`, `max`, `argmin`, `argmax`) with point updates and optional lazy propagation for range-add / range-assign updates.
    - **Interval Stabbing & Range Membership Tree**: indexes a sorted array of endpoints and point coordinates into elementary intervals to answer stabbing queries (all intervals containing $x$) and interval range queries (all point indices in $[l, r]$) in $O(\log n + m)$ time—serving multiscale `mapper` covers and 1D filter functions.
- **`BTree` (`btree`)**:
  - Cache-line-aligned arena B-tree with configurable branching factor $B$ (tuned to 64-byte cache lines) and **bulk-loading** from sorted arrays.
  - Supports **order-statistic augmentation** (`subtree_size` per child) for $O(\log_B n)$ `rank(key)`, `select(i)`, predecessor/successor, and vectorized batch range scans.
  - Supports **Morton (Z-order) / Hilbert space-filling curve keys** for fast dynamic 2D/3D spatial range queries and streaming point insertion/deletion alongside static `KdTree` / `QuadTree`.

---

## Proposed Layered Module DAG

Keep both the Rust crate and Python package strictly acyclic (lower layers never import higher layers):

### Rust Core (`crates/spatial_trees-core/src/`)
1. **Layer 0 (Primitives)**: `types.rs`, `metrics.rs`, `bounds.rs`, `dsu.rs`, `veb.rs` (vEB index permutation helper)
2. **Layer 1 (Tree Traits & Concrete Trees)**: `tree.rs` (`MetricTree` trait), `kdtree.rs`, `covertree.rs`, `quadtree.rs`, `segment_tree.rs`, `btree.rs`
3. **Layer 2 (Dual-Tree Engine & Algorithms)**: `dual_tree/mod.rs`, `dual_tree/traverser.rs`, `dual_tree/knn.rs`, `dual_tree/radius.rs`, `dual_tree/emst.rs`, `dual_tree/barnes_hut.rs`

### Python Surface (`src/spatial_trees/`) — Update `pyproject.toml` `import-linter` layers to match
```toml
layers = [
    "spatial_trees.emst",
    "spatial_trees.dual_tree",
    "spatial_trees.kdtree | spatial_trees.covertree | spatial_trees.quadtree | spatial_trees.segment_tree | spatial_trees.btree",
    "spatial_trees.types",
    "spatial_trees.utility",
]
```

---

## Prior Local Code & Design References (Read-Only Context)

When designing data structures or verifying domain conventions, you may inspect these existing local repositories for algorithms, design notes, and edge-case lessons (translate ideas cleanly into idiomatic Rust 2024 + typed Python—do **not** copy legacy C++03/Rcpp boilerplate):

- `/Users/mpiekenbrock/emst_notes/emst.tex` — Dual-tree design philosophy, WSPD comparison, pointer-vs-contiguous vEB layout strategy, Dual-Tree Borůvka EMST, and kernel filtration motivation.
- `/Users/mpiekenbrock/nbody/src/lib.rs` — Existing Rust arena-allocated `Quadtree` (`NodeId = u32`, `NULL_NODE`, `BBox` bit-or union, `partition_in_place`).
- `/Users/mpiekenbrock/covertree/inst/include/covertree/covertree.hpp` — Earlier C++14 Cover Tree invariants, k-NN query logic, and level separation rules.
- `/Users/mpiekenbrock/mapper/src/SegmentTree.h` & `SegmentTree.cpp` — Bottom-up array-backed interval-endpoint `SegmentTree` (Codeforces 18051 layout) for point-in-interval queries.
- `/Users/mpiekenbrock/clustertree/src/` (`kd_split.cpp`, `metrics.h`, `union_find.h`) — Sliding-midpoint k-d tree splitting, mutual reachability, and MST conventions.
- `/Users/mpiekenbrock/TDA/DualTreeGH.tex` — Downstream topological context motivating dual-tree distance bounds.
- `/Users/mpiekenbrock/veb/veb.py` — Notes on van Emde Boas recursive layout/indexing.

---

## Phased Implementation Roadmap

Build incrementally; every phase must pass `just check` (Rust fmt, Clippy `-D warnings`, core tests, `wasm32-unknown-unknown` check, Ruff, Pyrefly, `import-linter`, `complexipy`, pytest) before starting the next:

1. **Phase 1 — Core Primitives & `KdTree`**:
   - Implement `types`, `metrics`, `bounds`, `dsu`, `MetricTree` trait, and `KdTree` (sliding-midpoint + median split) in `spatial_trees-core`.
   - Expose `KdTree` (`query_knn`, `query_radius`) in `spatial_trees-py` and `src/spatial_trees/kdtree.py`.
   - Add brute-force $O(n^2)$ oracle tests + degenerate-input tests ($n \in \{0, 1, 2\}$, duplicates, collinear, $d \in \{1, 2, 3, 8\}$).
2. **Phase 2 — Generic Dual-Tree Engine & Fast EMST**:
   - Implement `dual_tree` (`DualTreeRule`, DFS + Best-First traversers, monochromatic/bichromatic `knn`, `radius_graph` returning CSR, and **Dual-Tree Borůvka EMST** + mutual-reachability EMST).
   - Verify exact equivalence against brute-force Prim/Kruskal oracle and assert non-trivial pruning counts (zero false prunes).
3. **Phase 3 — `CoverTree` (Arbitrary Metric Spaces)**:
   - Implement Simplified Nearest-Ancestor `CoverTree` with cached `max_dist`, dynamic insert/delete, arena compaction, and `MetricTree` trait impl.
   - Verify structural invariants (nesting, covering, separation, nearest-ancestor, `max_dist` tightness) and plug into `dual_tree` (`knn`, `radius`, `emst`) across Euclidean, $L_1$, $L_\infty$, Cosine, and precomputed distance matrices.
4. **Phase 4 — `QuadTree` & Barnes-Hut N-Body**:
   - Implement arena-allocated `QuadTree` (2D, optionally 3D `OctTree`) with `MetricTree` impl plus multipole center-of-mass summaries and $O(n \log n)$ Barnes-Hut force evaluation.
   - Verify exact range/k-NN vs. brute-force oracle and Barnes-Hut force convergence as $\theta \to 0$.
5. **Phase 5 — `SegmentTree` & `BTree`**:
   - Implement iterative bottom-up `SegmentTree` (monoid range aggregate + lazy range updates + interval-endpoint stabbing/range index).
   - Implement cache-conscious arena `BTree` (bulk load, order-statistic `rank`/`select`, range scan, Morton/Z-order spatial key support).
   - Verify against naive linear scan oracles over randomized operation sequences.
6. **Phase 6 — vEB Compaction, WASM Bindings, Benchmarks, & Docs**:
   - Add $O(n)$ vEB contiguous arena compaction pass for static `KdTree`/`CoverTree` and benchmark dual-tree EMST/k-NN speedup.
   - Expose core trees in `crates/spatial_trees-wasm` and author mathematical family guides in `docs/` per `.agents/rules/documentation-guides.md`.

---

## Required Mathematical & Algorithmic Invariant Tests

Always verify invariants using standard Python loops (no `@pytest.mark.parametrize`) and Rust unit tests (`cargo test -p spatial_trees-core`):

- **Exactness Against Brute-Force Oracle**: For $n \le 250$, `kNN`, `radius_graph`, and `emst` across `KdTree`, `CoverTree`, and `QuadTree` must match naive $O(n^2)$ results identically (distances within `1e-12`, valid tie-breaking for equidistant points).
- **Pruning Soundness**: Dual-tree traversals must produce identical outputs with pruning enabled vs. disabled, while strictly reducing base-case distance evaluations on structured/clustered inputs.
- **CoverTree Structural Invariants**: After every build or dynamic insert/delete sequence, assert covering ($d(p, c) \le b^i$), sibling separation ($d(c_1, c_2) > b^i$), and `max_dist >= max_{q in subtree(p)} d(p, q)`.
- **EMST Graph Invariants**: For $n \ge 1$, output has exactly $n - 1$ edges, forms a single connected acyclic tree, minimizes total edge weight against Kruskal/Prim oracle, and satisfies the cycle property on sampled non-tree edges.
- **Order & Interval Tree Invariants**: `SegmentTree` range queries, lazy updates, and interval stabbing match naive linear scans; `BTree` preserves sorted order, node occupancy bounds, and exact `rank`/`select` bijections (`select(rank(x)) == x`).
- **Degenerate & Boundary Cases**: Explicitly test $n = 0$, $n = 1$, all-identical points, $k > n$, $r = 0$, $r = \infty$, negative coordinates, and `int64`/`float32`/`float64` inputs.

