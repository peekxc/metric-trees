---
hide:
  - toc
---

# Tree Comparison

The matrix below summarizes space complexity, practical dimensionality, metric compatibility, and supported operations across every tree index in `metric_trees`.

| Tree | Space | Dim | Metric | Dyn | Dual | $k$-NN | $\varepsilon$-Ball | Range | vEB | Extra |
|---|---:|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| [KdTree][metric_trees.kdtree.KdTree] | $O(n)$ | $d \le 16$ | $\mathcal{L}_p$ | <span class="mt-no">✗</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span> | <span class="mt-yes">✓</span> | EMST |
| [CoverTree][metric_trees.covertree.CoverTree] | $O(n)$ | low $d_D$ | $\mathcal{M}$ | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | EMST |
| [GreedyTree][metric_trees.greedy_tree.GreedyTree] | $O(n)$ | low $d_D$ | $\mathcal{M}$ | <span class="mt-no">✗</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span> | <span class="mt-yes">✓</span> | $r$-nets, $(1{+}\varepsilon)$ |
| [QuadTree][metric_trees.quadtree.QuadTree] | $O(n)$ | $d = 2$ | $\mathcal{L}_2$ | <span class="mt-no">✗</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span> | Kernel sums |
| [SpatialBTree][metric_trees.btree.SpatialBTree] | $O(n)$ | $d = 2$ | $\mathcal{B}_2$ | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span> | Morton keys |
| [BTree][metric_trees.btree.BTree] | $O(n)$ | $d = 1$ | $\le$ | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span> | `rank`/`select` |
| [SegmentTree][metric_trees.segment_tree.SegmentTree] | $O(n)$ | $d = 1$ | $\oplus$ | <span class="mt-part">~</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span> | Lazy folds |
| [IntervalTree][metric_trees.segment_tree.IntervalTree] | $O(m)$ | $d = 1$ | $\le$ | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span> | Stabbing |

**Legend**

- **Dim**: ambient dimension $d$, or intrinsic [doubling dimension](https://en.wikipedia.org/wiki/Doubling_space) $d_D$.
- **Metric**: $\mathcal{L}_p$ coordinate Minkowski norms ($L_1, L_2, L_\infty, L_p$); $\mathcal{L}_2$ planar Euclidean; $\mathcal{M}$ arbitrary metric space (including cosine and precomputed matrices); $\mathcal{B}_2$ planar axis-aligned boxes over Morton keys; $\le$ totally ordered 1D keys or intervals; $\oplus$ associative monoid on fixed-length index arrays.
- **Dyn**: <span class="mt-yes">✓</span> dynamic `insert`/`remove`; <span class="mt-part">~</span> in-place point and lazy range updates on fixed length $n$; <span class="mt-no">✗</span> static after build.
- **Dual**: implements `MetricTree` for [dual-tree](dual_tree.md) $k$-NN, radius graphs, and [EMST](emst.md).
- **Range**: axis-aligned box queries (`query_box`), 1D key range scans (`range_scan`), index range folds (`query`), or interval overlap/stabbing (`query_overlap`, `stab`).
- **vEB**: supports $O(n)$ cache-oblivious [van Emde Boas](../glossary.md#veb-layout) compaction (`layout="veb"`).

??? info "Strengths, weaknesses, and selection notes"
    - **[KdTree](kdtree.md)**: Fastest option for low-to-moderate Euclidean/$L_p$ point clouds ($d \le 16$) and Dual-Tree Borůvka EMST; degrades in high ambient dimension and cannot index non-$L_p$ or precomputed spaces.
    - **[CoverTree](covertree.md)**: Scales with intrinsic doubling dimension $d_D$ rather than ambient $d$, supports dynamic updates, and indexes cosine or precomputed distance matrices; higher constant overhead than `KdTree` in 2D/3D.
    - **[GreedyTree](greedy_tree.md)**: Minimal $2n - 1$ binary ball tree reusing parent center distances on left descents; directly exposes exact greedy permutations, nested $r$-nets (`prefix_net` / `net_at_radius`), and $(1 + \varepsilon)$-approximate search.
    - **[QuadTree](quadtree.md)**: Unifies exact 2D box/$k$-NN/radius/EMST queries with $O(n \log n)$ order-0, order-2, and custom [Barnes-Hut kernel sums](kernel_sums.md); restricted to $\mathbb{R}^2$.
    - **[SpatialBTree](btree.md)**: Maintains strict B-tree balance under streaming 2D insertions/removals with exact `query_box` scans via Morton sub-box splitting; requires a bounding domain and does not support $k$-NN or EMST.
    - **[BTree](btree.md)**: Cache-friendly high-fanout 1D index with exact $O(\log_B n)$ order statistics (`rank`, `select`, `predecessor`, `successor`) and CSR `batch_range_scan`.
    - **[SegmentTree](segment_tree.md)**: Zero-recursion $2n$ heap for $O(\log n)$ associative folds (`sum`, `min`, `max`, `argmin`, `argmax`) with lazy `range_add` and `range_assign`; operates on fixed-length array indices.
    - **[IntervalTree](interval_tree.md)**: Centered $O(m)$-space tree storing each closed interval $[a_k, b_k]$ once for $O(\log m + k)$ stabbing, overlap, and 1D cover-pullback membership (`interval_points`).
