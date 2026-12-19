---
hide:
  - toc
---

# Tree Comparison

--8<-- "docs/_includes/attribution.html"

The matrix below summarizes practical dimensionality, metric compatibility, dynamic updates, dual-tree support, supported queries, and vEB compaction across every tree index in `spatial_trees`.

| Tree                                                   |    Dim     |     Metric      |              Dyn               |             Dual              |            $k$-NN             |      $\varepsilon$-Ball       |             Range             |              vEB              |
| :----------------------------------------------------- | :--------: | :-------------: | :----------------------------: | :---------------------------: | :---------------------------: | :---------------------------: | :---------------------------: | :---------------------------: |
| [KdTree][spatial_trees.kdtree.KdTree]                   | $d \le 16$ | $\mathcal{L}_p$ |  <span class="mt-no">✗</span>  | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> |
| [CoverTree][spatial_trees.covertree.CoverTree]          | low $d_D$  |  $\mathcal{M}$  | <span class="mt-yes">✓</span>  | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span>  | <span class="mt-no">✗</span>  |
| [GreedyTree][spatial_trees.greedy_tree.GreedyTree]      | low $d_D$  |  $\mathcal{M}$  |  <span class="mt-no">✗</span>  | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span>  | <span class="mt-yes">✓</span> |
| [SplitTree][spatial_trees.split_tree.SplitTree]         | $d \le 12$ | $\mathcal{L}_p$ |  <span class="mt-no">✗</span>  | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> |
| [QuadTree][spatial_trees.quadtree.QuadTree]             |  $d = 2$   | $\mathcal{L}_2$ |  <span class="mt-no">✗</span>  | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span>  |
| [SpatialBTree][spatial_trees.btree.SpatialBTree]        |  $d = 2$   | $\mathcal{B}_2$ | <span class="mt-yes">✓</span>  | <span class="mt-no">✗</span>  | <span class="mt-no">✗</span>  | <span class="mt-no">✗</span>  | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span>  |
| [BTree][spatial_trees.btree.BTree]                      |  $d = 1$   |      $\le$      | <span class="mt-yes">✓</span>  | <span class="mt-no">✗</span>  | <span class="mt-no">✗</span>  | <span class="mt-no">✗</span>  | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span>  |
| [SegmentTree][spatial_trees.segment_tree.SegmentTree]   |  $d = 1$   |    $\oplus$     | <span class="mt-part">~</span> | <span class="mt-no">✗</span>  | <span class="mt-no">✗</span>  | <span class="mt-no">✗</span>  | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span>  |
| [IntervalTree][spatial_trees.segment_tree.IntervalTree] |  $d = 1$   |      $\le$      |  <span class="mt-no">✗</span>  | <span class="mt-no">✗</span>  | <span class="mt-no">✗</span>  | <span class="mt-no">✗</span>  | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span>  |


**Legend**

- **Dim**: ambient dimension $d$, or intrinsic [doubling dimension](https://en.wikipedia.org/wiki/Doubling_space) $d_D$.
- **Metric**: $\mathcal{L}_p$ coordinate Minkowski norms ($L_1, L_2, L_\infty, L_p$); $\mathcal{L}_2$ planar Euclidean; $\mathcal{M}$ arbitrary metric space (including angular/cosine, haversine, Hamming, Canberra, Jaccard, Jensen–Shannon, Hellinger, and precomputed matrices); $\mathcal{B}_2$ planar axis-aligned boxes over Morton keys; $\le$ totally ordered 1D keys or intervals; $\oplus$ associative monoid on fixed-length index arrays.
- **Dyn**: <span class="mt-yes">✓</span> dynamic `insert`/`remove`; <span class="mt-part">~</span> in-place point and lazy range updates on fixed length $n$; <span class="mt-no">✗</span> static after build.
- **Dual**: implements `MetricTree` for [dual-tree](dual_tree.md) $k$-NN, radius graphs, and [MST](mst.md).
- **Range**: axis-aligned box queries (`query_box`), 1D key range scans (`range_scan`), index range folds (`query`), or interval overlap/stabbing (`query_overlap`, `stab`).
- **vEB**: supports $O(n)$ cache-oblivious [van Emde Boas](../glossary.md#veb-layout) compaction (`layout="veb"`).

??? info "Strengths, weaknesses, and selection notes"
    - **[KdTree](kdtree.md)**: Fastest option for low-to-moderate Euclidean/$L_p$ point clouds ($d \le 16$) and Dual-Tree Borůvka MST; degrades in high ambient dimension and cannot index non-$L_p$ or precomputed spaces.
    - **[CoverTree](covertree.md)**: Scales with intrinsic doubling dimension $d_D$ rather than ambient $d$, supports dynamic updates, and indexes cosine or precomputed distance matrices; higher constant overhead than `KdTree` in 2D/3D.
    - **[GreedyTree](greedy_tree.md)**: Minimal $2n - 1$ binary ball tree reusing parent center distances on left descents; directly exposes exact greedy permutations, nested $r$-nets (`prefix_net` / `net_at_radius`), and $(1 + \varepsilon)$-approximate search.
    - **[SplitTree](split_tree.md)**: Worst-case $O(d n \log n)$ fair-split tree bisecting each node's longest AABB side; exposes exact per-node `enclosing_radius` and backs linear-size [well-separated pair decompositions](wspd.md) for closest pairs, $t$-spanners, approximate diameter, and approximate/exact MST.
    - **[QuadTree](quadtree.md)**: Unifies exact 2D box/$k$-NN/radius/MST queries with $O(n \log n)$ order-0, order-2, and custom [Barnes-Hut kernel sums](kernel_sums.md); restricted to $\mathbb{R}^2$.
    - **[SpatialBTree](btree.md)**: Maintains strict B-tree balance under streaming 2D insertions/removals with exact `query_box` scans via Morton sub-box splitting; requires a bounding domain and does not support $k$-NN or MST.
    - **[BTree](btree.md)**: Cache-friendly high-fanout 1D index with exact $O(\log_B n)$ order statistics (`rank`, `select`, `predecessor`, `successor`, `count_range`) and single or batched `range_scan`.
    - **[SegmentTree](segment_tree.md)**: Flat $2 \cdot \text{cap}$ binary heap unifying D. T. Lee's $2m - 1$ elementary-interval skeleton (closed/open/point `stab`, `stab_count`, `measure`, `n_components`, semi-dynamic `insert`/`remove`, 2D Klee area/perimeter) with Al.Cash associative folds, lazy `range_add`/`range_assign`, and $O(\log N)$ tree-descent search.
    - **[IntervalTree](interval_tree.md)**: Centered $O(m)$-space tree storing each closed interval $[a_k, b_k]$ once for $O(\log m + k)$ stabbing, overlap, and 1D cover-pullback membership (`interval_points`).
