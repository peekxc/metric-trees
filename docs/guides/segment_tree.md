---
hide:
  - toc
---

# Segment Trees

--8<-- "docs/_includes/attribution.html"

A [segment tree](https://en.wikipedia.org/wiki/Segment_tree)[^1][^2] over endpoints $E = \{e_0 < e_1 < \dots < e_{m-1}\} \subset \mathbb{R}$ is a balanced binary tree $\mathcal{T}(E)$ whose leaves are the $2m - 1$ elementary intervals

$$
[e_0, e_0],\; (e_0, e_1),\; [e_1, e_1],\; \dots,\; (e_{m-2}, e_{m-1}),\; [e_{m-1}, e_{m-1}].
$$

For each node $v \in \mathcal{T}(E)$, let $S_v$ denote the union of the elementary intervals in its subtree, and let $p(v)$ denote its parent. An interval $I$ with endpoints in $E$ is stored at every node $v \in \mathcal{T}(E)$ satisfying

$$
S_v \subseteq I \quad \text{and} \quad S_{p(v)} \not\subseteq I.
$$

Any point $x \in I$ meets exactly one stored copy of $I$ along its root-to-leaf path in $\mathcal{T}(E)$. Storing $\mathcal{T}(E)$ in a flat power-of-two array lets [SegmentTree][spatial_trees.segment_tree.SegmentTree] serve both elementary-interval queries (D. T. Lee[^2]) and iterative lazy range queries (Al.Cash[^3]).

??? info "Canonical cover"
    The nodes storing an interval $I$ form its *canonical cover*

    $$
    \mathcal{C}(I) = \{\, v \in \mathcal{T}(E) : S_v \subseteq I \text{ and } S_{p(v)} \not\subseteq I \,\},
    $$

    which partitions $I$ into at most $2\lceil \log_2(2m - 1) \rceil$ disjoint spans. For any query point $x \in [e_0, e_{m-1}]$ with root-to-leaf path $\mathcal{P}(x) \subseteq \mathcal{T}(E)$,

    $$
    x \in I \iff \bigl|\mathcal{P}(x) \cap \mathcal{C}(I)\bigr| = 1.
    $$

## Intervals and measure

A tree built with [SegmentTree.from_intervals][spatial_trees.segment_tree.SegmentTree.from_intervals] or [SegmentTree.from_endpoints][spatial_trees.segment_tree.SegmentTree.from_endpoints] assigns width $0$ to point leaves $[e_i, e_i]$ and width $e_{i+1} - e_i$ to open leaves $(e_i, e_{i+1})$. Closed (`"both"`), half-open (`"left"`, `"right"`), open (`"neither"`), and point intervals $[a, a]$ preserve exact boundary membership while yielding exact Lebesgue measure.

```python exec="on" source="material-block" session="seg-geom"
import numpy as np
from spatial_trees import SegmentTree

intervals = np.array([[1.0, 3.0], [3.0, 5.0], [3.0, 3.0], [6.0, 8.0]])
st = SegmentTree.from_intervals(intervals, closed="both")
print(f"leaves={len(st)}, stab(3.0)={st.stab(3.0).tolist()}, depth(3.0)={st.stab_count(3.0):.0f}")
print(f"measure={st.measure():.2f}, comps={st.n_components()}, max_depth={st.max_depth()}")
```

The diagram below pairs the input intervals and their elementary partition $E$ (left, with the union support highlighted along the axis) against the binary tree $\mathcal{T}(E)$ (right, with color-coded dots marking each interval's canonical cover nodes).

```python exec="on" html="1" session="seg-geom"
from spatial_trees import to_svg  # markdown-exec: hide

print(to_svg(st, width=720, height=280))
```

Intervals whose endpoints belong to `st.endpoints` can be inserted and removed in $O(\log m)$ time, and `measure(low, high)` clips any query window $[l, h]$ against the open leaves.

```python exec="on" source="material-block" session="seg-geom"
st.remove(2)  # remove [3, 3]
st.remove(0)  # remove [1, 3]
print(f"after removals: measure={st.measure():.2f}, sub[3.5, 7.0]={st.measure(3.5, 7.0):.2f}")
```

Sweeping a vertical line across $x$-coordinates while maintaining active $y$-intervals in a 1D segment tree computes the union area (Klee's measure) and union perimeter of axis-aligned 2D rectangles in $O(n \log n)$ time via [union_area_2d][spatial_trees.segment_tree.union_area_2d] and [union_perimeter_2d][spatial_trees.segment_tree.union_perimeter_2d].

```python exec="on" source="material-block" session="seg-geom"
from spatial_trees import union_area_2d, union_perimeter_2d

rects = np.array([[0.0, 0.0, 2.0, 2.0], [1.0, 1.0, 3.0, 3.0], [3.0, 1.0, 4.0, 3.0]])
print(f"union area={union_area_2d(rects):.2f}, perimeter={union_perimeter_2d(rects):.2f}")
```

## Range queries

A tree built directly from a 1D array treats each index $i$ as a unit interval $[i, i + 1)$. Queries support `"sum"`, `"min"`, `"max"`, `"argmin"`, and `"argmax"` alongside lazy `range_add`, `range_assign`, and $O(\log n)$ tree-descent search (`find_first_ge`, `prefix_lower_bound`).

=== "Sum"

    ```python exec="on" source="material-block" session="seg-ops-sum"
    from spatial_trees import SegmentTree

    t = SegmentTree([3.0, -1.0, 5.0, 2.0, 8.0, 1.0, -4.0, 6.0], op="sum")
    t.range_add(1, 5, 2.0)
    t[5:7] = 4.0
    print("array:", t.to_array(), "sum[0:8]=", t.query(0, 8))
    print("prefix_lower_bound(15.0):", t.prefix_lower_bound(15.0))
    ```

=== "Min"

    ```python exec="on" source="material-block" session="seg-ops-min"
    from spatial_trees import SegmentTree

    t = SegmentTree([3.0, -1.0, 5.0, 2.0, 8.0, 1.0, -4.0, 6.0], op="min")
    print("min[0:5]:", t.query(0, 5), "min[0:8]:", t.query(0, 8))
    t.range_add(5, 8, 6.0)
    print("after range_add(5, 8, 6): min[0:8]=", t.query(0, 8))
    ```

=== "Max"

    ```python exec="on" source="material-block" session="seg-ops-max"
    from spatial_trees import SegmentTree

    t = SegmentTree([3.0, -1.0, 5.0, 2.0, 8.0, 1.0, -4.0, 6.0], op="max")
    print("max[0:8]:", t.query(0, 8), "first >= 7.0:", t.find_first_ge(0, 8, 7.0))
    t[2:6] = 4.0
    print("after assign[2:6]=4: max[0:8]=", t.query(0, 8))
    ```

=== "ArgMin"

    ```python exec="on" source="material-block" session="seg-ops-argmin"
    from spatial_trees import SegmentTree

    t = SegmentTree([4.0, 1.5, 6.0, 1.5, 9.0, 2.0], op="argmin")
    print("argmin[0:6]:", t.query_arg(0, 6))
    t.range_add(0, 2, 5.0)
    print("after range_add(0, 2, 5):", t.query_arg(0, 6))
    ```

=== "ArgMax"

    ```python exec="on" source="material-block" session="seg-ops-argmax"
    from spatial_trees import SegmentTree

    t = SegmentTree([4.0, 1.5, 6.0, 1.5, 9.0, 2.0], op="argmax")
    print("argmax[0:6]:", t.query_arg(0, 6))
    t[2:5] = 3.0
    print("after assign[2:5]=3:", t.query_arg(0, 6))
    ```

??? info "Segment tree vs. interval tree"
    A [SegmentTree][spatial_trees.segment_tree.SegmentTree] splits each interval across its
    $O(\log m)$ covering nodes ($O(n \log m)$ space when storing interval IDs, $O(m)$ space
    for counts, measure, and lazy fields), supporting $O(\log m)$ stabbing counts, $O(1)$ union
    measure and connected components, semi-dynamic updates over fixed endpoints, and lazy
    range queries. An [IntervalTree](interval_tree.md) stores each interval once in $O(m)$
    space for static stabbing and overlap reporting without splitting intervals.

## Operations

| Name | Operation | Function |
|---|---|---|
| Construct | Build array or elementary-interval tree | [SegmentTree][spatial_trees.segment_tree.SegmentTree] / [from_intervals][spatial_trees.segment_tree.SegmentTree.from_intervals] |
| Interval updates | Insert or remove endpoint-aligned intervals | [insert][spatial_trees.segment_tree.SegmentTree.insert] / [remove][spatial_trees.segment_tree.SegmentTree.remove] |
| Stabbing and measure | Query `stab`, `stab_count`, `measure`, `n_components`, `max_depth` | [stab][spatial_trees.segment_tree.SegmentTree.stab] / [measure][spatial_trees.segment_tree.SegmentTree.measure] |
| Range queries and updates | Fold ranges and apply lazy `range_add` / `range_assign` | [query][spatial_trees.segment_tree.SegmentTree.query] / [range_add][spatial_trees.segment_tree.SegmentTree.range_add] |
| Tree-descent search | Find first leaf $\ge v$ or prefix-sum lower bound | [find_first_ge][spatial_trees.segment_tree.SegmentTree.find_first_ge] / [prefix_lower_bound][spatial_trees.segment_tree.SegmentTree.prefix_lower_bound] |
| 2D sweep helpers | Compute rectangle union area and perimeter | [union_area_2d][spatial_trees.segment_tree.union_area_2d] / [union_perimeter_2d][spatial_trees.segment_tree.union_perimeter_2d] |

## Interactive explorer

<div data-segment-tree-widget>
  <div class="sp-loading">Loading WebAssembly...</div>
</div>

<script type="module" src="../../javascripts/segment-tree-widget.js"></script>

[^1]: Bentley, J. L. (1977). *Solutions to Klee's rectangle problems*. Technical Report, Carnegie Mellon University.
[^2]: Lee, D. T. (2004). *Interval, Segment, Range, and Priority Search Trees*. In *Handbook of Data Structures and Applications*, Ch. 18, CRC Press.
[^3]: Bacherikov, O. (`Al.Cash`, 2015). *Efficient and easy segment trees*. Codeforces Blog #18051.
