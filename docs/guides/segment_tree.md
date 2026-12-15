# Segment Trees

A [segment tree](https://en.wikipedia.org/wiki/Segment_tree) is a complete binary heap stored in a contiguous array over a sequence $a_0, \dots, a_{n-1}$ indexed by $\{0, \dots, n - 1\}$. Each node covers a dyadic half-open index interval $[\ell, r)$ and caches an associative fold

$$
Q(\ell, r) = \bigoplus_{i = \ell}^{r - 1} a_i,
$$

allowing arbitrary range queries, point updates, and lazy range additions or assignments in $O(\log n)$ time and $O(n)$ space without recursion.

## Range aggregates and lazy updates

Construct a [SegmentTree][metric_trees.segment_tree.SegmentTree] with one of five built-in associative operations (`"sum"`, `"min"`, `"max"`, `"argmin"`, `"argmax"`).

```python exec="on" source="material-block" session="seg"
import numpy as np
from metric_trees import SegmentTree

vals = np.array([3.0, -1.0, 5.0, 2.0, 8.0, 1.0, -4.0, 6.0])
seg = SegmentTree(vals, op="sum")
print(f"total={seg[0:8]}, slice[2:6]={seg[2:6]}")
```

Range additions (`range_add`) and range assignments (`range_assign`, or slice assignment `seg[l:r] = v`) compose lazily at internal nodes in $O(\log n)$ time.

```python exec="on" source="material-block" session="seg"
seg.range_add(1, 5, 2.0)
seg[5:7] = 4.0
print("after lazy updates:", seg.to_array(), "sum[0:8]=", seg.query(0, 8))
```

For `"argmin"` and `"argmax"`, [SegmentTree.query_arg][metric_trees.segment_tree.SegmentTree.query_arg] returns both the extremal value and the smallest zero-based achieving index.

=== "Minimum and index"

    ```python exec="on" source="material-block" session="seg-arg"
    from metric_trees import SegmentTree

    arr = [4.0, 1.5, 6.0, 1.5, 9.0, 2.0]
    t_min = SegmentTree(arr, op="argmin")
    print("argmin[0:6]:", t_min.query_arg(0, 6))
    t_min.range_add(0, 2, 5.0)
    print("after range_add(0, 2, 5):", t_min.query_arg(0, 6))
    ```

=== "Maximum and index"

    ```python exec="on" source="material-block" session="seg-arg"
    t_max = SegmentTree(arr, op="argmax")
    print("argmax[0:6]:", t_max.query_arg(0, 6))
    t_max[2:5] = 3.0
    print("after assign[2:5]=3:", t_max.query_arg(0, 6))
    ```

## Visual inspection

Calling [to_svg][metric_trees.display.to_svg] renders the connected binary heap—labeling each node with its 1-indexed heap slot, covered range $[\ell, r)$, and cached aggregate—beside the leaf array bar chart.

```python exec="on" html="1" session="seg"
from metric_trees import to_svg  # markdown-exec: hide

print(to_svg(seg, width=720, height=270))
```

??? info "Segment tree vs. interval tree"
    A [SegmentTree][metric_trees.segment_tree.SegmentTree] maintains dynamic associative
    aggregates over a fixed-length indexed array ($O(n)$ space, $O(\log n)$ point and lazy
    range updates). To index a collection of closed coordinate intervals $[a_k, b_k]$ for
    point-stabbing and overlap queries in $O(m)$ space, use
    [IntervalTree](interval_tree.md) instead.

## Operations

| Name | Operation | Function |
|---|---|---|
| Construct | Build $O(n)$ flat heap for associative range folds | [SegmentTree][metric_trees.segment_tree.SegmentTree] |
| Range query | Fold $[\ell, r)$ in $O(\log n)$ time | [SegmentTree.query][metric_trees.segment_tree.SegmentTree.query] |
| Extremum with index | Return value and achieving index for `argmin`/`argmax` | [SegmentTree.query_arg][metric_trees.segment_tree.SegmentTree.query_arg] |
| Batch queries | Evaluate an `(m, 2)` array of ranges | [SegmentTree.query_batch][metric_trees.segment_tree.SegmentTree.query_batch] |
| Lazy range updates | Add or assign across $[\ell, r)$ in $O(\log n)$ time | [SegmentTree.range_add][metric_trees.segment_tree.SegmentTree.range_add] |
