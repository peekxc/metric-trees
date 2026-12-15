# Interval Trees

A centered [interval tree](https://en.wikipedia.org/wiki/Interval_tree) (Edelsbrunner 1980[^1]) indexes a finite collection of closed one-dimensional intervals $\mathcal{I} = \{[a_k, b_k]\}_{k=0}^{m-1}$ ($\mathcal{I} \cong \{0, \dots, m - 1\}$) in strictly $O(m)$ space. Each internal node chooses a median split coordinate $x_u$ and partitions its subset into three disjoint parts:

$$
\mathcal{I}_L(u) = \{I_k : b_k < x_u\}, \qquad
\mathcal{I}_C(u) = \{I_k : a_k \le x_u \le b_k\}, \qquad
\mathcal{I}_R(u) = \{I_k : a_k > x_u\}.
$$

Every interval is stored exactly once in the center bucket $\mathcal{I}_C(u)$ of the highest node whose split coordinate it contains—sorted once by ascending lower endpoint and once by descending upper endpoint—so point-stabbing and interval-overlap queries run in $O(\log m + k)$ time without duplicate hits.

## Stabbing and overlap queries

Construct an [IntervalTree][metric_trees.segment_tree.IntervalTree] from an `(m, 2)` array of closed intervals $[a_k, b_k]$ and optional one-dimensional point coordinates $X = \{x_0, \dots, x_{n-1}\}$.

```python exec="on" source="material-block" session="iv"
import numpy as np
from metric_trees import IntervalTree

intervals = np.array([[0.0, 2.2], [1.5, 4.0], [3.0, 3.0], [3.5, 6.0], [5.2, 7.5]])
pts = np.linspace(0.0, 7.5, 16)
itree = IntervalTree(intervals, points=pts)
print("stab(3.0):", itree.stab(3.0), "overlap[2.0, 3.2]:", itree.query_overlap(2.0, 3.2))
```

Batch stabbing queries return compressed sparse row `(indptr, indices)` arrays, and attached 1D point coordinates support $O(\log n + k)$ range membership and cover pullbacks via `query_points` and `interval_points`.

```python exec="on" source="material-block" session="iv"
indptr, indices = itree.stab_batch([0.5, 3.0, 6.0])
print("batch stab counts:", np.diff(indptr))
print("points in interval 1:", itree.interval_points(1))
```

## Visual inspection

Calling [to_svg][metric_trees.display.to_svg] displays the closed intervals colored by their owning split node $\mathcal{I}_C(u)$ with vertical split lines $x_u$ on the left alongside the centered binary split tree (node split coordinate and bucket count) on the right.

```python exec="on" html="1" session="iv"
from metric_trees import to_svg  # markdown-exec: hide

print(to_svg(itree, width=720, height=250))
```

??? info "Interval tree vs. segment tree"
    An [IntervalTree][metric_trees.segment_tree.IntervalTree] stores each closed interval
    once in $O(m)$ space and specializes in point stabbing ($a_k \le x \le b_k$) and
    interval overlap ($[a_k, b_k] \cap [l, h] \ne \emptyset$). By contrast, a
    [SegmentTree](segment_tree.md) maintains associative folds and lazy updates over a
    fixed-length indexed array (and Bentley's elementary-interval segment tree splits each
    interval across $O(\log m)$ canonical nodes for $O(m \log m)$ space).

## Operations

| Name | Operation | Function |
|---|---|---|
| Construct | Build $O(m)$-space centered interval tree | [IntervalTree][metric_trees.segment_tree.IntervalTree] |
| Point stabbing | Find all intervals containing coordinate $x$ | [IntervalTree.stab][metric_trees.segment_tree.IntervalTree.stab] |
| Batch stabbing | Evaluate stabbing queries in CSR format | [IntervalTree.stab_batch][metric_trees.segment_tree.IntervalTree.stab_batch] |
| Interval overlap | Find all intervals intersecting $[l, h]$ | [IntervalTree.query_overlap][metric_trees.segment_tree.IntervalTree.query_overlap] |
| Point membership | Return attached 1D point indices in $[l, h]$ or interval $k$ | [IntervalTree.interval_points][metric_trees.segment_tree.IntervalTree.interval_points] |

[^1]: de Berg, M., Cheong, O., van Kreveld, M., & Overmars, M. (2008). *Computational Geometry: Algorithms and Applications* (3rd ed.), Chapter 10. Springer.
