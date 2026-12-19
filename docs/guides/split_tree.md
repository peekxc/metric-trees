# Split Trees

--8<-- "docs/_includes/attribution.html"

Given a finite point set $S \subset \mathbb{R}^d$, let $R(S) = \prod_{j=0}^{d-1} [a_j, b_j]$ denote its tight axis-aligned bounding box with side lengths $L_j(S) = b_j - a_j$ and longest side $L_{\max}(S) = \max_j L_j(S)$ attained along axis $j^*$. A [fair split tree](https://en.wikipedia.org/wiki/Well-separated_pair_decomposition#Split_tree)[^1] recursively partitions $S$ by bisecting $R(S)$ at its midpoint along $j^*$:

$$
S_{\text{left}} = \left\{x \in S : x_{j^*} < \frac{a_{j^*} + b_{j^*}}{2}\right\}, \qquad
S_{\text{right}} = S \setminus S_{\text{left}},
$$

stopping when a subset is a singleton or all points in $S$ coincide ($L_{\max}(S) = 0$). Each node $u$ stores its tight box $R(S_u)$, its longest side $L_{\max}(R(S_u))$, and its enclosing ball radius $\rho_u = \tfrac{1}{2} d(a_u, b_u)$ centered at $c_u = \tfrac{1}{2}(a_u + b_u)$.

Because a naive top-down midpoint split takes $\Theta(n^2)$ time on exponentially clustered point sets ($x_i = 2^{-i}$), [SplitTree][spatial_trees.split_tree.SplitTree] implements Callahan and Kosaraju's partial-split-tree algorithm over doubly-linked sorted coordinate lists, guaranteeing $O(d n \log n)$ worst-case construction time and $O(d n)$ space in a flat contiguous arena.

```python exec="on" html="1"
import numpy as np
from spatial_trees import SplitTree, to_svg

rng = np.random.default_rng(14)
pts = np.vstack(
    [
        rng.normal([2.2, 2.5], 0.85, size=(18, 2)),
        rng.normal([7.4, 6.2], 0.95, size=(18, 2)),
        rng.normal([6.8, 1.8], 0.55, size=(12, 2)),
    ]
)
print(to_svg(SplitTree(pts), width=660, height=280))
```

## Construction and node geometry

Build a [SplitTree][spatial_trees.split_tree.SplitTree] directly from any `(n, d)` numeric array under any coordinate $L_p$ metric, then inspect `root_radius`, per-node [enclosing_radius][spatial_trees.split_tree.SplitTree.enclosing_radius], or tight `bounds`.

```python exec="on" source="material-block" session="split-guide"
import numpy as np
from spatial_trees import SplitTree

rng = np.random.default_rng(7)
pts = rng.uniform(-5.0, 5.0, size=(200, 3))
tree = SplitTree(pts, layout="veb")
print(f"nodes={tree.n_nodes}, height={tree.height}, root_radius={tree.root_radius:.3f}")
print(f"node 1 enclosing_radius={tree.enclosing_radius(1):.3f}")
```

## Spatial queries and dual-tree integration

`SplitTree` implements the same `MetricTree` interface as `KdTree`, supporting exact and $(1 + \varepsilon)$-approximate `query_knn`, `query_radius`, `count_radius`, `query_box`, cache-oblivious `compact("veb")`, and Dual-Tree Borůvka [mst][spatial_trees.mst.mst].

```python exec="on" source="material-block" session="split-guide"
from spatial_trees import mst

queries = rng.uniform(-5.0, 5.0, size=(16, 3))
knn = tree.query_knn(queries, k=5)
tree_mst = mst(tree)
print(f"1-NN mean dist={knn.distances[:, 0].mean():.3f}, MST total={tree_mst.total_weight:.3f}")
```

## Operations

| Name | Operation | Function |
|---|---|---|
| Enclosing radius | Tight ball radius $\rho_u$ of node $u$ | [SplitTree.enclosing_radius][spatial_trees.split_tree.SplitTree.enclosing_radius] |
| $k$-NN query | Exact or $(1 + \varepsilon)$ nearest neighbors | [SplitTree.query_knn][spatial_trees.split_tree.SplitTree.query_knn] |
| Radius query | CSR $\varepsilon$-ball neighbors or counts | [SplitTree.query_radius][spatial_trees.split_tree.SplitTree.query_radius] |
| Box query | Orthogonal range window $[l, u]$ | [SplitTree.query_box][spatial_trees.split_tree.SplitTree.query_box] |
| Arena layout | Reorder into `"dfs"`, `"bfs"`, or `"veb"` | [SplitTree.compact][spatial_trees.split_tree.SplitTree.compact] |
| Pair decomposition | Linear-size $s$-WSPD over this tree | [Wspd][spatial_trees.wspd.Wspd] |

??? info "Relationship to `KdTree`"
    Both [KdTree][spatial_trees.kdtree.KdTree] and [SplitTree][spatial_trees.split_tree.SplitTree] partition $\mathbb{R}^d$ with axis-aligned hyperplanes. `KdTree` stops at configurable leaf buckets (`leaf_size=16`) for minimal single-tree $k$-NN overhead, whereas `SplitTree` splits all the way to singletons (or zero-radius duplicate leaves) along strict midpoint fair splits in worst-case $O(d n \log n)$ time so every internal node shrinks its longest side by at least a factor of two—the geometric packing invariant required for $O(s^d n)$-size [well-separated pair decompositions](wspd.md).

[^1]: Callahan, P. B., & Kosaraju, S. R. (1995). *A decomposition of multidimensional point sets with applications to $k$-nearest-neighbors and $n$-body potential fields*. Journal of the ACM, 42(1), 67–90.
