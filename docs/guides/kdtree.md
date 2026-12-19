# $k$-d Trees

--8<-- "docs/_includes/attribution.html"

A [$k$-d tree](https://en.wikipedia.org/wiki/K-d_tree) is a binary space-partitioning tree over a point set $X \subset \mathbb{R}^d$. Each internal node splits its subset of points with an axis-aligned hyperplane $x_j = c$ into two disjoint children, storing the tight [axis-aligned bounding box](../glossary.md#aabb) enclosing every descendant:

$$
R(u) = \prod_{j=0}^{d-1} \left[\min_{x \in X_u} x_j,\; \max_{x \in X_u} x_j\right].
$$

Because $L_p$ distances decompose across coordinates, a query can prune any subtree whose bounding box lies farther than the current $k$-th neighbor distance or closed search radius without inspecting the points inside.

## Building and querying

Construct a [KdTree][spatial_trees.kdtree.KdTree] from any two-dimensional numeric array; integer and single-precision inputs are normalized cleanly to `float64`.

```python exec="on" source="material-block" session="kd"
import numpy as np
from spatial_trees import KdTree

rng = np.random.default_rng(11)
points = rng.normal(size=(36, 2))
tree = KdTree(points, leaf_size=4)
tree
```

Fixed-neighborhood queries return a [KnnResult][spatial_trees.types.KnnResult] containing dense `(m, k)` arrays of reference indices and exact distances sorted from nearest to farthest.

```python exec="on" source="material-block" session="kd"
queries = np.array([[0.0, 0.0], [1.5, -1.0]])
knn = tree.query_knn(queries, k=3)
print("indices:\n", knn.indices)
print("distances:\n", np.round(knn.distances, 3))
```

Closed-ball queries return a [RadiusGraph][spatial_trees.types.RadiusGraph] in compressed sparse row format, exposing per-query neighbor slices through `row`.

```python exec="on" source="material-block" session="kd"
graph = tree.query_radius(queries, radius=1.0)
for qi in range(graph.num_rows):
    idx, dist = graph.row(qi)
    print(f"query {qi}: {len(idx)} neighbors")
```

The diagram below shows the resulting planar axis-aligned partition alongside its binary split hierarchy, colored by split axis with leaf point counts.

```python exec="on" html="1" session="kd"
from spatial_trees import to_svg  # markdown-exec: hide

print(to_svg(tree, width=720, height=300))
```

## Splitting rules

Two splitting rules are supported: `"sliding_midpoint"` (the default) and `"median"`. The sliding-midpoint rule bisects the longest side of the current cell and slides the cut to the nearest extreme point whenever the midpoint would create an empty child[^1], keeping boxes well-shaped on clustered inputs. The median rule splits at the coordinate median along the axis of widest spread[^2], guaranteeing logarithmic height even on skewed data.

=== "Sliding midpoint"

    ```python exec="on" source="material-block" session="kd-split"
    import numpy as np
    from spatial_trees import KdTree

    rng = np.random.default_rng(3)
    clustered = np.vstack(
        [
            rng.normal(loc=-4.0, scale=0.2, size=(20, 2)),
            rng.normal(loc=4.0, scale=0.2, size=(20, 2)),
        ]
    )
    t_slide = KdTree(clustered, leaf_size=4, split_rule="sliding_midpoint")
    print(f"nodes={t_slide.n_nodes}, height={t_slide.height}")
    ```

=== "Median"

    ```python exec="on" source="material-block" session="kd-split"
    t_med = KdTree(clustered, leaf_size=4, split_rule="median")
    print(f"nodes={t_med.n_nodes}, height={t_med.height}")
    ```

## Etymology and applications

Jon Bentley introduced the $k$-d tree in 1975[^2] as a multidimensional generalization of binary search trees (where "$k$" denoted the ambient dimension, written $d$ in this library to avoid collision with $k$-nearest neighbors). In low-to-moderate dimensions, $k$-d trees accelerate nearest-neighbor search, fixed-radius neighbor graphs, and Euclidean minimum spanning trees; in high ambient dimensions, distance concentration weakens axis-aligned pruning and intrinsic metric trees such as cover trees become preferable.

## Operations

For query point $q \in \mathbb{R}^d$, reference set $X$, neighbor count $k \ge 0$, and radius $r \ge 0$:

$$
N_k(q) = \operatorname*{arg\,min}_{S \subseteq X,\; \lvert S \rvert = \min(k, n)} \sum_{x \in S} d_p(q, x), \qquad B(q, r) = \{ x \in X : d_p(q, x) \le r \}.
$$

| Name | Operation | Function |
|---|---|---|
| Construct | Build index over $X \subset \mathbb{R}^d$ | [KdTree][spatial_trees.kdtree.KdTree] |
| $k$-nearest neighbors | Compute exact or $(1+\varepsilon)$-approx $N_k(q)$ | [KdTree.query_knn][spatial_trees.kdtree.KdTree.query_knn] |
| Radius search / count | Compute $B(q, r)$ as a CSR graph or count | [KdTree.query_radius][spatial_trees.kdtree.KdTree.query_radius], [KdTree.count_radius][spatial_trees.kdtree.KdTree.count_radius] |
| Box range search | Return sorted indices in $[l, u] \subset \mathbb{R}^d$ | [KdTree.query_box][spatial_trees.kdtree.KdTree.query_box] |
| Arena compaction | Reorder nodes into DFS, BFS, or vEB layout | [KdTree.compact][spatial_trees.kdtree.KdTree.compact] |
| Structure export | Export node topology and AABBs | [KdTree.structure][spatial_trees.kdtree.KdTree.structure] |

[^1]: Maneewongvatana, S., & Mount, D. M. (1999). *It's okay to be skinny, if your friends are fat*. CGC Workshop on Computational Geometry.
[^2]: Bentley, J. L. (1975). *Multidimensional binary search trees used for associative searching*. Communications of the ACM, 18(9), 509–517.
