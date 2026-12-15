# Quadtrees

A [quadtree](https://en.wikipedia.org/wiki/Quadtree) recursively partitions a planar point set $X \subset \mathbb{R}^2$ ($X \cong \{0, \dots, n - 1\}$) into four square sub-cells (`SW`, `SE`, `NW`, `NE`) until each leaf holds at most `leaf_size` points or reaches `max_depth`. Each node $u$ stores its tight bounding box for exact spatial and dual-tree queries alongside its accumulated weight $W_u$ and weighted centroid $c_u$:

$$
W_u = \sum_{x \in X_u} w_x, \qquad c_u = \frac{1}{W_u} \sum_{x \in X_u} w_x \, x.
$$

Because every node tracks both exact geometric bounds and hierarchical moments, the same [QuadTree][metric_trees.quadtree.QuadTree] answers exact rectangle range queries, $k$-nearest-neighbor searches, closed-disk radius graphs, dual-tree minimum spanning trees, and $O(n \log n)$ [hierarchical kernel sums](kernel_sums.md).

## Spatial queries

Build a [QuadTree][metric_trees.quadtree.QuadTree] over planar coordinates with optional per-point scalar weights to answer exact rectangle (`query_box`), $k$-nearest-neighbor, closed-disk radius, and dual-tree EMST queries.

```python exec="on" source="material-block" session="qt"
import numpy as np
from metric_trees import QuadTree

rng = np.random.default_rng(9)
pts = rng.normal(scale=2.5, size=(80, 2))
weights = rng.uniform(0.5, 2.5, size=80)
tree = QuadTree(pts, weights=weights, leaf_size=4)
inside = tree.query_box([-1.5, -1.5], [1.5, 1.5])
print(f"nodes={tree.n_nodes}, height={tree.height}, points in box={len(inside)}")
```

## Visual inspection

Calling [to_svg][metric_trees.display.to_svg] renders the adaptive square quadrant subdivision, points, and top-level weighted centroids beside the node depth distribution.

```python exec="on" html="1" session="qt"
from metric_trees import to_svg  # markdown-exec: hide

print(to_svg(tree, width=720, height=300))
```

## Hierarchical kernel sums

Calling [QuadTree.barnes_hut][metric_trees.quadtree.QuadTree.barnes_hut] evaluates built-in vector and scalar kernels in $O(n \log n)$ time with either zeroth-order centroid summaries (`order=0`) or second-order central-moment corrections (`order=2`).

=== "Order 0 ($\theta = 0.5$)"

    ```python exec="on" source="material-block" session="qt-bh"
    import numpy as np
    from metric_trees import InverseSquare, QuadTree

    rng = np.random.default_rng(2)
    pts = rng.uniform(-6.0, 6.0, size=(100, 2))
    qt = QuadTree(pts, leaf_size=4)
    ker = InverseSquare(eps=0.25)
    exact = qt.barnes_hut(kernel=ker, theta=0.0).values
    ord0 = qt.barnes_hut(kernel=ker, order=0, theta=0.5)
    err = np.linalg.norm(ord0.values - exact) / np.linalg.norm(exact)
    print(f"rel_l2={err:.2e}, direct={ord0.direct_evals}, far={ord0.far_field_evals}")
    ```

=== "Order 2 ($\theta = 0.5$)"

    ```python exec="on" source="material-block" session="qt-bh"
    ord2 = qt.barnes_hut(kernel=ker, order=2, theta=0.5)
    err = np.linalg.norm(ord2.values - exact) / np.linalg.norm(exact)
    print(f"rel_l2={err:.2e}, direct={ord2.direct_evals}, far={ord2.far_field_evals}")
    ```

See the [Hierarchical Kernel Sums](kernel_sums.md) guide for full Taylor derivations, the complete table of built-in kernels, and examples of custom user-defined expansions via [QuadTree.evaluate_kernel][metric_trees.quadtree.QuadTree.evaluate_kernel].

## Operations

| Name | Operation | Function |
|---|---|---|
| Construct | Build planar quadtree with optional weights | [QuadTree][metric_trees.quadtree.QuadTree] |
| Box range | Find all points inside $[l, u] \subset \mathbb{R}^2$ | [QuadTree.query_box][metric_trees.quadtree.QuadTree.query_box] |
| Exact $k$-NN / radius | Exact planar nearest-neighbor and disk queries | [QuadTree.query_knn][metric_trees.quadtree.QuadTree.query_knn] |
| Built-in kernel sum | Evaluate order-0 or order-2 Barnes-Hut kernel sums | [QuadTree.barnes_hut][metric_trees.quadtree.QuadTree.barnes_hut] |
| Custom expansion | Evaluate arbitrary caller-defined cell expansions | [QuadTree.evaluate_kernel][metric_trees.quadtree.QuadTree.evaluate_kernel] |
