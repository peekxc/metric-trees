# Nearest Neighbors

--8<-- "docs/_includes/attribution.html"

Given a reference set $X \subset \mathcal{X}$, a query set $Q \subset \mathcal{X}$, and a metric $d : \mathcal{X} \times \mathcal{X} \to [0, \infty)$, the $k$-nearest-neighbor query returns for every $q \in Q$ the $k$ indices $j_0, \dots, j_{k-1} \in X$ minimizing $d(q, x_j)$:

$$
N_k(q) = \underset{S \subseteq X,\, |S| = k}{\arg\min} \sum_{x \in S} d(q, x).
$$

Every metric index in `spatial_trees` ([KdTree][spatial_trees.kdtree.KdTree], [SplitTree][spatial_trees.split_tree.SplitTree], [CoverTree][spatial_trees.covertree.CoverTree], [GreedyTree][spatial_trees.greedy_tree.GreedyTree], and [QuadTree][spatial_trees.quadtree.QuadTree]) exposes one shared query surface returning canonical NumPy arrays and CSR graphs without materializing an $m \times n$ distance matrix.

## Exact $k$-nearest neighbors

Build a [KdTree][spatial_trees.kdtree.KdTree] on the reference set $X$ and call [KdTree.query_knn][spatial_trees.kdtree.KdTree.query_knn] on query coordinates $Q$. Results arrive as a [KnnResult][spatial_trees.types.KnnResult] with `(m, k)` integer indices and distances sorted nearest-first (ties broken by ascending point index).

```python exec="on" source="material-block" session="nn-guide"
import numpy as np
from spatial_trees import KdTree

rng = np.random.default_rng(7)
refs = rng.normal(size=(5_000, 3))
queries = rng.normal(size=(256, 3))

tree = KdTree(refs, leaf_size=16)
res = tree.query_knn(queries, k=10)
print(f"indices={res.indices.shape}, distances={res.distances.shape}")
print(f"nearest of query 0: id={res.indices[0, 0]}, dist={res.distances[0, 0]:.4f}")
```

If $k$ exceeds the number of indexed points $n$, the output width clamps cleanly to $\min(k, n)$ instead of returning sentinel padding. Passing `k=1` computes the single nearest neighbor for each query row.

```python exec="on" source="material-block" session="nn-guide"
nearest = tree.query_knn(queries, k=1)
print(f"1-NN shape={nearest.indices.shape}, mean dist={nearest.distances.mean():.4f}")
```

## Self-search and leave-one-out neighbors

When searching a point cloud against itself, each point is at distance $0$ from itself. Use [dual_knn][spatial_trees.dual_tree.dual_knn] with `exclude_self=True` to omit self-pairs directly during dual-tree traversal without requesting $k + 1$ neighbors and slicing columns.

```python exec="on" source="material-block" session="nn-guide"
from spatial_trees import dual_knn

self_nn = dual_knn(tree, k=8, exclude_self=True)
has_self = bool(np.any(self_nn.indices == np.arange(len(refs))[:, None]))
print(f"shape={self_nn.indices.shape}, contains_self={has_self}, prunes={self_nn.stats.prunes}")
```

## Non-Euclidean and general metrics

For coordinate Minkowski norms (`"manhattan"`, `"chebyshev"`, `Minkowski(p)`), pass `metric` directly to `KdTree`. For angular, spherical, statistical, or precomputed finite metric spaces, switch to [CoverTree][spatial_trees.covertree.CoverTree] or [GreedyTree][spatial_trees.greedy_tree.GreedyTree] using the identical `query_knn` call.

=== "Manhattan ($L_1$)"

    ```python exec="on" source="material-block" session="nn-metrics"
    import numpy as np
    from spatial_trees import KdTree

    rng = np.random.default_rng(11)
    pts = rng.normal(size=(1_000, 4))
    qs = rng.normal(size=(16, 4))
    res = KdTree(pts, metric="manhattan").query_knn(qs, k=5)
    print(f"L1 1-NN mean dist={res.distances[:, 0].mean():.4f}")
    ```

=== "Cosine / Angular"

    ```python exec="on" source="material-block" session="nn-metrics"
    from spatial_trees import CoverTree

    res = CoverTree(pts, metric="cosine").query_knn(qs, k=5)
    print(f"angular 1-NN mean dist={res.distances[:, 0].mean():.4f} rad")
    ```

=== "Haversine ($S^2$)"

    ```python exec="on" source="material-block" session="nn-metrics"
    from spatial_trees import GreedyTree

    coords = np.column_stack([rng.uniform(-1.5, 1.5, 1_000), rng.uniform(-3.1, 3.1, 1_000)])
    q_geo = np.column_stack([rng.uniform(-1.5, 1.5, 16), rng.uniform(-3.1, 3.1, 16)])
    res = GreedyTree(coords, metric="haversine").query_knn(q_geo, k=5)
    print(f"haversine 1-NN mean arc={res.distances[:, 0].mean():.4f} rad")
    ```

## Counting and materializing radius neighbors

To count how many reference points fall inside a closed ball $B(q, r) = \{x \in X : d(q, x) \le r\}$ without allocating neighbor lists, call `count_radius`. When the full sparse adjacency graph is needed, `query_radius` (single-tree) and [dual_radius_graph][spatial_trees.dual_tree.dual_radius_graph] (dual-tree) return a [RadiusGraph][spatial_trees.types.RadiusGraph] in canonical CSR `(indptr, indices, data)` format.

```python exec="on" source="material-block" session="nn-guide"
counts = tree.count_radius(queries, radius=0.6)
graph = tree.query_radius(queries, radius=0.6)
print(f"total pairs={counts.sum()}, csr nnz={graph.nnz}, row 0 neighbors={len(graph.row(0)[0])}")
```

## Approximate search and box queries

Passing a positive relative tolerance `eps > 0` to `query_knn` on `KdTree`, `SplitTree`, `CoverTree`, or `GreedyTree` prunes any subtree whose distance lower bound cannot improve the current $k$-th neighbor by more than a factor of $1 + \varepsilon$, guaranteeing $d(q, \hat{x}_j) \le (1 + \varepsilon) d(q, x_j^*)$.

```python exec="on" source="material-block" session="nn-guide"
exact = tree.query_knn(queries, k=10)
approx = tree.query_knn(queries, k=10, eps=0.2)
worst_ratio = float(np.max(approx.distances / np.maximum(exact.distances, 1e-15)))
print(f"max distance ratio={worst_ratio:.4f} (bound <= 1.20)")
```

For axis-aligned coordinate windows $[l, u] \subset \mathbb{R}^d$, `KdTree.query_box` and `SplitTree.query_box` (plus `QuadTree.query_box` / `SpatialBTree.query_box` in 2D) return the sorted indices of all enclosed points.

```python exec="on" source="material-block" session="nn-guide"
hits = tree.query_box([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5])
print(f"points inside [-0.5, 0.5]^3: {len(hits)}")
```

## Summary

| Task | Operation | Entry point |
|---|---|---|
| Exact or $(1 + \varepsilon)$ $k$-NN | Single-tree search | `tree.query_knn(queries, k, eps=0.0)` |
| Self / all-pairs $k$-NN | Dual-tree or WSPD search | [dual_knn][spatial_trees.dual_tree.dual_knn] / [Wspd.all_nearest_neighbors][spatial_trees.wspd.Wspd.all_nearest_neighbors] |
| Radius neighbor counts | Exact ball count | `tree.count_radius(queries, radius)` |
| $\varepsilon$-ball neighbor graph | CSR adjacency graph | `tree.query_radius` / [dual_radius_graph][spatial_trees.dual_tree.dual_radius_graph] |
| Axis-aligned box range | Orthogonal window | `KdTree.query_box` / `SplitTree.query_box` / `QuadTree.query_box` / `SpatialBTree.query_box` |
