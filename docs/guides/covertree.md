# Cover Trees

--8<-- "docs/_includes/attribution.html"

A [cover tree](https://en.wikipedia.org/wiki/Cover_tree) is a leveled hierarchy over an arbitrary [metric space](../glossary.md#metric-space) $(X, d)$ with geometric scale base $b > 1$[^1][^2]. Each logical node $p$ sits at an integer scale $i \in \mathbb{Z}$ and maintains four invariants:

$$
\begin{aligned}
C_i &\subseteq C_{i-1} && \text{(nesting)}, \\
d(p, c) &\le b^i && \text{(covering: child } c \text{ of } p \text{ at scale } i\text{)}, \\
d(c_1, c_2) &> b^j && \text{(separation: distinct siblings at scale } j\text{)}, \\
d(c, q) &\le d(s, q) && \text{(nearest ancestor: descendant } q \text{ of } c \text{ vs. sibling } s\text{)}.
\end{aligned}
$$

Because pruning relies purely on the triangle inequality via each node's cached furthest descendant distance `max_dist`, query cost scales with the intrinsic doubling dimension of $X$ rather than ambient dimension $d$.

## Building and querying

Construct a [CoverTree][spatial_trees.covertree.CoverTree] over coordinate arrays with any supported [metric](metrics.md) ($L_p$, `"cosine"`, `"haversine"`, `"hamming"`, `"canberra"`, `"jaccard"`, `"jensen_shannon"`, `"hellinger"`, or precomputed distance matrices).

```python exec="on" source="material-block" session="ct"
import numpy as np
from spatial_trees import CoverTree

rng = np.random.default_rng(14)
pts = rng.normal(size=(40, 2))
tree = CoverTree(pts, metric="euclidean", base=1.4)
tree.verify_invariants()
tree
```

Exact nearest-neighbor and closed-ball radius queries follow the same interface as [KdTree][spatial_trees.kdtree.KdTree], returning [KnnResult][spatial_trees.types.KnnResult] and [RadiusGraph][spatial_trees.types.RadiusGraph].

```python exec="on" source="material-block" session="ct"
knn = tree.query_knn([[0.0, 0.0]], k=4)
print("indices:", knn.indices[0], "distances:", np.round(knn.distances[0], 3))
```

The figure below shows the multi-scale covering balls on the left alongside the level-aligned node hierarchy labeled by integer scale $i$ on the right.

```python exec="on" html="1" session="ct"
from spatial_trees import to_svg  # markdown-exec: hide

print(to_svg(tree, width=720, height=300))
```

## Arbitrary metrics and precomputed spaces

Cover trees operate directly on non-Euclidean metrics such as angular cosine distance and arbitrary finite metric spaces supplied via [CoverTree.from_precomputed][spatial_trees.covertree.CoverTree.from_precomputed], plugging seamlessly into [dual_knn][spatial_trees.dual_tree.dual_knn], [dual_radius_graph][spatial_trees.dual_tree.dual_radius_graph], and [mst][spatial_trees.mst.mst].

=== "Angular (cosine)"

    ```python exec="on" source="material-block" session="ct-met"
    import numpy as np
    from spatial_trees import CoverTree, mst

    rng = np.random.default_rng(6)
    vecs = rng.normal(size=(30, 8))
    ct_cos = CoverTree(vecs, metric="cosine")
    print("cosine MST weight:", round(mst(ct_cos).total_weight, 3))
    ```

=== "Precomputed matrix"

    ```python exec="on" source="material-block" session="ct-met"
    from spatial_trees import dual_knn

    idx = np.arange(16, dtype=np.float64)
    dmat = np.abs(idx[:, None] - idx[None, :])
    ct_pre = CoverTree.from_precomputed(dmat)
    print("precomputed MST weight:", mst(ct_pre).total_weight)
    print("nearest neighbor of 0:", dual_knn(ct_pre, k=1, exclude_self=True).indices[0, 0])
    ```

## Dynamic updates and multi-scale nets

Coordinate-backed cover trees support dynamic single-point or batch mutations via [insert][spatial_trees.covertree.CoverTree.insert] and [remove][spatial_trees.covertree.CoverTree.remove] while preserving all four invariants, and expose their multi-scale cover hierarchy via [net_at_level][spatial_trees.covertree.CoverTree.net_at_level] and [net_at_radius][spatial_trees.covertree.CoverTree.net_at_radius].

```python exec="on" source="material-block" session="ct"
new_ids = tree.insert([[2.5, -1.5], [-2.0, 2.2]])
tree.remove([0, 1])
tree.verify_invariants()
net = tree.net_at_radius(1.0)
print(
    f"added={new_ids.tolist()}, active={len(tree)}, height={tree.height}, "
    f"levels={tree.level_range}, |net(1.0)|={len(net)}"
)
```

## Operations

| Name | Operation | Function |
|---|---|---|
| Construct (coordinates) | Build cover tree over $\mathbb{R}^d$ | [CoverTree][spatial_trees.covertree.CoverTree] |
| Construct (precomputed) | Build cover tree from square or condensed matrix | [CoverTree.from_precomputed][spatial_trees.covertree.CoverTree.from_precomputed] |
| $k$-NN / radius count | Exact or $(1+\varepsilon)$-approx $k$-NN and ball counts | [CoverTree.query_knn][spatial_trees.covertree.CoverTree.query_knn], [CoverTree.count_radius][spatial_trees.covertree.CoverTree.count_radius] |
| Multi-scale nets | Extract level-$i$ cover or exact $r$-covering net | [CoverTree.net_at_level][spatial_trees.covertree.CoverTree.net_at_level], [CoverTree.net_at_radius][spatial_trees.covertree.CoverTree.net_at_radius] |
| Dynamic updates | Single-point or batch insert / remove with single compaction | [CoverTree.insert][spatial_trees.covertree.CoverTree.insert], [CoverTree.remove][spatial_trees.covertree.CoverTree.remove] |
| Invariant check | Verify covering, separation, and nearest-ancestor | [CoverTree.verify_invariants][spatial_trees.covertree.CoverTree.verify_invariants] |
| Dual-tree queries & MST | Run all-$k$-NN, radius graph, or Borůvka MST | [mst][spatial_trees.mst.mst] |

[^1]: Beygelzimer, A., Kakade, S., & Langford, J. (2006). *Cover trees for nearest neighbor*. ICML, 97–104.
[^2]: Izbicki, M., & Shelton, C. R. (2015). *Faster cover trees*. ICML, 1162–1170.
