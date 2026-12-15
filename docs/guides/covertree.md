# Cover Trees

A [cover tree](https://en.wikipedia.org/wiki/Cover_tree) is a leveled hierarchy over an arbitrary [metric space](../glossary.md#metric-space) $(X, d)$ indexed by $X \cong \{0, \dots, n - 1\}$ with geometric scale base $b > 1$[^1][^2]. Each logical node $p$ sits at an integer scale $i \in \mathbb{Z}$ and maintains four invariants:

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

Construct a [CoverTree][metric_trees.covertree.CoverTree] over coordinate arrays with any supported metric (`"euclidean"`, `"manhattan"`, `"chebyshev"`, `Minkowski(p)`, or `"cosine"`).

```python exec="on" source="material-block" session="ct"
import numpy as np
from metric_trees import CoverTree

rng = np.random.default_rng(14)
pts = rng.normal(size=(40, 2))
tree = CoverTree(pts, metric="euclidean", base=1.4)
tree.verify_invariants()
tree
```

Exact nearest-neighbor and closed-ball radius queries follow the same interface as [KdTree][metric_trees.kdtree.KdTree], returning [KnnResult][metric_trees.types.KnnResult] and [RadiusGraph][metric_trees.types.RadiusGraph].

```python exec="on" source="material-block" session="ct"
knn = tree.query_knn([[0.0, 0.0]], k=4)
print("indices:", knn.indices[0], "distances:", np.round(knn.distances[0], 3))
```

## Visual inspection

Calling [to_svg][metric_trees.display.to_svg] on a planar [CoverTree][metric_trees.covertree.CoverTree] renders the centered multi-scale covering balls (clipped cleanly inside the spatial panel) alongside the level-aligned node hierarchy labeled by integer scale $i$.

```python exec="on" html="1" session="ct"
from metric_trees import to_svg  # markdown-exec: hide

print(to_svg(tree, width=720, height=300))
```

## Arbitrary metrics and precomputed spaces

Cover trees operate directly on non-Euclidean metrics such as angular cosine distance and arbitrary finite metric spaces supplied via [CoverTree.from_precomputed][metric_trees.covertree.CoverTree.from_precomputed], plugging seamlessly into [dual_knn][metric_trees.dual_tree.dual_knn], [dual_radius_graph][metric_trees.dual_tree.dual_radius_graph], and [emst][metric_trees.emst.emst].

=== "Angular (cosine)"

    ```python exec="on" source="material-block" session="ct-met"
    import numpy as np
    from metric_trees import CoverTree, emst

    rng = np.random.default_rng(6)
    vecs = rng.normal(size=(30, 8))
    ct_cos = CoverTree(vecs, metric="cosine")
    print("cosine EMST weight:", round(emst(ct_cos).total_weight, 3))
    ```

=== "Precomputed matrix"

    ```python exec="on" source="material-block" session="ct-met"
    from metric_trees import dual_knn

    idx = np.arange(16, dtype=np.float64)
    dmat = np.abs(idx[:, None] - idx[None, :])
    ct_pre = CoverTree.from_precomputed(dmat)
    print("precomputed EMST weight:", emst(ct_pre).total_weight)
    print("nearest neighbor of 0:", dual_knn(ct_pre, k=1, exclude_self=True).indices[0, 0])
    ```

## Dynamic updates

Coordinate-backed cover trees support dynamic [insert][metric_trees.covertree.CoverTree.insert] and [remove][metric_trees.covertree.CoverTree.remove] while preserving all four invariants.

```python exec="on" source="material-block" session="ct"
new_id = tree.insert([2.5, -1.5])
tree.remove(0)
tree.verify_invariants()
print(f"inserted id={new_id}, active points={len(tree)}")
```

## Operations

| Name | Operation | Function |
|---|---|---|
| Construct (coordinates) | Build cover tree over $\mathbb{R}^d$ | [CoverTree][metric_trees.covertree.CoverTree] |
| Construct (precomputed) | Build cover tree from square or condensed matrix | [CoverTree.from_precomputed][metric_trees.covertree.CoverTree.from_precomputed] |
| Dynamic insert / remove | Mutate point set preserving cover invariants | [CoverTree.insert][metric_trees.covertree.CoverTree.insert] |
| Invariant check | Verify covering, separation, and nearest-ancestor | [CoverTree.verify_invariants][metric_trees.covertree.CoverTree.verify_invariants] |
| Dual-tree queries & EMST | Run all-$k$-NN, radius graph, or Borůvka EMST | [emst][metric_trees.emst.emst] |

[^1]: Beygelzimer, A., Kakade, S., & Langford, J. (2006). *Cover trees for nearest neighbor*. ICML, 97–104.
[^2]: Izbicki, M., & Shelton, C. R. (2015). *Faster cover trees*. ICML, 1162–1170.
