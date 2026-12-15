# Greedy Permutations and Greedy Trees

A **greedy permutation** (also called a [farthest-first traversal](https://en.wikipedia.org/wiki/Farthest-first_traversal) or Gonzalez ordering[^1]) of a finite metric space $(P, d)$ ($P \cong \{0, \dots, n - 1\}$) starts from a seed point $p_0 \in P$ and iteratively selects the point farthest from the prefix $P_i = \{p_0, \dots, p_{i-1}\}$ already chosen:

$$
p_i = \operatorname*{arg\,max}_{q \in P \setminus P_i} d(q, P_i), \qquad
\pi(p_i) = \operatorname*{arg\,min}_{p \in P_i} d(p_i, p), \qquad
r_i = d\bigl(p_i, \pi(p_i)\bigr).
$$

Every prefix $P_k = \{p_0, \dots, p_{k-1}\}$ is simultaneously an $r_k$-covering and an $r_{k-1}$-packing of $P$ (an exact metric $r$-net), with monotonically non-increasing insertion radii $r_1 \ge r_2 \ge \dots \ge r_{n-1} \ge 0$.

The **greedy tree** of Chubet, Parikh, Sheehy, and Sheth[^2] converts a greedy permutation and its predecessor map $\pi$ into a $2n - 1$ node binary hereditary ball tree. Starting from a single leaf at $p_0$, each insertion $p_i$ splits the leaf centered at $\pi(p_i)$ into a left leaf retaining center $\pi(p_i)$ and a right leaf centered at $p_i$. Every node $u$ stores its center $c(u)$, two child links, and exact covering ball radius $R(u)$:

$$
\begin{aligned}
c\bigl(\operatorname{left}(u)\bigr) &= c(u) && \text{(hereditary center)}, \\
R(u) &= \max_{q \in \operatorname{leaves}(u)} d\bigl(c(u), q\bigr) && \text{(tight covering radius)}, \\
d\bigl(q, x\bigr) &\ge \max\bigl(0,\, d(q, c(u)) - R(u)\bigr) \quad \forall\, x \in \operatorname{leaves}(u) && \text{(ball lower bound)}.
\end{aligned}
$$

Because every left descent reuses its parent's exact distance $d(q, c(u))$ with zero extra distance evaluations, best-first search achieves theoretically optimal proximity bounds in doubling metric spaces.

## Greedy permutations and $r$-nets

Compute an exact greedy permutation directly with [greedy_permutation][metric_trees.greedy_tree.greedy_permutation], or build a [GreedyTree][metric_trees.greedy_tree.GreedyTree] to extract $r$-nets and run proximity queries over any metric (`"euclidean"`, `"manhattan"`, `"chebyshev"`, `"cosine"`, [Minkowski][metric_trees.metrics.Minkowski], or precomputed distance matrices).

```python exec="on" source="material-block" session="gt"
import numpy as np
from metric_trees import GreedyTree, greedy_permutation

rng = np.random.default_rng(21)
pts = rng.normal(size=(120, 2))
perm = greedy_permutation(pts, metric="euclidean", start=0)
print("first 5 landmarks:", perm.order[:5], "radii:", np.round(perm.radii[1:5], 3))
```

A [GreedyTree][metric_trees.greedy_tree.GreedyTree] exposes both fixed-size landmark subsets (`prefix_net`) and scale-threshold nets (`net_at_radius`) in $O(1)$ slice time.

```python exec="on" source="material-block" session="gt"
tree = GreedyTree(pts, metric="euclidean", layout="veb")
net_10 = tree.prefix_net(10)
net_r = tree.net_at_radius(1.5)
print(
    f"nodes={tree.n_nodes}, height={tree.height}, |net_10|={len(net_10)}, |net(1.5)|={len(net_r)}"
)
```

## Visual inspection

Rendering a planar [GreedyTree][metric_trees.greedy_tree.GreedyTree] displays a fixed-$k$ greedy prefix $P_k$ (red landmarks) with its pairwise-disjoint packing spheres of radius $r_{k-1}/2$ (solid red) and covering spheres of radius $r_k$ (dashed blue) beside the monotonically decreasing insertion-radius profile $r_i$.

```python exec="on" html="1" session="gt"
from metric_trees import to_svg  # markdown-exec: hide

print(to_svg(tree, width=720, height=280))
```

## Exact and approximate proximity search

Best-first traversal on [GreedyTree][metric_trees.greedy_tree.GreedyTree] supports both exact (`eps=0.0`) and $(1 + \varepsilon)$-approximate $k$-nearest neighbors, exact closed-ball radius search, and generic dual-tree traversals (`dual_knn`, `dual_radius_graph`, and Dual-Tree Borůvka `emst`).

=== "Exact $k$-NN ($\varepsilon = 0$)"

    ```python exec="on" source="material-block" session="gt-q"
    import numpy as np
    from metric_trees import GreedyTree, emst

    rng = np.random.default_rng(8)
    pts = rng.uniform(-5.0, 5.0, size=(100, 4))
    queries = rng.uniform(-5.0, 5.0, size=(10, 4))
    gt = GreedyTree(pts, metric="euclidean", layout="veb")
    exact = gt.query_knn(queries, k=5, eps=0.0)
    print("exact 5-NN mean dist:", round(float(np.mean(exact.distances)), 4))
    ```

=== "Approximate $k$-NN ($\varepsilon = 0.25$)"

    ```python exec="on" source="material-block" session="gt-q"
    approx = gt.query_knn(queries, k=5, eps=0.25)
    max_ratio = float(np.max(approx.distances / np.maximum(exact.distances, 1e-12)))
    print(f"approx 5-NN max ratio={max_ratio:.4f} (bound <= 1.25)")
    ```

=== "Dual-tree EMST"

    ```python exec="on" source="material-block" session="gt-q"
    mst = emst(gt)
    print(f"EMST total_weight={mst.total_weight:.4f}, rounds={mst.stats.rounds}")
    ```

## Cache-oblivious vEB compaction

Both [KdTree][metric_trees.kdtree.KdTree] and [GreedyTree][metric_trees.greedy_tree.GreedyTree] accept `layout="dfs"`, `"bfs"`, or `"veb"` (or in-place `.compact("veb")`), applying an $O(n)$ recursive [van Emde Boas layout](https://en.wikipedia.org/wiki/Cache-oblivious_algorithm) that packs top and bottom subtrees contiguously to reduce cache misses on deep read-heavy traversals without altering query outputs.

## Operations

| Name | Operation | Function |
|---|---|---|
| Greedy permutation | Compute exact farthest-point order, predecessors, and radii | [greedy_permutation][metric_trees.greedy_tree.greedy_permutation] |
| Construct greedy tree | Build $2n - 1$ binary hereditary ball tree | [GreedyTree][metric_trees.greedy_tree.GreedyTree] |
| Precomputed metric | Build greedy tree from square or condensed distance matrix | [GreedyTree.from_precomputed][metric_trees.greedy_tree.GreedyTree.from_precomputed] |
| $r$-net extraction | Slice top-$k$ or scale-threshold landmark nets | [GreedyTree.net_at_radius][metric_trees.greedy_tree.GreedyTree.net_at_radius] |
| Proximity search | Exact or $(1 + \varepsilon)$-approximate $k$-NN and radius queries | [GreedyTree.query_knn][metric_trees.greedy_tree.GreedyTree.query_knn] |
| Arena compaction | Reorder static node arena into `"dfs"`, `"bfs"`, or `"veb"` layout | [GreedyTree.compact][metric_trees.greedy_tree.GreedyTree.compact] |

[^1]: Gonzalez, T. F. (1985). *Clustering to minimize the maximum intercluster distance*. Theoretical Computer Science, 38, 293–306.
[^2]: Chubet, O. A., Parikh, P., Sheehy, D. R., & Sheth, S. S. (2023). *Proximity search in the greedy tree*. Symposium on Simplicity in Algorithms (SOSA), 332–342.
