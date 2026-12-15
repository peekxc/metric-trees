# Minimum Spanning Trees

A [Euclidean minimum spanning tree](https://en.wikipedia.org/wiki/Euclidean_minimum_spanning_tree) (EMST) of a finite metric space $(X, d)$ with $X \cong \{0, \dots, n - 1\}$ is a connected acyclic graph $T^*$ over $X$ minimizing total edge weight:

$$
T^* \in \operatorname*{arg\,min}_{T} \sum_{\{u, v\} \in E(T)} d(u, v).
$$

`metric_trees` computes exact $L_p$ minimum spanning trees using **Dual-Tree Borůvka**[^1]. Each Borůvka round locates the shortest outgoing edge from every active connected component in a single dual-tree traversal, pruning pairs of subtrees that already belong to the same component or exceed the query component's current shortest candidate edge.

## Computing an EMST

Call [emst][metric_trees.emst.emst] directly on a numeric point array or on a prebuilt [KdTree][metric_trees.kdtree.KdTree]. The returned [EmstResult][metric_trees.types.EmstResult] stores canonical `(n - 1, 2)` edges (`u < v`) sorted by ascending weight alongside traversal diagnostics.

```python exec="on" source="material-block" session="emst"
import numpy as np
from metric_trees import emst

rng = np.random.default_rng(21)
pts = np.vstack(
    [
        rng.normal(loc=[-3.0, 0.0], scale=0.55, size=(30, 2)),
        rng.normal(loc=[3.0, 0.5], scale=0.55, size=(30, 2)),
        rng.normal(loc=[0.0, 4.0], scale=0.55, size=(30, 2)),
    ]
)
res = emst(pts, leaf_size=6)
print(f"edges={len(res.edges)}, weight={res.total_weight:.3f}, rounds={res.stats.rounds}")
```

## Visual inspection

Calling [to_svg][metric_trees.display.to_svg] on a planar [EmstResult][metric_trees.types.EmstResult] plots the spanning tree over the point cloud (highlighting long bridge edges between clusters) beside the edge-weight histogram.

```python exec="on" html="1" session="emst"
from metric_trees import to_svg  # markdown-exec: hide

print(to_svg(res, width=720, height=300))
```

## Mutual-reachability EMST

Density-based hierarchical clustering algorithms such as HDBSCAN[^2] replace raw metric distances with the **mutual-reachability distance** using each point's $k$-th nearest-neighbor core distance $c_k(x)$:

$$
d_{\text{mreach}, k}(x, y) = \max\{ c_k(x),\; c_k(y),\; d(x, y) \}.
$$

Because $\max\{\min_{q \in u} c_k(q), \min_{r \in v} c_k(r), d_{\min}(u, v)\}$ is an exact lower bound on $d_{\text{mreach}, k}$ across any node pair $(u, v)$, [mutual_reachability_emst][metric_trees.emst.mutual_reachability_emst] solves the mutual-reachability MST directly inside Dual-Tree Borůvka without forming an $O(n^2)$ distance matrix.

```python exec="on" source="material-block" session="emst"
from metric_trees import MutualReachability

mr = emst(pts, metric=MutualReachability(k=5), leaf_size=6)
print(f"mreach total weight={mr.total_weight:.3f}, base_cases={mr.stats.base_cases}")
```

## Reference Prim solvers and sparsity bounds

To validate and benchmark Dual-Tree Borůvka, [prim_emst][metric_trees.emst.prim_emst] provides both a matrix-free on-demand $O(n^2)$-time / $O(n)$-memory Prim solver and a precomputed $\binom{n}{2}$ distance-matrix Prim solver. The maximum 1-nearest-neighbor distance $r_1 = \max_{x \in X} d(x, \operatorname{NN}_1(x))$ provides a lower bound on the longest EMST edge $w_{\max}(T^*)$, which is the exact minimum threshold $\epsilon$ needed for the sparse $\epsilon$-neighborhood graph $G_\epsilon$ to remain connected and contain $T^*$.

```python exec="on" source="material-block" session="emst"
from metric_trees import KdTree, dual_knn, prim_emst

ref = prim_emst(pts)
r1 = float(np.max(dual_knn(KdTree(pts), k=1, exclude_self=True).distances))
w_max = float(np.max(res.weights))
print(f"prim diff={abs(ref.total_weight - res.total_weight):.2e}, r1={r1:.3f} <= w_max={w_max:.3f}")
```

## Operations

| Name | Operation | Function |
|---|---|---|
| Exact EMST | Compute minimum spanning tree via Dual-Tree Borůvka | [emst][metric_trees.emst.emst] |
| Mutual-reachability EMST | Compute density-weighted MST via `MutualReachability` | [mutual_reachability_emst][metric_trees.emst.mutual_reachability_emst] |
| Reference Prim MST | Compute on-demand $O(n)$-mem or precomputed $O(n^2)$ Prim MST | [prim_emst][metric_trees.emst.prim_emst] |
| SVG rendering | Plot planar MST overlay and weight histogram | [to_svg][metric_trees.display.to_svg] |

[^1]: March, W. B., Ram, P., & Gray, A. G. (2010). *Fast Euclidean minimum spanning tree: algorithm, analysis, and applications*. ACM SIGKDD, 603–612.
[^2]: Campello, R. J. G. B., Moulavi, D., & Sander, J. (2013). *Density-based clustering based on hierarchical density estimates*. PAKDD, 160–172.
