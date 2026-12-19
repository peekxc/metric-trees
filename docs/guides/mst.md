# Minimum Spanning Trees

--8<-- "docs/_includes/attribution.html"

A [minimum spanning tree](https://en.wikipedia.org/wiki/Minimum_spanning_tree) (MST) of a finite metric space $(X, d)$ is a connected acyclic graph $T^*$ over $X$ minimizing total edge weight:

$$
T^* \in \operatorname*{arg\,min}_{T} \sum_{\{u, v\} \in E(T)} d(u, v).
$$

With the default Euclidean metric ($L_2$), $T^*$ is the classical [Euclidean minimum spanning tree](https://en.wikipedia.org/wiki/Euclidean_minimum_spanning_tree) (EMST). `spatial_trees` computes exact metric MSTs via **Dual-Tree Borůvka**[^1]: each Borůvka round locates the shortest outgoing edge from every active connected component in a single dual-tree traversal, pruning subtree pairs that share a component or exceed the query component's current best candidate edge. Pruning is subquadratic on low-dimensional $L_p$ spaces and low-doubling-dimension metric spaces, and degrades toward $O(n^2)$ on unstructured or high-dimensional metrics.

## Computing an MST

Call [mst][spatial_trees.mst.mst] directly on a numeric point array or on any prebuilt metric tree ([KdTree][spatial_trees.kdtree.KdTree], [SplitTree][spatial_trees.split_tree.SplitTree], [CoverTree][spatial_trees.covertree.CoverTree], [GreedyTree][spatial_trees.greedy_tree.GreedyTree], or [QuadTree][spatial_trees.quadtree.QuadTree]). The returned [MstResult][spatial_trees.types.MstResult] stores canonical `(n - 1, 2)` edges (`u < v`) sorted by ascending weight alongside traversal diagnostics.

```python exec="on" source="material-block" session="mst"
import numpy as np
from spatial_trees import mst

rng = np.random.default_rng(21)
pts = np.vstack(
    [
        rng.normal(loc=[-3.0, 0.0], scale=0.55, size=(30, 2)),
        rng.normal(loc=[3.0, 0.5], scale=0.55, size=(30, 2)),
        rng.normal(loc=[0.0, 4.0], scale=0.55, size=(30, 2)),
    ]
)
res = mst(pts, leaf_size=6)
print(f"edges={len(res.edges)}, weight={res.total_weight:.3f}, rounds={res.stats.rounds}")
```

The diagram below plots the resulting spanning tree over the point cloud (highlighting long bridge edges between clusters) beside its edge-weight histogram.

```python exec="on" html="1" session="mst"
from spatial_trees import to_svg  # markdown-exec: hide

print(to_svg(res, width=720, height=300))
```

## General and density-weighted metrics

Because Dual-Tree Borůvka depends only on a sound lower bound $d_{\min}(u, v)$ between tree nodes, [mst][spatial_trees.mst.mst] accepts any supported [metric](metrics.md)—including $L_p$ norms, spherical/statistical metrics, or density-weighted metrics such as [MutualReachability][spatial_trees.metrics.MutualReachability] ($d_{\text{mreach}, k}(x, y) = \max\{c_k(x), c_k(y), d(x, y)\}$[^2])—through the same `metric=` parameter.

```python exec="on" source="material-block" session="mst"
from spatial_trees import MutualReachability

for spec in ("manhattan", "chebyshev", MutualReachability(k=5)):
    tree_res = mst(pts, metric=spec, leaf_size=6)
    print(
        f"{str(spec):28s} weight={tree_res.total_weight:.3f}, base_cases={tree_res.stats.base_cases}"
    )
```

## Reference Prim solvers and WSPD spanning trees

To validate and benchmark Dual-Tree Borůvka—and as a fast baseline on unstructured or high-dimensional metrics where tree pruning weakens—[prim_mst][spatial_trees.mst.prim_mst] provides both a matrix-free on-demand $O(n^2)$-time / $O(n)$-memory Prim solver and a precomputed $\binom{n}{2}$ distance-matrix Prim solver. The maximum 1-nearest-neighbor distance $r_1 = \max_{x \in X} d(x, \operatorname{NN}_1(x))$ provides a lower bound on the longest MST edge $w_{\max}(T^*)$, which is the exact minimum threshold $\epsilon$ needed for the sparse $\epsilon$-neighborhood graph $G_\epsilon$ to remain connected and contain $T^*$. For exact or $(1 + \varepsilon)$-approximate spanning trees extracted directly from a well-separated pair decomposition, see [Wspd.mst][spatial_trees.wspd.Wspd.mst] and [approx_mst][spatial_trees.wspd.approx_mst].

```python exec="on" source="material-block" session="mst"
from spatial_trees import KdTree, dual_knn, prim_mst

ref = prim_mst(pts)
r1 = float(np.max(dual_knn(KdTree(pts), k=1, exclude_self=True).distances))
w_max = float(np.max(res.weights))
print(f"prim diff={abs(ref.total_weight - res.total_weight):.2e}, r1={r1:.3f} <= w_max={w_max:.3f}")
```

## Operations

| Name | Operation | Function |
|---|---|---|
| Dual-Tree Borůvka MST | Compute exact metric MST over any supported metric or tree | [mst][spatial_trees.mst.mst] |
| WSPD exact / approx MST | Compute exact BCP or $(1 + \varepsilon)$-approximate MST from a WSPD | [Wspd.mst][spatial_trees.wspd.Wspd.mst] |
| Reference Prim MST | Compute on-demand $O(n)$-mem or precomputed $O(n^2)$ Prim MST | [prim_mst][spatial_trees.mst.prim_mst] |

[^1]: March, W. B., Ram, P., & Gray, A. G. (2010). *Fast Euclidean minimum spanning tree: algorithm, analysis, and applications*. ACM SIGKDD, 603–612.
[^2]: Campello, R. J. G. B., Moulavi, D., & Sander, J. (2013). *Density-based clustering based on hierarchical density estimates*. PAKDD, 160–172.
