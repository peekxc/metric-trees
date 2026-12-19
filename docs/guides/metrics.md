# Metrics

--8<-- "docs/_includes/attribution.html"

A [metric space](https://en.wikipedia.org/wiki/Metric_space) $(X, d)$ equips a set $X$ with a distance function $d : X \times X \to [0, \infty)$ satisfying identity of indiscernibles, symmetry, and the triangle inequality:

$$
\begin{aligned}
d(x, y) &= 0 \iff x = y, \\
d(x, y) &= d(y, x), \\
d(x, z) &\le d(x, y) + d(y, z) \qquad \forall\, x, y, z \in X.
\end{aligned}
$$

Every spatial and metric tree in `spatial_trees` relies on these axioms for sound branch-and-bound pruning. Coordinate-partitioning trees ([KdTree][spatial_trees.kdtree.KdTree], [SplitTree][spatial_trees.split_tree.SplitTree], [QuadTree][spatial_trees.quadtree.QuadTree]) additionally require coordinate-separable [$L_p$ norms](https://en.wikipedia.org/wiki/Lp_space) so axis-aligned bounding boxes produce exact lower bounds, whereas pure metric trees ([CoverTree][spatial_trees.covertree.CoverTree], [GreedyTree][spatial_trees.greedy_tree.GreedyTree]) and [mst][spatial_trees.mst.mst] operate over any exact metric satisfying the triangle inequality.

## Normed $L_p$ spaces

For coordinate vectors $x, y \in \mathbb{R}^d$ and exponent $1 \le p < \infty$, the Minkowski ($L_p$) distance decomposes across axes:

$$
\begin{aligned}
d_p(x, y) &= \left( \sum_{j=0}^{d-1} \lvert x_j - y_j \rvert^p \right)^{1/p}, \\
d_\infty(x, y) &= \max_{0 \le j < d} \lvert x_j - y_j \rvert.
\end{aligned}
$$

Because every coordinate contributes independently, [KdTree][spatial_trees.kdtree.KdTree] and [SplitTree][spatial_trees.split_tree.SplitTree] compute tight box-to-point and box-to-box bounds in $O(d)$ time.

=== "Euclidean ($L_2$)"

    ```python exec="on" source="material-block" session="metrics-lp"
    import numpy as np
    from spatial_trees import KdTree

    grid = np.array([[0.0, 0.0], [1.0, 0.0], [0.8, 0.8], [0.0, 1.0]])
    g = KdTree(grid, metric="euclidean").query_radius([[0.0, 0.0]], 1.0)
    print(g.row(0))
    ```

=== "Manhattan ($L_1$)"

    ```python exec="on" source="material-block" session="metrics-lp"
    g = KdTree(grid, metric="manhattan").query_radius([[0.0, 0.0]], 1.0)
    print(g.row(0))
    ```

=== "Chebyshev ($L_\infty$)"

    ```python exec="on" source="material-block" session="metrics-lp"
    g = KdTree(grid, metric="chebyshev").query_radius([[0.0, 0.0]], 1.0)
    print(g.row(0))
    ```

=== "Minkowski ($L_p$)"

    ```python exec="on" source="material-block" session="metrics-lp"
    from spatial_trees import Minkowski

    g = KdTree(grid, metric=Minkowski(3.0)).query_radius([[0.0, 0.0]], 1.0)
    print(g.row(0))
    ```

## Spherical and angular metrics

Directional and geographic data naturally live on spheres rather than flat Euclidean space. Both spherical metrics satisfy the triangle inequality and run directly inside [CoverTree][spatial_trees.covertree.CoverTree], [GreedyTree][spatial_trees.greedy_tree.GreedyTree], and [mst][spatial_trees.mst.mst]:

$$
\begin{aligned}
d_\angle(x, y) &= \arccos\!\left( \frac{\langle x, y \rangle}{\|x\|_2 \, \|y\|_2} \right) \in [0, \pi], \\
d_{\text{hav}}\!\left((\phi_1, \lambda_1), (\phi_2, \lambda_2)\right) &= 2 \arcsin\!\sqrt{\sin^2\!\left(\frac{\phi_2 - \phi_1}{2}\right) + \cos\phi_1 \cos\phi_2 \sin^2\!\left(\frac{\lambda_2 - \lambda_1}{2}\right)} \in [0, \pi].
\end{aligned}
$$

Here $d_\angle$ is the [angular distance](https://en.wikipedia.org/wiki/Cosine_similarity#Angular_distance_and_similarity) on $S^{d-1}$ (unlike raw cosine dissimilarity $1 - \cos\theta$, which violates the triangle inequality), and $d_{\text{hav}}$ is the [haversine](https://en.wikipedia.org/wiki/Haversine_formula) geodesic distance on the unit sphere $S^2$ given 2D `(latitude, longitude)` coordinates in radians.

```python exec="on" source="material-block" session="metrics-geo"
import numpy as np
from spatial_trees import CoverTree, mst

names = ["Boston", "New York", "Chicago", "London", "Tokyo"]
latlon_deg = np.array(
    [
        [42.3601, -71.0589],
        [40.7128, -74.0060],
        [41.8781, -87.6298],
        [51.5074, -0.1278],
        [35.6762, 139.6503],
    ]
)
coords = np.radians(latlon_deg)
earth_km = 6371.0088

ct = CoverTree(coords, metric="haversine")
res = ct.query_knn(coords[[0]], k=3)
for idx, rad in zip(res.indices[0], res.distances[0], strict=True):
    print(f"  {names[idx]:10s}: {rad * earth_km:7.1f} km")

tree = mst(coords, metric="haversine")
print(f"Geodesic MST length: {tree.total_weight * earth_km:.1f} km")
```

## Discrete, compositional, and statistical metrics

Many applications index categorical codes, non-negative abundance vectors, or discrete probability distributions where Euclidean distance distorts relative structure. All five metrics below are exact metrics satisfying the triangle inequality:

$$
\begin{aligned}
d_{\text{H}}(x, y) &= \frac{1}{d} \sum_{j=0}^{d-1} \mathbf{1}[x_j \ne y_j], &
d_{\text{Can}}(x, y) &= \sum_{j=0}^{d-1} \frac{\lvert x_j - y_j \rvert}{\lvert x_j \rvert + \lvert y_j \rvert}, \\[6pt]
d_{\text{J}}(x, y) &= \frac{\sum_{j=0}^{d-1} \lvert x_j - y_j \rvert}{\sum_{j=0}^{d-1} \max(x_j, y_j)}, &
d_{\text{Hel}}(p, q) &= \frac{1}{\sqrt{2}} \left\| \sqrt{\hat{p}} - \sqrt{\hat{q}} \right\|_2, \\[6pt]
d_{\text{JS}}(p, q) &= \sqrt{\tfrac{1}{2} D_{\text{KL}}(\hat{p} \| m) + \tfrac{1}{2} D_{\text{KL}}(\hat{q} \| m)}, &
m &= \tfrac{1}{2}(\hat{p} + \hat{q}).
\end{aligned}
$$

Here $d_{\text{H}}$ is normalized [Hamming distance](https://en.wikipedia.org/wiki/Hamming_distance), $d_{\text{Can}}$ is the [Canberra distance](https://en.wikipedia.org/wiki/Canberra_distance) (taking $0/0 = 0$), $d_{\text{J}}$ is the weighted [Jaccard (Ruzicka) distance](https://en.wikipedia.org/wiki/Jaccard_index#Weighted_Jaccard_similarity_and_distance) on $\mathbb{R}_{\ge 0}^d$ (reducing to standard binary set Jaccard on $\{0, 1\}^d$), and $d_{\text{Hel}}$ and $d_{\text{JS}}$ are the [Hellinger](https://en.wikipedia.org/wiki/Hellinger_distance) and [Jensen–Shannon](https://en.wikipedia.org/wiki/Jensen%E2%80%93Shannon_divergence) metrics on non-negative histograms normalized internally to probability vectors $\hat{p} = p / \sum_j p_j$.

```python exec="on" source="material-block" session="metrics-stat"
import numpy as np
from spatial_trees import GreedyTree

histograms = np.array(
    [
        [0.70, 0.20, 0.10, 0.00],
        [0.65, 0.25, 0.10, 0.00],
        [0.10, 0.10, 0.40, 0.40],
        [0.00, 0.05, 0.45, 0.50],
    ]
)
for metric in ("jensen_shannon", "hellinger", "jaccard", "canberra"):
    gt = GreedyTree(histograms, metric=metric)
    res = gt.query_knn(histograms[[0]], k=3)
    print(
        f"{metric:15s} nn={res.indices[0].tolist()} dist={np.round(res.distances[0], 4).tolist()}"
    )
```

## Density-adjusted and precomputed spaces

Two additional constructions extend metric indexing beyond fixed coordinate formulas:

- **Mutual reachability** ([MutualReachability][spatial_trees.metrics.MutualReachability]): transforms any base metric $d$ using $k$-th neighbor core distances $c_k(x)$ into $d_{\text{mreach}, k}(x, y) = \max\{c_k(x), c_k(y), d(x, y)\}$ for density-aware [MST](mst.md) and hierarchical clustering.
- **Precomputed finite spaces**: supply any symmetric $n \times n$ matrix or $\binom{n}{2}$ condensed distance vector via `CoverTree.from_precomputed`, `GreedyTree.from_precomputed`, or `prim_mst(..., precomputed=True)` to index arbitrary graph shortest-path, edit, or Wasserstein metrics.

## Metric summary

| Metric | Domain | Range | Supported Trees | Specification |
|---|---|---|---|---|
| Euclidean ($L_2$) | $\mathbb{R}^d$ | $[0, \infty)$ | `KdTree`, `SplitTree`, `QuadTree`, `CoverTree`, `GreedyTree` | `"euclidean"`, `"l2"`, `Minkowski(2.0)` |
| Manhattan ($L_1$) | $\mathbb{R}^d$ | $[0, \infty)$ | `KdTree`, `SplitTree`, `CoverTree`, `GreedyTree` | `"manhattan"`, `"l1"`, `Minkowski(1.0)` |
| Chebyshev ($L_\infty$) | $\mathbb{R}^d$ | $[0, \infty)$ | `KdTree`, `SplitTree`, `CoverTree`, `GreedyTree` | `"chebyshev"`, `"linf"`, `Minkowski(math.inf)` |
| Minkowski ($L_p$) | $\mathbb{R}^d$, $p \ge 1$ | $[0, \infty)$ | `KdTree`, `SplitTree`, `CoverTree`, `GreedyTree` | `Minkowski(p)` or `metric="minkowski", p=p` |
| Angular (Cosine) | $\mathbb{R}^d$ | $[0, \pi]$ | `CoverTree`, `GreedyTree` | `"cosine"`, `"angular"` |
| Haversine | $S^2$ (2D rad) | $[0, \pi]$ | `CoverTree`, `GreedyTree` | `"haversine"` |
| Hamming | $\mathbb{R}^d$ | $[0, 1]$ | `CoverTree`, `GreedyTree` | `"hamming"` |
| Canberra | $\mathbb{R}^d$ | $[0, d]$ | `CoverTree`, `GreedyTree` | `"canberra"` |
| Weighted Jaccard | $\mathbb{R}_{\ge 0}^d$ | $[0, 1]$ | `CoverTree`, `GreedyTree` | `"jaccard"`, `"ruzicka"` |
| Jensen–Shannon | $\mathbb{R}_{\ge 0}^d$ | $[0, \sqrt{\ln 2}]$ | `CoverTree`, `GreedyTree` | `"jensen_shannon"`, `"jsd"` |
| Hellinger | $\mathbb{R}_{\ge 0}^d$ | $[0, 1]$ | `CoverTree`, `GreedyTree` | `"hellinger"` |
| Mutual reachability | Any $(X, d)$ | $[0, \infty)$ | `mst(...)` | `MutualReachability(k=..., base=...)` |
| Precomputed | Finite $(X, d)$ | $[0, \infty)$ | `CoverTree`, `GreedyTree`, `prim_mst` | `.from_precomputed(...)` |
