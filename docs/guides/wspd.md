# Well-Separated Pair Decomposition

--8<-- "docs/_includes/attribution.html"

Given a finite metric space $S$ and a separation factor $s > 0$, two disjoint subsets $A, B \subseteq S$ are $s$-well-separated if they can be enclosed by balls $B(c_A, \rho)$ and $B(c_B, \rho)$ of equal radius $\rho = \max(\rho_A, \rho_B)$ separated by at least $s\rho$:

$$
d(c_A, c_B) - 2\rho \ge s\rho \iff d(c_A, c_B) \ge (s + 2)\rho.
$$

A [well-separated pair decomposition (WSPD)](https://en.wikipedia.org/wiki/Well-separated_pair_decomposition)[^1] of $S$ is a family $\mathcal{W} = \{(A_1, B_1), \dots, (A_m, B_m)\}$ of $s$-well-separated pairs such that every unordered pair of distinct-location points $\{p, q\} \subset S$ belongs to $A_i \times B_i$ for a unique index $i \in \{1, \dots, m\}$. Built over a Callahan–Kosaraju [SplitTree][spatial_trees.split_tree.SplitTree], $\mathcal{W}$ has size $m = O(s^d n)$ (or $O(s^{O(d_D)} n)$ over a [GreedyTree][spatial_trees.greedy_tree.GreedyTree] or [CoverTree][spatial_trees.covertree.CoverTree] in a doubling metric space).

```python exec="on" html="1"
import numpy as np
from spatial_trees import Wspd, to_svg

rng = np.random.default_rng(19)
pts = np.vstack(
    [
        rng.normal([2.2, 3.0], 0.75, size=(16, 2)),
        rng.normal([7.6, 6.4], 0.85, size=(16, 2)),
        rng.normal([6.8, 1.8], 0.55, size=(12, 2)),
    ]
)
print(to_svg(Wspd(pts, s=2.5), width=660, height=290))
```

## Geometric algorithms from one decomposition

For any pair $(A, B) \in \mathcal{W}$ and any points $a, a' \in A$ and $b, b' \in B$, the triangle inequality gives $d(a, a') \le 2\rho \le \tfrac{2}{s} d(a, b)$ and $d(a', b') \le \left(1 + \tfrac{4}{s}\right) d(a, b)$. Selecting $s$ appropriately yields linear-time or $O(m \log m)$ solvers for seven classical proximity and graph problems.

=== "Closest & $k$-closest pairs"

    ```python exec="on" source="material-block" session="wspd-apps"
    import numpy as np
    from spatial_trees import SplitTree, Wspd, closest_pair, k_closest_pairs

    rng = np.random.default_rng(7)
    pts = rng.uniform(-10.0, 10.0, size=(200, 2))
    st = SplitTree(pts)
    w = Wspd(st, s=2.5)

    cp = closest_pair(w)
    kcp = k_closest_pairs(w, 5)
    print(f"WSPD pairs={w.n_pairs}, closest={cp}")
    print(f"5-closest dists={np.round(kcp.distances, 4).tolist()}")
    ```

=== "$t$-Spanner"

    ```python exec="on" source="material-block" session="wspd-apps"
    from spatial_trees import t_spanner

    sp = t_spanner(st, t=2.0)
    print(f"edges={len(sp.edges)}, certified stretch<={sp.stretch:.2f}")
    ```

=== "$(1 - \varepsilon)$-Diameter"

    ```python exec="on" source="material-block" session="wspd-apps"
    from spatial_trees import approx_diameter

    diam = approx_diameter(st, eps=0.05)
    print(f"pair={diam.pair}, bracket=[{diam.distance:.3f}, {diam.upper_bound:.3f}]")
    ```

=== "All-NN"

    ```python exec="on" source="material-block" session="wspd-apps"
    exact_nn = w.all_nearest_neighbors(approx=False)
    approx_nn = w.all_nearest_neighbors(approx=True)
    ratio = float(np.max(approx_nn.distances / np.maximum(exact_nn.distances, 1e-15)))
    print(f"exact 1-NN mean={exact_nn.distances.mean():.3f}, max approx ratio={ratio:.3f}")
    ```

=== "Approx & Exact MST"

    ```python exec="on" source="material-block" session="wspd-apps"
    from spatial_trees import approx_mst

    mst_app = approx_mst(st, eps=0.1)
    mst_bcp = w.mst(method="bcp")
    err_pct = 100.0 * (mst_app.total_weight / mst_bcp.total_weight - 1.0)
    print(
        f"exact BCP={mst_bcp.total_weight:.3f}, approx(eps=0.1)={mst_app.total_weight:.3f} (+{err_pct:.2f}%)"
    )
    ```

## Metric WSPDs beyond Euclidean space

Because the underlying Rust `WspdTree` trait depends only on enclosing ball radii and center distances, [Wspd][spatial_trees.wspd.Wspd] also accepts a [GreedyTree][spatial_trees.greedy_tree.GreedyTree] or [CoverTree][spatial_trees.covertree.CoverTree] over any metric space (such as geodesic `haversine` distances on $S^2$).

```python exec="on" source="material-block" session="wspd-metric"
import numpy as np
from spatial_trees import GreedyTree, Wspd, prim_mst

rng = np.random.default_rng(13)
geo = np.column_stack([rng.uniform(-1.2, 1.2, 120), rng.uniform(-2.8, 2.8, 120)])
gt = GreedyTree(geo, metric="haversine")
w_geo = Wspd(gt, s=2.5)
bcp = w_geo.mst(method="bcp")
ref = prim_mst(geo, metric="haversine")
print(
    f"haversine WSPD pairs={w_geo.n_pairs}, exact MST={bcp.total_weight:.4f} (ref={ref.total_weight:.4f})"
)
```

## Separation factors and guarantees

| Problem | Required $s$ | Guarantee | Entry point |
|---|---|---|---|
| Exact closest pair | $s > 2$ | Exact global minimum | [closest_pair][spatial_trees.wspd.closest_pair] |
| Exact $k$-closest pairs | $s > 0$ | Exact sorted $k$ pairs | [k_closest_pairs][spatial_trees.wspd.k_closest_pairs] |
| Geometric $t$-spanner | $s = 4(t + 1) / (t - 1)$ | Graph stretch $\le t$ | [t_spanner][spatial_trees.wspd.t_spanner] |
| All-nearest neighbors | $s > 2$ | Exact or $(1 + 2/s)$-approx | [Wspd.all_nearest_neighbors][spatial_trees.wspd.Wspd.all_nearest_neighbors] |
| $(1 - \varepsilon)$-diameter | $s = 4 / \varepsilon$ | $(1 - \varepsilon)D \le \hat{D} \le D \le U$ | [approx_diameter][spatial_trees.wspd.approx_diameter] |
| $(1 + \varepsilon)$-MST | $s = \max(4/\varepsilon, 2.05)$ | Weight $\le (1 + \varepsilon) w(\mathrm{MST})$ | [approx_mst][spatial_trees.wspd.approx_mst] |
| Exact MST (BCP) | $s > 2$ | Exact MST weight | `wspd.mst(method="bcp")` |

[^1]: Callahan, P. B., & Kosaraju, S. R. (1995). *A decomposition of multidimensional point sets with applications to $k$-nearest-neighbors and $n$-body potential fields*. Journal of the ACM, 42(1), 67–90.
