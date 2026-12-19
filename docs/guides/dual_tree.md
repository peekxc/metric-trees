# Dual-Tree Search

--8<-- "docs/_includes/attribution.html"

A **dual-tree traversal** evaluates a pairwise geometric query between a query set $Q$ and a reference set $X$ by simultaneously traversing a query tree $T_Q$ and a reference tree $T_X$[^1]. Rather than querying each point $q \in Q$ independently, the traverser scores pairs of nodes $(u, v) \in T_Q \times T_X$ using exact inter-node distance bounds:

$$
d_{\min}(u, v) \le d(q, x) \le d_{\max}(u, v) \qquad \forall\, q \in Q_u,\; x \in X_v.
$$

Following Curtin, March, Ram, Anderson, Gray, and Isbell[^1], any dual-tree algorithm factors into four orthogonal components—**tree pair**, **metric bounds**, **traversal order**, and **pruning rule**—so a single engine runs $k$-NN, fixed-radius graphs, and Dual-Tree Borůvka MST uniformly across `KdTree`, `SplitTree`, `CoverTree`, `GreedyTree`, and `QuadTree`.

## Orthogonal dual-tree architecture

The diagram below illustrates how any pair of `MetricTree` instances feeds node-pair bounds $[d_{\min}(u, v), d_{\max}(u, v)]$ into a pluggable traverser and rule to prune, accept, or descend subtrees without specializing the algorithm per tree type.

```python exec="on" html="1" session="dt-arch"
svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 740 276" width="740" height="276" role="img" aria-label="Curtin-March-Ram-Gray orthogonal dual-tree architecture" style="max-width:100%;height:auto;font-family:Inter,system-ui,sans-serif;">
  <defs>
    <marker id="dt-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#64748b"/>
    </marker>
  </defs>
  <rect x="0.5" y="0.5" width="739" height="275" rx="8" fill="#ffffff" stroke="#d8dee9"/>
  <text x="16" y="24" font-size="12" font-weight="600" fill="#1e293b">Tree-Independent Dual-Tree Engine (Curtin et al., ICML 2013)</text>
  <text x="16" y="40" font-size="10" fill="#64748b">Algorithm = (Query Tree, Ref Tree) x MetricTree Bounds x Traversal Order x DualTreeRule</text>

  <!-- Column 1: Trees -->
  <rect x="16" y="54" width="186" height="206" rx="6" fill="#f8fafc" stroke="#cbd5e1"/>
  <text x="109" y="72" font-size="10.5" font-weight="600" fill="#0f172a" text-anchor="middle">1. MetricTree Pair</text>
  <!-- Mini Query Tree -->
  <text x="64" y="90" font-size="9" font-weight="600" fill="#d63031" text-anchor="middle">Query T_Q</text>
  <line x1="64" y1="103" x2="42" y2="132" stroke="#94a3b8" stroke-width="1.2"/>
  <line x1="64" y1="103" x2="86" y2="132" stroke="#94a3b8" stroke-width="1.2"/>
  <circle cx="64" cy="103" r="8" fill="#ffffff" stroke="#d63031" stroke-width="1.4"/>
  <circle cx="42" cy="132" r="8" fill="#d63031" stroke="#ffffff" stroke-width="1.2"/>
  <text x="42" y="135" font-size="8.5" font-weight="600" fill="#ffffff" text-anchor="middle">u</text>
  <circle cx="86" cy="132" r="8" fill="#ffffff" stroke="#94a3b8" stroke-width="1.2"/>
  <!-- Mini Ref Tree -->
  <text x="152" y="90" font-size="9" font-weight="600" fill="#0984e3" text-anchor="middle">Ref T_X</text>
  <line x1="152" y1="103" x2="130" y2="132" stroke="#94a3b8" stroke-width="1.2"/>
  <line x1="152" y1="103" x2="174" y2="132" stroke="#94a3b8" stroke-width="1.2"/>
  <circle cx="152" cy="103" r="8" fill="#ffffff" stroke="#0984e3" stroke-width="1.4"/>
  <circle cx="130" cy="132" r="8" fill="#ffffff" stroke="#94a3b8" stroke-width="1.2"/>
  <circle cx="174" cy="132" r="8" fill="#0984e3" stroke="#ffffff" stroke-width="1.2"/>
  <text x="174" y="135" font-size="8.5" font-weight="600" fill="#ffffff" text-anchor="middle">v</text>
  <!-- Pair link -->
  <path d="M 50 138 Q 108 164 166 138" fill="none" stroke="#6c5ce7" stroke-width="1.5" stroke-dasharray="3,2"/>
  <text x="109" y="164" font-size="8.5" font-weight="600" fill="#6c5ce7" text-anchor="middle">[d_min(u,v), d_max(u,v)]</text>
  <!-- Supported trees chips -->
  <rect x="24" y="176" width="52" height="19" rx="4" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="50" y="189" font-size="8.5" fill="#334155" text-anchor="middle">KdTree</text>
  <rect x="82" y="176" width="56" height="19" rx="4" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="110" y="189" font-size="8.5" fill="#334155" text-anchor="middle">SplitTree</text>
  <rect x="144" y="176" width="50" height="19" rx="4" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="169" y="189" font-size="8.5" fill="#334155" text-anchor="middle">Quad</text>
  <rect x="34" y="202" width="72" height="19" rx="4" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="70" y="215" font-size="8.5" fill="#334155" text-anchor="middle">CoverTree</text>
  <rect x="114" y="202" width="72" height="19" rx="4" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="150" y="215" font-size="8.5" fill="#334155" text-anchor="middle">GreedyTree</text>
  <text x="109" y="246" font-size="8.5" fill="#64748b" text-anchor="middle">Any MetricTree + TreeMetric</text>

  <!-- Arrow 1 -> 2 -->
  <line x1="202" y1="156" x2="230" y2="156" stroke="#64748b" stroke-width="1.4" marker-end="url(#dt-arr)"/>

  <!-- Column 2: Generic Traverser -->
  <rect x="234" y="54" width="234" height="206" rx="6" fill="#f8fafc" stroke="#cbd5e1"/>
  <text x="351" y="72" font-size="10.5" font-weight="600" fill="#0f172a" text-anchor="middle">2. Pluggable Traverser</text>
  <rect x="248" y="84" width="62" height="22" rx="4" fill="#eef2ff" stroke="#6c5ce7"/>
  <text x="279" y="98" font-size="9" font-weight="600" fill="#4338ca" text-anchor="middle">DFS</text>
  <rect x="318" y="84" width="66" height="22" rx="4" fill="#eef2ff" stroke="#6c5ce7"/>
  <text x="351" y="98" font-size="9" font-weight="600" fill="#4338ca" text-anchor="middle">Best-First</text>
  <rect x="392" y="84" width="62" height="22" rx="4" fill="#eef2ff" stroke="#6c5ce7"/>
  <text x="423" y="98" font-size="9" font-weight="600" fill="#4338ca" text-anchor="middle">BFS</text>

  <rect x="248" y="118" width="206" height="36" rx="5" fill="#ffffff" stroke="#0984e3" stroke-width="1.3"/>
  <text x="351" y="133" font-size="9.5" font-weight="600" fill="#0f172a" text-anchor="middle">score(u, v) / rescore(u, v)</text>
  <text x="351" y="146" font-size="8.5" fill="#64748b" text-anchor="middle">Compare d_min(u, v) vs. query bound B(u)</text>

  <!-- Three outcomes -->
  <rect x="248" y="168" width="62" height="36" rx="5" fill="#fef2f2" stroke="#dc2626"/>
  <text x="279" y="183" font-size="9" font-weight="600" fill="#b91c1c" text-anchor="middle">Prune</text>
  <text x="279" y="196" font-size="8" fill="#991b1b" text-anchor="middle">score = inf</text>

  <rect x="320" y="168" width="62" height="36" rx="5" fill="#f0fdf4" stroke="#16a34a"/>
  <text x="351" y="183" font-size="9" font-weight="600" fill="#15803d" text-anchor="middle">Accept</text>
  <text x="351" y="196" font-size="8" fill="#166534" text-anchor="middle">d_max &lt;= r</text>

  <rect x="392" y="168" width="62" height="36" rx="5" fill="#eff6ff" stroke="#2563eb"/>
  <text x="423" y="183" font-size="9" font-weight="600" fill="#1d4ed8" text-anchor="middle">Descend</text>
  <text x="423" y="196" font-size="8" fill="#1e40af" text-anchor="middle">base_case()</text>

  <text x="351" y="226" font-size="8.5" fill="#64748b" text-anchor="middle">Skip |Q_u| * |X_v| distance calls per prune</text>
  <text x="351" y="246" font-size="8.5" fill="#64748b" text-anchor="middle">Exact parity verified with pruning=False</text>

  <!-- Arrow 2 -> 3 -->
  <line x1="468" y1="156" x2="496" y2="156" stroke="#64748b" stroke-width="1.4" marker-end="url(#dt-arr)"/>

  <!-- Column 3: Pluggable DualTreeRules -->
  <rect x="500" y="54" width="224" height="206" rx="6" fill="#f8fafc" stroke="#cbd5e1"/>
  <text x="612" y="72" font-size="10.5" font-weight="600" fill="#0f172a" text-anchor="middle">3. DualTreeRule Algorithms</text>

  <rect x="514" y="86" width="196" height="46" rx="5" fill="#ffffff" stroke="#0984e3" stroke-width="1.2"/>
  <text x="524" y="103" font-size="9.5" font-weight="600" fill="#0f172a">All-k-NN / Bichromatic k-NN</text>
  <text x="524" y="117" font-size="8.5" fill="#64748b">B(u) = max_q d_k(q); prune if d_min &gt; B(u)</text>

  <rect x="514" y="142" width="196" height="46" rx="5" fill="#ffffff" stroke="#00b894" stroke-width="1.2"/>
  <text x="524" y="159" font-size="9.5" font-weight="600" fill="#0f172a">Fixed-Radius CSR Graph</text>
  <text x="524" y="173" font-size="8.5" fill="#64748b">Prune d_min &gt; r; bulk-accept d_max &lt;= r</text>

  <rect x="514" y="198" width="196" height="46" rx="5" fill="#ffffff" stroke="#d63031" stroke-width="1.2"/>
  <text x="524" y="215" font-size="9.5" font-weight="600" fill="#0f172a">Dual-Tree Boruvka MST</text>
  <text x="524" y="229" font-size="8.5" fill="#64748b">Prune same DSU comp or d_min &gt;= e_max(u)</text>
</svg>"""  # markdown-exec: hide
print(svg)  # markdown-exec: hide
```

## Monochromatic and bichromatic queries

Pass a single tree to [dual_knn][spatial_trees.dual_tree.dual_knn] for monochromatic all-$k$-nearest neighbors, or pass both a query tree and a reference tree for bichromatic search.

```python exec="on" source="material-block" session="dt"
import numpy as np
from spatial_trees import KdTree, dual_knn

rng = np.random.default_rng(12)
pts = np.vstack(
    [
        rng.normal(loc=-4.0, scale=0.6, size=(60, 2)),
        rng.normal(loc=4.0, scale=0.6, size=(60, 2)),
    ]
)
tree = KdTree(pts, leaf_size=8)
knn = dual_knn(tree, k=4, exclude_self=True)
print("shape:", knn.indices.shape, "stats:", knn.stats)
```

Dual-tree radius graphs accept fully contained subtree pairs ($d_{\max}(u, v) \le r$) directly and return a canonical [RadiusGraph][spatial_trees.types.RadiusGraph] in compressed sparse row format.

```python exec="on" source="material-block" session="dt"
from spatial_trees import dual_radius_graph

graph = dual_radius_graph(tree, radius=0.85, exclude_self=True)
print(f"nnz={graph.nnz}, base_cases={graph.stats.base_cases}, prunes={graph.stats.prunes}")
```

## Traversal orders

Three pluggable traversal orders operate on the exact same trees and pruning rules: depth-first (`"dfs"`), priority-queue best-first (`"best_first"`), and level-synchronous breadth-first (`"bfs"`). All three produce identical exact neighbor sets while trading off memory footprint against node-expansion order.

=== "Depth-first"

    ```python exec="on" source="material-block" session="dt-order"
    import numpy as np
    from spatial_trees import KdTree, dual_knn

    rng = np.random.default_rng(5)
    cloud = np.vstack(
        [
            rng.normal(loc=0.0, scale=0.5, size=(80, 2)),
            rng.normal(loc=8.0, scale=0.5, size=(80, 2)),
        ]
    )
    t = KdTree(cloud, leaf_size=8)
    r = dual_knn(t, k=5, traversal="dfs", exclude_self=True)
    print(r.stats)
    ```

=== "Best-first"

    ```python exec="on" source="material-block" session="dt-order"
    r = dual_knn(t, k=5, traversal="best_first", exclude_self=True)
    print(r.stats)
    ```

=== "Breadth-first"

    ```python exec="on" source="material-block" session="dt-order"
    r = dual_knn(t, k=5, traversal="bfs", exclude_self=True)
    print(r.stats)
    ```

## Operations

| Name | Operation | Function |
|---|---|---|
| Dual-tree $k$-NN | Compute all-$k$-NN or bichromatic $k$-NN | [dual_knn][spatial_trees.dual_tree.dual_knn] |
| Dual-tree radius graph | Compute closed-ball CSR graph $B(q, r)$ | [dual_radius_graph][spatial_trees.dual_tree.dual_radius_graph] |
| Diagnostics | Inspect base-case and pruning counts | [TraversalStats][spatial_trees.types.TraversalStats] |

[^1]: Curtin, R. R., March, W. B., Ram, P., Anderson, D. V., Gray, A. G., & Isbell, C. L. (2013). *Tree-independent dual-tree algorithms*. Proceedings of the 30th International Conference on Machine Learning (ICML).
