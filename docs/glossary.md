# Glossary

This glossary consolidates the shared mathematical definitions and symbol conventions used across the guides and API reference of `metric_trees`.

## Symbols

| Symbol | Meaning |
|---|---|
| $X$ | Reference point set indexed by zero-based labels $X \cong \{0, \dots, n - 1\}$ |
| $Q$ | Query point set indexed by zero-based labels $Q \cong \{0, \dots, m - 1\}$ |
| $n, m$ | Cardinalities $\lvert X \rvert$ and $\lvert Q \rvert$ |
| $d$ | Ambient coordinate dimension when $X \subset \mathbb{R}^d$ |
| $d(x, y)$ | Metric distance between points $x$ and $y$ |
| $d_p(x, y)$ | Minkowski $L_p$ distance with order $p \ge 1$ |
| $B(q, r)$ | Closed metric ball $\{ x \in X : d(q, x) \le r \}$ |
| $N_k(q)$ | Ordered $k$-nearest neighbors of $q$ in $X$ |
| $R$ | Axis-aligned bounding box (hyper-rectangle) enclosing a node's points |
| $c_k(x)$ | Core distance from $x$ to its $k$-th nearest point in $X$ (counting $x$) |
| $d_{\text{mreach}, k}(x, y)$ | Mutual-reachability distance $\max\{c_k(x), c_k(y), d(x, y)\}$ |
| $T^*$ | Minimum spanning tree over $(X, d)$ |
| $w_x$ | Non-negative or signed scalar weight attached to point $x \in X$ |
| $c_u$ | Weighted centroid of cell $u$: $W_u^{-1} \sum_{x \in X_u} w_x x$ |
| $M_u$ | Symmetric second central moment matrix of cell $u$ |
| $\theta$ | Barnes-Hut opening angle threshold $s_u / \lVert t - c_u \rVert_2 < \theta$ |
| $B = 2t$ | Branching order of a B-tree with minimum degree $t \ge 2$ |
| $z(x, y)$ | Bit-interleaved Morton (Z-order) space-filling curve key |
| $\pi(p_i), r_i$ | Nearest predecessor and insertion radius of $p_i$ in a greedy permutation |

## Terms

Metric space { #metric-space }
:   A pair $(X, d)$ consisting of a set $X$ and a function $d : X \times X \to [0, \infty)$ satisfying identity of indiscernibles ($d(x, y) = 0 \iff x = y$), symmetry ($d(x, y) = d(y, x)$), and the triangle inequality ($d(x, z) \le d(x, y) + d(y, z)$).

Axis-aligned bounding box { #aabb }
:   The smallest Cartesian product of closed coordinate intervals $R = \prod_{j=0}^{d-1} [\ell_j, u_j]$ containing every point in a tree node.

Compressed sparse row { #csr }
:   A three-array sparse graph layout `(indptr, indices, data)` where row $i$ occupies the contiguous slice `indptr[i]:indptr[i + 1]` in `indices` and `data`.

Leaf size { #leaf-size }
:   The upper bound on the number of points stored in a terminal node before spatial partitioning stops.

Sliding midpoint split { #sliding-midpoint }
:   A space-partitioning rule that bisects the longest side of the current cell and slides the cutting hyperplane to the nearest extreme point whenever the midpoint would leave an empty child.

Dual-tree traversal { #dual-tree }
:   A joint search over a query tree $T_Q$ and reference tree $T_X$ that scores node pairs $(u, v)$ using exact inter-node distance bounds to prune or accept whole subtrees.

Mutual-reachability distance { #mutual-reachability }
:   A density-adjusted dissimilarity $d_{\text{mreach}, k}(x, y) = \max\{c_k(x), c_k(y), d(x, y)\}$ pushing points in sparse regions apart before constructing a minimum spanning tree.

Weighted centroid { #weighted-centroid }
:   The weight-normalized mean coordinate $c_u = W_u^{-1} \sum_{x \in X_u} w_x x$ of the points inside a spatial tree cell $u$, used as the expansion center for Barnes-Hut kernel sums.

Second central moment { #second-central-moment }
:   The symmetric $2 \times 2$ covariance-like tensor $M_u = \sum_{x \in X_u} w_x (x - c_u)(x - c_u)^\top$ encoding the spatial spread of a cell around its weighted centroid for order-2 Taylor approximations.

Opening angle { #opening-angle }
:   The dimensionless threshold $\theta \ge 0$ in the Barnes-Hut criterion $s_u / \|t - c_u\|_2 < \theta$ controlling when a far-field cell summary replaces direct summation over the points in $u$.

Elementary interval { #elementary-interval }
:   A singleton endpoint $\{e_i\}$ or open gap $(e_i, e_{i+1})$ induced by sorting the unique endpoints $e_0 < \dots < e_{p-1}$ of a finite interval family, used as the leaf partition of a stabbing segment tree.

Order-statistic B-tree { #order-statistic-btree }
:   A B-tree whose nodes store exact descendant entry counts (`subtree_size`), supporting $O(\log_B n)$ `rank` and `select` queries alongside dynamic insertions, removals, and range scans.

Morton key { #morton-key }
:   An unsigned integer formed by interleaving the binary bits of quantized multidimensional coordinates, mapping nearby spatial cells to nearby linear key ranges.

Centered interval tree { #centered-interval-tree }
:   An $O(m)$-space binary search tree over closed 1D intervals in which each interval is stored exactly once at the highest node whose split point lies inside it, supporting $O(\log m + k)$ stabbing and overlap queries.

Greedy permutation { #greedy-permutation }
:   An ordering $(p_0, \dots, p_{n-1})$ of a finite metric space where each point maximizes its distance to the previously selected prefix, so every prefix $P_k$ forms a metric $r$-net.

Greedy tree { #greedy-tree }
:   A $2n - 1$ node binary hereditary ball tree built by splitting each predecessor leaf along a greedy permutation, storing only a center point and exact covering ball radius per node.

van Emde Boas layout { #veb-layout }
:   A recursive cache-oblivious tree arena ordering that splits a tree of height $h$ at depth $\lfloor h / 2 \rfloor$ and packs the top subtree followed by each bottom subtree contiguously in memory.
