# Spatial B-Trees

--8<-- "docs/_includes/attribution.html"

A **spatial B-tree** indexes a dynamic planar point set $X \subset \mathbb{R}^2$ by quantizing coordinates onto a $32$-bit integer grid $(q_x, q_y)$ via a bit-interleaved [Z-order (Morton) curve](https://en.wikipedia.org/wiki/Z-order_curve) and storing the resulting $64$-bit keys inside a cache-conscious [B-tree](https://en.wikipedia.org/wiki/B-tree) of branching order $B = 2t$ ($t \ge 2$):

$$
z(q_x, q_y) = \sum_{b=0}^{31} \bigl( q_{x,b} \, 2^{2b} + q_{y,b} \, 2^{2b+1} \bigr), \qquad
t - 1 \le k_u \le 2t - 1.
$$

Because $z(q_x, q_y)$ is coordinate-wise monotone and every non-root B-tree node remains between half-full and full across arbitrary updates, [SpatialBTree][spatial_trees.btree.SpatialBTree] supports $O(\log_B n)$ streaming insertions and removals alongside exact axis-aligned box range queries via Morton sub-box decomposition and contiguous key scans.

## Streaming updates and box range queries

Construct a [SpatialBTree][spatial_trees.btree.SpatialBTree] over initial planar coordinates (bulk-loaded bottom-up in $O(n)$ time after sorting), insert or remove points dynamically, and answer exact rectangular queries with `query_box`.

```python exec="on" source="material-block" session="sbt"
import numpy as np
from spatial_trees import SpatialBTree

rng = np.random.default_rng(14)
pts = rng.uniform(0.0, 10.0, size=(120, 2))
sbt = SpatialBTree(pts, bounds=(0.0, 0.0, 10.0, 10.0), order=16)
```

Insert new coordinates or remove existing identifiers without rebuilding the index.

```python exec="on" source="material-block" session="sbt"
added_id = sbt.insert([4.2, 5.1])
removed = sbt.remove(0)
hits = sbt.query_box([3.0, 3.5], [7.0, 7.0])
print(f"active={len(sbt)}, added_id={added_id}, removed={removed}, box hits={len(hits)}")
```

The figure below traces the Morton Z-order traversal across the active points, highlights the query rectangle $[3.0, 7.0] \times [3.5, 7.0]$, and marks the exact points returned by `query_box`.

```python exec="on" html="1" session="sbt"
from spatial_trees import morton_encode  # markdown-exec: hide

live_pts = np.vstack((pts, [[4.2, 5.1]]))  # markdown-exec: hide
mask = np.ones(len(live_pts), dtype=bool)  # markdown-exec: hide
mask[0] = False  # markdown-exec: hide
active_ids = np.flatnonzero(mask)  # markdown-exec: hide
act = live_pts[active_ids]  # markdown-exec: hide
q = np.clip(np.round(act / 10.0 * 65535.0), 0, 65535).astype(np.uint32)  # markdown-exec: hide
z_ord = np.argsort(morton_encode(q))  # markdown-exec: hide
hit_set = set(hits.tolist())  # markdown-exec: hide
w, h, pad = 720, 290, 24  # markdown-exec: hide
sx, sy = (w - 2 * pad) / 10.0, (h - 46 - pad) / 10.0  # markdown-exec: hide
ox, oy = pad, h - pad  # markdown-exec: hide
px = lambda x: ox + x * sx  # markdown-exec: hide
py = lambda y: oy - y * sy  # markdown-exec: hide
poly = " ".join(f"{px(act[i, 0]):.1f},{py(act[i, 1]):.1f}" for i in z_ord)  # markdown-exec: hide
rx, ry = px(3.0), py(7.0)  # markdown-exec: hide
rw, rh = px(7.0) - rx, py(3.5) - ry  # markdown-exec: hide
dots = []  # markdown-exec: hide
for pid in active_ids:  # markdown-exec: hide
    cx, cy = px(live_pts[pid, 0]), py(live_pts[pid, 1])  # markdown-exec: hide
    if pid in hit_set:  # markdown-exec: hide
        dots.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.4" fill="#d63031"/>'
        )  # markdown-exec: hide
    else:  # markdown-exec: hide
        dots.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.2" fill="#475569" opacity="0.65"/>'
        )  # markdown-exec: hide
svg = (  # markdown-exec: hide
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '  # markdown-exec: hide
    f'role="img" aria-label="SpatialBTree Morton curve and 2D box range query" '  # markdown-exec: hide
    f'style="max-width:100%;height:auto;font-family:Inter,system-ui,sans-serif;">'  # markdown-exec: hide
    f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="8" fill="#ffffff" stroke="#d8dee9"/>'  # markdown-exec: hide
    f'<text x="16" y="24" font-size="12" font-weight="600" fill="#1e293b">SpatialBTree: Morton Z-order &amp; box range query</text>'  # markdown-exec: hide
    f'<text x="16" y="40" font-size="10" fill="#64748b">active={len(sbt)}, query=[3.0, 7.0] x [3.5, 7.0], hits={len(hits)} (red)</text>'  # markdown-exec: hide
    f'<polyline points="{poly}" fill="none" stroke="#94a3b8" stroke-width="0.9" stroke-opacity="0.45"/>'  # markdown-exec: hide
    f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{rw:.1f}" height="{rh:.1f}" fill="#d63031" fill-opacity="0.10" stroke="#d63031" stroke-width="1.6" stroke-dasharray="5,3"/>'  # markdown-exec: hide
    + "".join(dots)
    + "</svg>"  # markdown-exec: hide
)  # markdown-exec: hide
print(svg)  # markdown-exec: hide
```

??? info "Comparison with static spatial trees"
    Use [SpatialBTree][spatial_trees.btree.SpatialBTree] when planar points arrive and
    depart dynamically and your primary workload is exact rectangular range filtering over
    a known domain. Prefer [KdTree](kdtree.md), [SplitTree](split_tree.md),
    [QuadTree](quadtree.md), [CoverTree](covertree.md), or [GreedyTree](greedy_tree.md)
    for static point clouds or metric queries ($k$-NN, radius graphs, WSPD, MST, and
    Barnes-Hut kernel sums).

## Space-filling curve encoders

The compiled 2D/3D Morton and 2D [Hilbert curve](https://en.wikipedia.org/wiki/Hilbert_curve) encoders are also exposed directly for constructing custom tile keys and cache-coherent spatial orderings.

=== "Morton (2D and 3D)"

    ```python exec="on" source="material-block" session="sfc"
    import numpy as np
    from spatial_trees import morton_decode, morton_encode

    grid = np.array([[0, 0], [1, 0], [0, 1], [3, 5]], dtype=np.uint32)
    codes = morton_encode(grid)
    print("2D Morton codes:", codes)
    print("round-trip ok:", np.array_equal(morton_decode(codes, dim=2), grid))
    ```

=== "Hilbert (2D)"

    ```python exec="on" source="material-block" session="sfc"
    from spatial_trees import hilbert_decode, hilbert_encode

    h_codes = hilbert_encode(grid, bits=8)
    print("2D Hilbert codes:", h_codes)
    print("round-trip ok:", np.array_equal(hilbert_decode(h_codes, bits=8), grid))
    ```

## Underlying 1D order-statistic B-tree

[BTree][spatial_trees.btree.BTree] exposes the underlying arena-allocated 1D B-tree augmented with exact `subtree_size` counts at every node, supporting $O(\log_B n)$ `rank`, `select` ($\operatorname{select}(\operatorname{rank}(x)) = x$ for unique keys), `predecessor`, `successor`, and batch `range_scan`.

```python exec="on" source="material-block" session="bt1d"
import numpy as np
from spatial_trees import BTree

rng = np.random.default_rng(17)
bt = BTree(np.round(rng.uniform(-20.0, 20.0, size=100), 2), order=12)
bt.insert(3.14, 999)
rk = bt.rank(3.14)
keys_in, vals_in = bt.range_scan(-2.0, 2.0)
print(f"rank(3.14)={rk}, select(rk)={bt.select(rk)}, count in [-2, 2]={len(keys_in)}")
```

## Operations

| Name | Operation | Function |
|---|---|---|
| Dynamic 2D spatial index | Stream single or batch inserts/removals | [SpatialBTree][spatial_trees.btree.SpatialBTree], [SpatialBTree.insert][spatial_trees.btree.SpatialBTree.insert] |
| Box range scan | Return active IDs inside one or many boxes $[l, u] \subset \mathbb{R}^2$ | [SpatialBTree.query_box][spatial_trees.btree.SpatialBTree.query_box] |
| Morton keys | Encode and decode 2D/3D bit-interleaved Z-order keys | [morton_encode][spatial_trees.btree.morton_encode] |
| Hilbert keys | Encode and decode 2D Hilbert curve positions | [hilbert_encode][spatial_trees.btree.hilbert_encode] |
| 1D order-statistic B-tree | Bulk-load, mutate, index by rank (`bt[i:j]`), and count ranges | [BTree][spatial_trees.btree.BTree], [BTree.count_range][spatial_trees.btree.BTree.count_range] |
| Range scan | Evaluate one or many 1D key windows $[l, h]$ | [BTree.range_scan][spatial_trees.btree.BTree.range_scan] |
