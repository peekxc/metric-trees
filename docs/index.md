# metric_trees

--8<-- "docs/_includes/attribution.html"

`metric_trees` provides spatial, metric, and ordered indexing trees backed by a pure-Rust core (`metric_trees-core`), zero-copy NumPy bindings (`metric_trees._core`), and accessible inline SVG inspection.

## Overview

The library separates exact spatial/metric trees (`KdTree`, `CoverTree`, `GreedyTree`, `QuadTree`), generic dual-tree traversal algorithms (`dual_knn`, `dual_radius_graph`, Dual-Tree Borůvka `emst`), hierarchical Barnes-Hut kernel sums, and ordered 1D/interval structures (`SegmentTree`, `IntervalTree`, `BTree`, `SpatialBTree`) into a layered architecture with zero runtime dependencies beyond NumPy.

- Pure-Rust arena-allocated trees with optional cache-oblivious van Emde Boas (`"veb"`) compaction and continuous `wasm32-unknown-unknown` compatibility.
- Zero-copy NumPy arrays and compressed sparse row outputs with GIL release during builds and searches.
- Automatic HTML/SVG visual inspection in IPython/Jupyter notebooks alongside standalone [to_svg][metric_trees.display.to_svg] export.

See [Choosing a Tree](guides/comparison.md) for a complete side-by-side comparison of memory size, dimensionality, metric assumptions, strengths, weaknesses, and supported queries across every tree family.

## Quick start

```python exec="on" source="material-block" session="home"
import numpy as np
from metric_trees import KdTree

rng = np.random.default_rng(0)
pts = rng.uniform(-1.0, 1.0, size=(200, 2))
tree = KdTree(pts, metric="euclidean", leaf_size=8, layout="veb")
res = tree.query_knn([[0.0, 0.0]], k=4)
print("nearest indices:", res.indices[0])
print("nearest distances:", np.round(res.distances[0], 4))
```
