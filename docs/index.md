---
hide:
  - toc
---

<div class="mt-hero-header">
  <h1><code>spatial-trees</code></h1>
  <p class="mt-hero-tagline"><em>Arena-allocated spatial, metric, and ordered indexing trees backed by a pure-Rust core.</em></p>
  <p class="mt-hero-badges">
    <a href="https://github.com/peekxc/spatial-trees/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/peekxc/spatial-trees/ci.yml?branch=main&style=flat-square&logo=githubactions&logoColor=white&label=" alt="CI"></a>
    <a href="https://github.com/peekxc/spatial-trees/actions/workflows/docs.yml"><img src="https://img.shields.io/github/actions/workflow/status/peekxc/spatial-trees/docs.yml?branch=main&style=flat-square&logo=zensical&logoColor=white&label=" alt="Docs"></a>
    <a href="https://github.com/peekxc/spatial-trees/releases"><img src="https://img.shields.io/badge/-v0.1.0-ea580c?style=flat-square&logo=pypi&logoColor=white" alt="Version 0.1.0"></a>
    <a href="https://github.com/peekxc/spatial-trees/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/-3.12--3.14-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python 3.12-3.14"></a>
    <a href="https://github.com/peekxc/spatial-trees/tree/main/crates/spatial_trees-core"><img src="https://img.shields.io/badge/-spatial__trees--core-dea584?style=flat-square&logo=rust&logoColor=black" alt="Rust spatial_trees-core"></a>
    <a href="playground/"><img src="https://img.shields.io/badge/-186.1%20KB%20gzip-654ff0?style=flat-square&logo=webassembly&logoColor=white" alt="WASM 186.1 KB gzip — open live playground"></a>
    <a href="https://github.com/peekxc/spatial-trees/blob/main/LICENSE"><img src="https://img.shields.io/badge/-Apache--2.0-16a34a?style=flat-square&logo=apache&logoColor=white" alt="Apache-2.0 License"></a>
  </p>
</div>

--8<-- "docs/_includes/attribution.html"

`spatial-trees` provides fast spatial, metric, and interval trees for common problems in computational geometry, such as proximity search, metric spanning trees, hierarchical kernel sums, and range queries. The core package is a Rust crate driving both a lightweight Python package and a minimal WebAssembly module (< 200 KB gzipped).

The goal of `spatial-trees` is to be competitive enough for a broad swath of problems without inflating your dependency chain.   

<!-- 
`spatial-trees` indexes Euclidean, $L_p$, and general metric spaces for nearest-neighbor search, range queries, well-separated pair decompositions, exact and approximate metric minimum spanning trees, and hierarchical kernel summation. It also provides segment, interval, and order-statistic B-trees for interval stabbing, union measure, lazy range aggregation, and dynamic 2D box queries—exposed through WebAssembly and a typed NumPy API with zero runtime dependencies beyond NumPy. -->

=== "Trees"

    ```python exec="on" html="1"
    from docs._viz_gallery import gallery_trees_mosaic

    print(gallery_trees_mosaic())
    ```

    <p class="mt-mosaic-caption">Click any card to open its guide, or compare all nine structures in <a href="guides/comparison/">Tree Comparison</a>.</p>

=== "Algorithms & Reference"

    ```python exec="on" html="1"
    from docs._viz_gallery import gallery_algorithms_mosaic

    print(gallery_algorithms_mosaic())
    ```

    <p class="mt-mosaic-caption">Explore supported metrics, generic dual-tree algorithms, verified benchmarks, and the full module API.</p>

## Quickstart

Install from source (requires a Rust toolchain and `uv` or `pip`):

=== "uv"

    ```bash
    uv sync --all-groups && just develop
    ```

=== "pip"

    ```bash
    pip install -e .
    ```

Build an index and query NumPy arrays directly in Rust with the GIL released:

=== "k-d Tree"

    ```python exec="on" source="material-block" session="home-kd"
    import numpy as np
    from spatial_trees import KdTree

    rng = np.random.default_rng(0)
    pts = rng.uniform(-1.0, 1.0, size=(200, 2))
    tree = KdTree(pts, metric="euclidean", leaf_size=8, layout="veb")
    res = tree.query_knn([[0.0, 0.0]], k=4)
    print("nearest indices:", res.indices[0])
    print("nearest distances:", np.round(res.distances[0], 4))
    ```

=== "Cover Tree (Geodesic)"

    ```python exec="on" source="material-block" session="home-ct"
    import numpy as np
    from spatial_trees import CoverTree

    cities = np.radians([[42.36, -71.06], [40.71, -74.01], [51.51, -0.13], [35.68, 139.65]])
    ct = CoverTree(cities, metric="haversine")
    res = ct.query_knn(cities[[0]], k=2)
    print("nearest indices:", res.indices[0])
    print("distances (km):", np.round(res.distances[0] * 6371.0, 1))
    ```

=== "Dual-Tree MST"

    ```python exec="on" source="material-block" session="home-mst"
    import numpy as np
    from spatial_trees import mst

    rng = np.random.default_rng(4)
    pts = rng.normal(size=(500, 2))
    res = mst(pts)
    print(f"edges={len(res.edges)}, total_weight={res.total_weight:.3f}, rounds={res.stats.rounds}")
    ```

=== "Segment & Interval Trees"

    ```python exec="on" source="material-block" session="home-seg"
    from spatial_trees import IntervalTree, SegmentTree

    st = SegmentTree([3.0, 1.0, 4.0, 1.0, 5.0, 9.0])
    st.range_add(1, 4, 2.0)
    print("range sum [1, 5):", st.query(1, 5))

    it = IntervalTree([(0.0, 3.0), (2.0, 5.0), (4.0, 7.0)])
    print("intervals containing 2.5:", it.stab(2.5).tolist())
    ```
