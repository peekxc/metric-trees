//! WebAssembly (`wasm-bindgen`) bindings for `spatial_trees-core`.
//!
//! Exposes every arena-allocated tree family (`KdTree`, `CoverTree`, `GreedyTree`, `SplitTree`,
//! `QuadTree`, `SegmentTree`, `IntervalTree`, `BTree`, `SpatialBTree`), the Well-Separated Pair
//! Decomposition (`Wspd`), Dual-Tree Borůvka MST, and planar Barnes-Hut kernel sums using flat
//! `Float64Array` / `Uint32Array` transfers with zero OS-thread or filesystem dependencies.

use std::sync::Arc;

use ndarray::ArrayView2;
use spatial_trees_core::{
    BTree as CoreBTree, CauchyKernel, CentroidSummary, CoverMetric, CoverTree as CoreCoverTree,
    GaussianKernel, GeneralMetric, GreedyTree as CoreGreedyTree, IntervalBoundary, IntervalIndex,
    IntervalTree as CoreIntervalTree, InverseDistanceKernel, InverseSquareKernel,
    KdTree as CoreKdTree, LaplaceKernel, LogarithmicKernel, LpMetric, Matern32Kernel, MetricTree,
    MstMethod, NULL_NODE, OrderedF64, OrderedIndex, Precomputed, QuadTree as CoreQuadTree,
    QuadraticSummary, RangeAggregate, ScalarCauchyKernel, SegmentOp,
    SegmentTree as CoreSegmentTree, SpatialBTree as CoreSpatialBTree, SplitRule,
    SplitTree as CoreSplitTree, TraversalConfig, TreeError, TreeLayout, Wspd as CoreWspd,
    dual_tree_mst, dual_tree_mutual_reachability_mst, evaluate_barnes_hut,
    hilbert_encode_2d as core_hilbert_encode_2d, morton_encode_2d as core_morton_encode_2d,
    prim_mst_coords, union_area_2d as core_union_area_2d,
    union_perimeter_2d as core_union_perimeter_2d,
};
use wasm_bindgen::prelude::*;

fn to_js_err(err: TreeError) -> JsError {
    JsError::new(&err.to_string())
}

fn view_2d(flat: &[f64], dim: usize) -> Result<ArrayView2<'_, f64>, JsError> {
    if dim == 0 {
        return Err(JsError::new("dim must be at least 1"));
    }
    if !flat.len().is_multiple_of(dim) {
        return Err(JsError::new(&format!(
            "flat length {} is not divisible by dim {dim}",
            flat.len()
        )));
    }
    let n = flat.len() / dim;
    ArrayView2::from_shape((n, dim), flat).map_err(|e| JsError::new(&e.to_string()))
}

fn parse_general_metric(metric: &str, p: Option<f64>) -> Result<GeneralMetric, JsError> {
    GeneralMetric::from_spec(metric, p).map_err(to_js_err)
}

fn parse_lp_metric(metric: &str, p: Option<f64>) -> Result<LpMetric, JsError> {
    LpMetric::from_spec(metric, p).map_err(to_js_err)
}

fn flatten_edges(edges: &[[u32; 2]]) -> Vec<u32> {
    let mut out = Vec::with_capacity(edges.len() * 2);
    for &[u, v] in edges {
        out.push(u);
        out.push(v);
    }
    out
}

fn ids_to_i32(ids: &[u32]) -> Vec<i32> {
    ids.iter()
        .map(|&id| if id == NULL_NODE { -1 } else { id as i32 })
        .collect()
}

/// Returns the crate semantic version string.
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

// ---------------------------------------------------------------------------
// Shared Result Types
// ---------------------------------------------------------------------------

/// Fixed-neighborhood $k$-NN result storing row-major `indices` and `distances`.
#[wasm_bindgen]
pub struct WasmKnnResult {
    n_queries: usize,
    k: usize,
    indices: Vec<u32>,
    distances: Vec<f64>,
}

#[wasm_bindgen]
impl WasmKnnResult {
    /// Number of query rows.
    #[wasm_bindgen(getter)]
    pub fn n_queries(&self) -> usize {
        self.n_queries
    }

    /// Number of neighbors returned per query row.
    #[wasm_bindgen(getter)]
    pub fn k(&self) -> usize {
        self.k
    }

    /// Flat row-major `(n_queries * k)` neighbor indices (`Uint32Array`).
    pub fn indices(&self) -> Vec<u32> {
        self.indices.clone()
    }

    /// Flat row-major `(n_queries * k)` neighbor distances (`Float64Array`).
    pub fn distances(&self) -> Vec<f64> {
        self.distances.clone()
    }
}

/// Compressed sparse row (CSR) radius-neighbor graph.
#[wasm_bindgen]
pub struct WasmRadiusGraph {
    indptr: Vec<u32>,
    indices: Vec<u32>,
    data: Vec<f64>,
}

#[wasm_bindgen]
impl WasmRadiusGraph {
    /// Number of query rows.
    #[wasm_bindgen(getter)]
    pub fn n_rows(&self) -> usize {
        self.indptr.len().saturating_sub(1)
    }

    /// Total number of stored neighbor pairs.
    #[wasm_bindgen(getter)]
    pub fn nnz(&self) -> usize {
        self.indices.len()
    }

    /// Row offset array of length `n_rows + 1`.
    pub fn indptr(&self) -> Vec<u32> {
        self.indptr.clone()
    }

    /// Flat neighbor index array of length `nnz`.
    pub fn indices(&self) -> Vec<u32> {
        self.indices.clone()
    }

    /// Flat neighbor distance array of length `nnz`.
    pub fn data(&self) -> Vec<f64> {
        self.data.clone()
    }
}

/// Minimum spanning tree result holding flat `(n - 1) * 2` edges and weights.
#[wasm_bindgen]
pub struct WasmMstResult {
    edges: Vec<u32>,
    weights: Vec<f64>,
}

#[wasm_bindgen]
impl WasmMstResult {
    /// Number of tree edges (`n - 1` when `n >= 1`).
    #[wasm_bindgen(getter)]
    pub fn n_edges(&self) -> usize {
        self.weights.len()
    }

    /// Sum of all tree edge weights.
    #[wasm_bindgen(getter)]
    pub fn total_weight(&self) -> f64 {
        self.weights.iter().sum()
    }

    /// Flat `(n_edges * 2)` vertex index pairs `[u0, v0, u1, v1, ...]`.
    pub fn edges(&self) -> Vec<u32> {
        self.edges.clone()
    }

    /// Edge weights matching `edges`.
    pub fn weights(&self) -> Vec<f64> {
        self.weights.clone()
    }
}

/// Hierarchical planar Barnes-Hut kernel summation result.
#[wasm_bindgen]
pub struct WasmBarnesHutResult {
    values: Vec<f64>,
    direct_evals: u32,
    far_field_evals: u32,
}

#[wasm_bindgen]
impl WasmBarnesHutResult {
    /// Flat output sums (`(m * 2)` for vector kernels, `(m)` for scalar kernels).
    pub fn values(&self) -> Vec<f64> {
        self.values.clone()
    }

    /// Number of direct point-to-point evaluations performed.
    #[wasm_bindgen(getter)]
    pub fn direct_evals(&self) -> u32 {
        self.direct_evals
    }

    /// Number of far-field cell-summary evaluations accepted.
    #[wasm_bindgen(getter)]
    pub fn far_field_evals(&self) -> u32 {
        self.far_field_evals
    }
}

/// Geometric $t$-spanner graph extracted from a WSPD.
#[wasm_bindgen]
pub struct WasmSpannerResult {
    edges: Vec<u32>,
    weights: Vec<f64>,
    stretch: f64,
}

#[wasm_bindgen]
impl WasmSpannerResult {
    /// Number of spanner edges.
    #[wasm_bindgen(getter)]
    pub fn n_edges(&self) -> usize {
        self.weights.len()
    }

    /// Certified worst-case stretch bound $(s + 4) / (s - 4)$ when $s > 4$.
    #[wasm_bindgen(getter)]
    pub fn stretch(&self) -> f64 {
        self.stretch
    }

    /// Flat `(n_edges * 2)` vertex index pairs.
    pub fn edges(&self) -> Vec<u32> {
        self.edges.clone()
    }

    /// Edge weights matching `edges`.
    pub fn weights(&self) -> Vec<f64> {
        self.weights.clone()
    }
}

/// Approximate diameter and certified upper bound extracted from a WSPD.
#[wasm_bindgen]
pub struct WasmDiameterResult {
    u: u32,
    v: u32,
    distance: f64,
    upper_bound: f64,
    approx_ratio: f64,
}

#[wasm_bindgen]
impl WasmDiameterResult {
    /// First endpoint of the representative farthest pair.
    #[wasm_bindgen(getter)]
    pub fn u(&self) -> u32 {
        self.u
    }

    /// Second endpoint of the representative farthest pair.
    #[wasm_bindgen(getter)]
    pub fn v(&self) -> u32 {
        self.v
    }

    /// Exact distance $d(u, v)$ (lower bound on true diameter $D$).
    #[wasm_bindgen(getter)]
    pub fn distance(&self) -> f64 {
        self.distance
    }

    /// Certified upper bound $\ge D$.
    #[wasm_bindgen(getter)]
    pub fn upper_bound(&self) -> f64 {
        self.upper_bound
    }

    /// Certified approximation ratio $1 - 4/s$ when $s > 4$.
    #[wasm_bindgen(getter)]
    pub fn approx_ratio(&self) -> f64 {
        self.approx_ratio
    }
}

/// Exact $k$-closest point pairs sorted by non-decreasing distance.
#[wasm_bindgen]
pub struct WasmClosestPairsResult {
    pairs: Vec<u32>,
    distances: Vec<f64>,
}

#[wasm_bindgen]
impl WasmClosestPairsResult {
    /// Number of returned pairs.
    #[wasm_bindgen(getter)]
    pub fn n_pairs(&self) -> usize {
        self.distances.len()
    }

    /// Flat `(n_pairs * 2)` vertex index pairs `[u0, v0, ...]`.
    pub fn pairs(&self) -> Vec<u32> {
        self.pairs.clone()
    }

    /// Pairwise distances matching `pairs`.
    pub fn distances(&self) -> Vec<f64> {
        self.distances.clone()
    }
}

/// Mutual-reachability MST result holding edges, weights, and per-point core distances.
#[wasm_bindgen]
pub struct WasmMrMstResult {
    edges: Vec<u32>,
    weights: Vec<f64>,
    core_distances: Vec<f64>,
}

#[wasm_bindgen]
impl WasmMrMstResult {
    #[wasm_bindgen(getter)]
    pub fn n_edges(&self) -> usize {
        self.weights.len()
    }

    #[wasm_bindgen(getter)]
    pub fn total_weight(&self) -> f64 {
        self.weights.iter().sum()
    }

    pub fn edges(&self) -> Vec<u32> {
        self.edges.clone()
    }

    pub fn weights(&self) -> Vec<f64> {
        self.weights.clone()
    }

    pub fn core_distances(&self) -> Vec<f64> {
        self.core_distances.clone()
    }
}

/// Flat structural snapshot of a `KdTree` for interactive canvas rendering.
#[wasm_bindgen]
pub struct WasmKdStructure {
    n_nodes: usize,
    dim: usize,
    split_dim: Vec<i32>,
    split_val: Vec<f64>,
    depths: Vec<u32>,
    aabb_mins: Vec<f64>,
    aabb_maxs: Vec<f64>,
}

#[wasm_bindgen]
impl WasmKdStructure {
    #[wasm_bindgen(getter)]
    pub fn n_nodes(&self) -> usize {
        self.n_nodes
    }

    #[wasm_bindgen(getter)]
    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn split_dim(&self) -> Vec<i32> {
        self.split_dim.clone()
    }

    pub fn split_val(&self) -> Vec<f64> {
        self.split_val.clone()
    }

    pub fn depths(&self) -> Vec<u32> {
        self.depths.clone()
    }

    pub fn aabb_mins(&self) -> Vec<f64> {
        self.aabb_mins.clone()
    }

    pub fn aabb_maxs(&self) -> Vec<f64> {
        self.aabb_maxs.clone()
    }
}

/// Flat structural snapshot of a `CoverTree` for interactive canvas rendering.
#[wasm_bindgen]
pub struct WasmCoverStructure {
    n_nodes: usize,
    base: f64,
    point_ids: Vec<u32>,
    parent: Vec<i32>,
    level: Vec<i32>,
    max_dist: Vec<f64>,
    counts: Vec<u32>,
}

#[wasm_bindgen]
impl WasmCoverStructure {
    #[wasm_bindgen(getter)]
    pub fn n_nodes(&self) -> usize {
        self.n_nodes
    }

    #[wasm_bindgen(getter)]
    pub fn base(&self) -> f64 {
        self.base
    }

    pub fn point_ids(&self) -> Vec<u32> {
        self.point_ids.clone()
    }

    pub fn parent(&self) -> Vec<i32> {
        self.parent.clone()
    }

    pub fn level(&self) -> Vec<i32> {
        self.level.clone()
    }

    pub fn max_dist(&self) -> Vec<f64> {
        self.max_dist.clone()
    }

    pub fn counts(&self) -> Vec<u32> {
        self.counts.clone()
    }
}

/// Flat structural snapshot of a `GreedyTree` permutation and insertion radii.
#[wasm_bindgen]
pub struct WasmGreedyStructure {
    order: Vec<u32>,
    predecessors: Vec<i32>,
    radii: Vec<f64>,
}

#[wasm_bindgen]
impl WasmGreedyStructure {
    #[wasm_bindgen(getter)]
    pub fn n_points(&self) -> usize {
        self.order.len()
    }

    pub fn order(&self) -> Vec<u32> {
        self.order.clone()
    }

    pub fn predecessors(&self) -> Vec<i32> {
        self.predecessors.clone()
    }

    pub fn radii(&self) -> Vec<f64> {
        self.radii.clone()
    }
}

/// Flat structural snapshot of a Callahan–Kosaraju `SplitTree`.
#[wasm_bindgen]
pub struct WasmSplitStructure {
    n_nodes: usize,
    dim: usize,
    split_dim: Vec<i32>,
    split_val: Vec<f64>,
    radii: Vec<f64>,
    depths: Vec<u32>,
    aabb_mins: Vec<f64>,
    aabb_maxs: Vec<f64>,
}

#[wasm_bindgen]
impl WasmSplitStructure {
    #[wasm_bindgen(getter)]
    pub fn n_nodes(&self) -> usize {
        self.n_nodes
    }

    #[wasm_bindgen(getter)]
    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn split_dim(&self) -> Vec<i32> {
        self.split_dim.clone()
    }

    pub fn split_val(&self) -> Vec<f64> {
        self.split_val.clone()
    }

    pub fn radii(&self) -> Vec<f64> {
        self.radii.clone()
    }

    pub fn depths(&self) -> Vec<u32> {
        self.depths.clone()
    }

    pub fn aabb_mins(&self) -> Vec<f64> {
        self.aabb_mins.clone()
    }

    pub fn aabb_maxs(&self) -> Vec<f64> {
        self.aabb_maxs.clone()
    }
}

/// Enclosing-ball geometry and point memberships of one WSPD pair `(u, v)`.
#[wasm_bindgen]
pub struct WasmPairGeometry {
    a_ids: Vec<u32>,
    b_ids: Vec<u32>,
    center_a: Vec<f64>,
    radius_a: f64,
    center_b: Vec<f64>,
    radius_b: f64,
    center_dist: f64,
}

#[wasm_bindgen]
impl WasmPairGeometry {
    pub fn a_ids(&self) -> Vec<u32> {
        self.a_ids.clone()
    }

    pub fn b_ids(&self) -> Vec<u32> {
        self.b_ids.clone()
    }

    pub fn center_a(&self) -> Vec<f64> {
        self.center_a.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn radius_a(&self) -> f64 {
        self.radius_a
    }

    pub fn center_b(&self) -> Vec<f64> {
        self.center_b.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn radius_b(&self) -> f64 {
        self.radius_b
    }

    #[wasm_bindgen(getter)]
    pub fn center_dist(&self) -> f64 {
        self.center_dist
    }
}

/// Flat structural snapshot of a 2D `QuadTree` including Barnes-Hut centroids.
#[wasm_bindgen]
pub struct WasmQuadStructure {
    n_nodes: usize,
    children: Vec<i32>,
    depths: Vec<u32>,
    counts: Vec<u32>,
    cell_centers: Vec<f64>,
    cell_sides: Vec<f64>,
    centroids: Vec<f64>,
    total_weight: Vec<f64>,
}

#[wasm_bindgen]
impl WasmQuadStructure {
    #[wasm_bindgen(getter)]
    pub fn n_nodes(&self) -> usize {
        self.n_nodes
    }

    pub fn children(&self) -> Vec<i32> {
        self.children.clone()
    }

    pub fn depths(&self) -> Vec<u32> {
        self.depths.clone()
    }

    pub fn counts(&self) -> Vec<u32> {
        self.counts.clone()
    }

    pub fn cell_centers(&self) -> Vec<f64> {
        self.cell_centers.clone()
    }

    pub fn cell_sides(&self) -> Vec<f64> {
        self.cell_sides.clone()
    }

    pub fn centroids(&self) -> Vec<f64> {
        self.centroids.clone()
    }

    pub fn total_weight(&self) -> Vec<f64> {
        self.total_weight.clone()
    }
}

fn wrap_knn(res: spatial_trees_core::KnnResult) -> WasmKnnResult {
    WasmKnnResult {
        n_queries: res.num_queries,
        k: res.k,
        indices: res.indices,
        distances: res.distances,
    }
}

fn wrap_csr(csr: spatial_trees_core::CsrGraph) -> WasmRadiusGraph {
    WasmRadiusGraph {
        indptr: csr.indptr.into_iter().map(|v| v as u32).collect(),
        indices: csr.indices,
        data: csr.data,
    }
}

fn wrap_mst(res: spatial_trees_core::MstResult) -> WasmMstResult {
    WasmMstResult {
        edges: flatten_edges(&res.edges),
        weights: res.weights,
    }
}

// ---------------------------------------------------------------------------
// Metric & Spatial Trees
// ---------------------------------------------------------------------------

/// Arena-allocated $k$-d tree supporting $L_p$ metrics and vEB compaction.
#[wasm_bindgen]
pub struct KdTree {
    inner: CoreKdTree<LpMetric>,
}

#[wasm_bindgen]
impl KdTree {
    /// Builds a `KdTree` from flat row-major `(n * dim)` coordinates.
    #[wasm_bindgen(constructor)]
    pub fn new(
        points: &[f64],
        dim: usize,
        metric: Option<String>,
        p: Option<f64>,
        leaf_size: Option<usize>,
        split_rule: Option<String>,
    ) -> Result<Self, JsError> {
        let view = view_2d(points, dim)?;
        let lp = parse_lp_metric(metric.as_deref().unwrap_or("euclidean"), p)?;
        let rule = SplitRule::from_name(split_rule.as_deref().unwrap_or("sliding_midpoint"))
            .map_err(to_js_err)?;
        let inner =
            CoreKdTree::build(view, lp, leaf_size.unwrap_or(16), rule).map_err(to_js_err)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter)]
    pub fn n_points(&self) -> usize {
        self.inner.num_points()
    }

    #[wasm_bindgen(getter)]
    pub fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[wasm_bindgen(getter)]
    pub fn n_nodes(&self) -> usize {
        self.inner.num_nodes()
    }

    #[wasm_bindgen(getter)]
    pub fn height(&self) -> u32 {
        self.inner.height()
    }

    /// Reorders the arena into `"dfs"`, `"bfs"`, or `"veb"` layout.
    pub fn compact(&mut self, layout: &str) -> Result<(), JsError> {
        let lay = TreeLayout::from_name(layout).map_err(to_js_err)?;
        self.inner.compact(lay);
        Ok(())
    }

    /// Exact or $(1 + \varepsilon)$-approximate $k$-NN query.
    pub fn query_knn(
        &self,
        queries: &[f64],
        k: usize,
        eps: Option<f64>,
    ) -> Result<WasmKnnResult, JsError> {
        let view = view_2d(queries, self.inner.dim())?;
        let res = self
            .inner
            .query_knn_approx(view, k, eps.unwrap_or(0.0))
            .map_err(to_js_err)?;
        Ok(wrap_knn(res))
    }

    /// Fixed-radius query returning a CSR graph.
    pub fn query_radius(&self, queries: &[f64], radius: f64) -> Result<WasmRadiusGraph, JsError> {
        let view = view_2d(queries, self.inner.dim())?;
        Ok(wrap_csr(
            self.inner.query_radius(view, radius).map_err(to_js_err)?,
        ))
    }

    /// Counts reference points within closed ball `radius` per query row.
    pub fn count_radius(&self, queries: &[f64], radius: f64) -> Result<Vec<u32>, JsError> {
        let view = view_2d(queries, self.inner.dim())?;
        let counts = self.inner.count_radius(view, radius).map_err(to_js_err)?;
        Ok(counts.into_iter().map(|c| c as u32).collect())
    }

    /// Returns sorted point indices inside closed box `[low, high]`.
    pub fn query_box(&self, low: &[f64], high: &[f64]) -> Result<Vec<u32>, JsError> {
        self.inner.query_box(low, high).map_err(to_js_err)
    }

    /// Exact minimum spanning tree via Dual-Tree Borůvka.
    pub fn mst(&self) -> Result<WasmMstResult, JsError> {
        let res = dual_tree_mst(&self.inner, TraversalConfig::default()).map_err(to_js_err)?;
        Ok(wrap_mst(res))
    }

    /// Returns a flat structural snapshot for canvas/SVG visualization.
    pub fn structure_flat(&self) -> WasmKdStructure {
        let s = self.inner.structure();
        WasmKdStructure {
            n_nodes: s.n_nodes,
            dim: s.dim,
            split_dim: ids_to_i32(&s.split_dim),
            split_val: s.split_val,
            depths: s.depth,
            aabb_mins: s.aabb_mins,
            aabb_maxs: s.aabb_maxs,
        }
    }
}

/// Dynamic simplified nearest-ancestor cover tree over arbitrary metric spaces.
#[wasm_bindgen]
pub struct CoverTree {
    inner: CoreCoverTree,
}

#[wasm_bindgen]
impl CoverTree {
    /// Builds a `CoverTree` from flat row-major `(n * dim)` coordinates.
    #[wasm_bindgen(constructor)]
    pub fn new(
        points: &[f64],
        dim: usize,
        metric: Option<String>,
        p: Option<f64>,
        base: Option<f64>,
    ) -> Result<Self, JsError> {
        let view = view_2d(points, dim)?;
        let gm = parse_general_metric(metric.as_deref().unwrap_or("euclidean"), p)?;
        let inner = CoreCoverTree::build(view, CoverMetric::from(gm), base.unwrap_or(1.3))
            .map_err(to_js_err)?;
        Ok(Self { inner })
    }

    /// Builds a `CoverTree` from a flat row-major `n * n` symmetric distance matrix.
    pub fn from_square(matrix: &[f64], n: usize, base: Option<f64>) -> Result<Self, JsError> {
        let pre = Precomputed::from_square(n, matrix).map_err(to_js_err)?;
        let inner = CoreCoverTree::from_precomputed(pre, base.unwrap_or(1.3)).map_err(to_js_err)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter)]
    pub fn n_points(&self) -> usize {
        self.inner.num_points()
    }

    #[wasm_bindgen(getter)]
    pub fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[wasm_bindgen(getter)]
    pub fn n_nodes(&self) -> usize {
        self.inner.num_logical_nodes()
    }

    #[wasm_bindgen(getter)]
    pub fn height(&self) -> u32 {
        self.inner.height()
    }

    #[wasm_bindgen(getter)]
    pub fn root_radius(&self) -> f64 {
        self.inner.root_radius()
    }

    /// Inserts flat row-major coordinates and returns their assigned point IDs.
    pub fn insert(&mut self, points: &[f64]) -> Result<Vec<u32>, JsError> {
        let view = view_2d(points, self.inner.dim())?;
        self.inner.insert(view).map_err(to_js_err)
    }

    /// Removes the given caller point IDs.
    pub fn remove(&mut self, indices: &[u32]) -> Result<(), JsError> {
        self.inner.remove(indices).map_err(to_js_err)
    }

    /// Rebuilds the flat read-only arena contiguously.
    pub fn compact(&mut self) {
        self.inner.compact();
    }

    pub fn query_knn(
        &self,
        queries: &[f64],
        k: usize,
        eps: Option<f64>,
    ) -> Result<WasmKnnResult, JsError> {
        let view = view_2d(queries, self.inner.dim())?;
        let res = self
            .inner
            .query_knn_approx(view, k, eps.unwrap_or(0.0))
            .map_err(to_js_err)?;
        Ok(wrap_knn(res))
    }

    pub fn query_radius(&self, queries: &[f64], radius: f64) -> Result<WasmRadiusGraph, JsError> {
        let view = view_2d(queries, self.inner.dim())?;
        Ok(wrap_csr(
            self.inner.query_radius(view, radius).map_err(to_js_err)?,
        ))
    }

    pub fn count_radius(&self, queries: &[f64], radius: f64) -> Result<Vec<u32>, JsError> {
        let view = view_2d(queries, self.inner.dim())?;
        let counts = self.inner.count_radius(view, radius).map_err(to_js_err)?;
        Ok(counts.into_iter().map(|c| c as u32).collect())
    }

    pub fn mst(&self) -> Result<WasmMstResult, JsError> {
        let res = dual_tree_mst(&self.inner, TraversalConfig::default()).map_err(to_js_err)?;
        Ok(wrap_mst(res))
    }

    /// Returns a flat structural snapshot of the cover-tree hierarchy.
    pub fn structure_flat(&self) -> WasmCoverStructure {
        let s = self.inner.structure();
        WasmCoverStructure {
            n_nodes: s.n_nodes,
            base: s.base,
            point_ids: s.point_ids,
            parent: ids_to_i32(&s.parent),
            level: s.level,
            max_dist: s.max_dist,
            counts: s.counts,
        }
    }
}

/// Binary hereditary greedy ball tree over arbitrary metric spaces.
#[wasm_bindgen]
pub struct GreedyTree {
    inner: CoreGreedyTree,
}

#[wasm_bindgen]
impl GreedyTree {
    #[wasm_bindgen(constructor)]
    pub fn new(
        points: &[f64],
        dim: usize,
        metric: Option<String>,
        p: Option<f64>,
        start: Option<usize>,
    ) -> Result<Self, JsError> {
        let view = view_2d(points, dim)?;
        let gm = parse_general_metric(metric.as_deref().unwrap_or("euclidean"), p)?;
        let inner = CoreGreedyTree::build(view, gm, start.unwrap_or(0)).map_err(to_js_err)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter)]
    pub fn n_points(&self) -> usize {
        self.inner.num_points()
    }

    #[wasm_bindgen(getter)]
    pub fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[wasm_bindgen(getter)]
    pub fn n_nodes(&self) -> usize {
        self.inner.num_nodes()
    }

    #[wasm_bindgen(getter)]
    pub fn height(&self) -> u32 {
        self.inner.height()
    }

    pub fn compact(&mut self, layout: &str) -> Result<(), JsError> {
        let lay = TreeLayout::from_name(layout).map_err(to_js_err)?;
        self.inner.compact(lay);
        Ok(())
    }

    /// Returns the first `k` landmarks of the greedy permutation.
    pub fn prefix_net(&self, k: usize) -> Vec<u32> {
        self.inner.prefix_net(k).to_vec()
    }

    /// Returns a nested metric $r$-net at scale `radius`.
    pub fn net_at_radius(&self, radius: f64) -> Result<Vec<u32>, JsError> {
        if !radius.is_finite() || radius < 0.0 {
            return Err(JsError::new("radius must be finite and non-negative"));
        }
        Ok(self.inner.net_at_radius(radius).to_vec())
    }

    pub fn query_knn(
        &self,
        queries: &[f64],
        k: usize,
        eps: Option<f64>,
    ) -> Result<WasmKnnResult, JsError> {
        let view = view_2d(queries, self.inner.dim())?;
        let res = self
            .inner
            .query_knn(view, k, eps.unwrap_or(0.0))
            .map_err(to_js_err)?;
        Ok(wrap_knn(res))
    }

    pub fn query_radius(&self, queries: &[f64], radius: f64) -> Result<WasmRadiusGraph, JsError> {
        let view = view_2d(queries, self.inner.dim())?;
        Ok(wrap_csr(
            self.inner.query_radius(view, radius).map_err(to_js_err)?,
        ))
    }

    pub fn count_radius(&self, queries: &[f64], radius: f64) -> Result<Vec<u32>, JsError> {
        let view = view_2d(queries, self.inner.dim())?;
        let counts = self.inner.count_radius(view, radius).map_err(to_js_err)?;
        Ok(counts.into_iter().map(|c| c as u32).collect())
    }

    pub fn mst(&self) -> Result<WasmMstResult, JsError> {
        let res = dual_tree_mst(&self.inner, TraversalConfig::default()).map_err(to_js_err)?;
        Ok(wrap_mst(res))
    }

    /// Returns the greedy permutation order, predecessors, and insertion radii.
    pub fn structure_flat(&self) -> WasmGreedyStructure {
        let s = self.inner.structure();
        WasmGreedyStructure {
            order: s.permutation,
            predecessors: ids_to_i32(&s.predecessors),
            radii: s.insertion_radii,
        }
    }
}

/// Callahan–Kosaraju fair split tree built in worst-case $O(d n \log n)$ time.
#[wasm_bindgen]
pub struct SplitTree {
    inner: Arc<CoreSplitTree<LpMetric>>,
}

#[wasm_bindgen]
impl SplitTree {
    #[wasm_bindgen(constructor)]
    pub fn new(
        points: &[f64],
        dim: usize,
        metric: Option<String>,
        p: Option<f64>,
    ) -> Result<Self, JsError> {
        let view = view_2d(points, dim)?;
        let lp = parse_lp_metric(metric.as_deref().unwrap_or("euclidean"), p)?;
        let tree = CoreSplitTree::build(view, lp).map_err(to_js_err)?;
        Ok(Self {
            inner: Arc::new(tree),
        })
    }

    #[wasm_bindgen(getter)]
    pub fn n_points(&self) -> usize {
        self.inner.num_points()
    }

    #[wasm_bindgen(getter)]
    pub fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[wasm_bindgen(getter)]
    pub fn n_nodes(&self) -> usize {
        self.inner.num_nodes()
    }

    #[wasm_bindgen(getter)]
    pub fn height(&self) -> u32 {
        self.inner.height()
    }

    #[wasm_bindgen(getter)]
    pub fn root_radius(&self) -> f64 {
        self.inner.root_radius()
    }

    /// Returns the enclosing ball radius $\rho_u$ of arena node `node`.
    pub fn enclosing_radius(&self, node: u32) -> Result<f64, JsError> {
        if (node as usize) >= self.inner.num_nodes() {
            return Err(JsError::new("node index out of range"));
        }
        Ok(self.inner.enclosing_radius(node))
    }

    pub fn compact(&mut self, layout: &str) -> Result<(), JsError> {
        let lay = TreeLayout::from_name(layout).map_err(to_js_err)?;
        Arc::make_mut(&mut self.inner).compact(lay);
        Ok(())
    }

    pub fn query_knn(
        &self,
        queries: &[f64],
        k: usize,
        eps: Option<f64>,
    ) -> Result<WasmKnnResult, JsError> {
        let view = view_2d(queries, self.inner.dim())?;
        let res = self
            .inner
            .query_knn_approx(view, k, eps.unwrap_or(0.0))
            .map_err(to_js_err)?;
        Ok(wrap_knn(res))
    }

    pub fn query_radius(&self, queries: &[f64], radius: f64) -> Result<WasmRadiusGraph, JsError> {
        let view = view_2d(queries, self.inner.dim())?;
        Ok(wrap_csr(
            self.inner.query_radius(view, radius).map_err(to_js_err)?,
        ))
    }

    pub fn count_radius(&self, queries: &[f64], radius: f64) -> Result<Vec<u32>, JsError> {
        let view = view_2d(queries, self.inner.dim())?;
        let counts = self.inner.count_radius(view, radius).map_err(to_js_err)?;
        Ok(counts.into_iter().map(|c| c as u32).collect())
    }

    pub fn query_box(&self, low: &[f64], high: &[f64]) -> Result<Vec<u32>, JsError> {
        self.inner.query_box(low, high).map_err(to_js_err)
    }

    pub fn mst(&self) -> Result<WasmMstResult, JsError> {
        let res =
            dual_tree_mst(self.inner.as_ref(), TraversalConfig::default()).map_err(to_js_err)?;
        Ok(wrap_mst(res))
    }

    /// Returns a flat structural snapshot of split hyperplanes, boxes, and enclosing radii.
    pub fn structure_flat(&self) -> WasmSplitStructure {
        let s = self.inner.structure();
        WasmSplitStructure {
            n_nodes: s.n_nodes,
            dim: s.dim,
            split_dim: ids_to_i32(&s.split_dim),
            split_val: s.split_val,
            radii: s.radii,
            depths: s.depth,
            aabb_mins: s.aabb_mins,
            aabb_maxs: s.aabb_maxs,
        }
    }
}

/// Well-Separated Pair Decomposition (WSPD) over a `SplitTree`.
#[wasm_bindgen]
pub struct Wspd {
    wspd: CoreWspd,
    tree: Arc<CoreSplitTree<LpMetric>>,
}

#[wasm_bindgen]
impl Wspd {
    /// Builds a `SplitTree` and its $s$-WSPD from flat row-major coordinates (default `s = 2.5`).
    #[wasm_bindgen(constructor)]
    pub fn new(points: &[f64], dim: usize, s: Option<f64>) -> Result<Self, JsError> {
        let view = view_2d(points, dim)?;
        let tree = Arc::new(CoreSplitTree::build(view, LpMetric::Euclidean).map_err(to_js_err)?);
        let wspd = CoreWspd::build(tree.as_ref(), s.unwrap_or(2.5)).map_err(to_js_err)?;
        Ok(Self { wspd, tree })
    }

    /// Builds an $s$-WSPD sharing an existing `SplitTree` without copying.
    pub fn from_split_tree(tree: &SplitTree, s: f64) -> Result<Self, JsError> {
        let shared = Arc::clone(&tree.inner);
        let wspd = CoreWspd::build(shared.as_ref(), s).map_err(to_js_err)?;
        Ok(Self { wspd, tree: shared })
    }

    #[wasm_bindgen(getter)]
    pub fn s(&self) -> f64 {
        self.wspd.separation()
    }

    #[wasm_bindgen(getter)]
    pub fn n_points(&self) -> usize {
        self.wspd.num_points()
    }

    #[wasm_bindgen(getter)]
    pub fn n_pairs(&self) -> usize {
        self.wspd.num_pairs()
    }

    /// Flat `(n_pairs * 2)` node-pair IDs.
    pub fn pairs(&self) -> Vec<u32> {
        flatten_edges(self.wspd.pairs())
    }

    /// Exact closest pair `[u, v, dist]` encoded as a 3-element `Float64Array` (empty if $n < 2$).
    pub fn closest_pair(&self) -> Result<Vec<f64>, JsError> {
        match self
            .wspd
            .closest_pair(self.tree.as_ref())
            .map_err(to_js_err)?
        {
            Some(([u, v], d)) => Ok(vec![f64::from(u), f64::from(v), d]),
            None => Ok(Vec::new()),
        }
    }

    /// Exact $k$ closest pairs sorted by ascending distance.
    pub fn k_closest_pairs(&self, k: usize) -> WasmClosestPairsResult {
        let items = self.wspd.k_closest_pairs(self.tree.as_ref(), k);
        let mut pairs = Vec::with_capacity(items.len() * 2);
        let mut distances = Vec::with_capacity(items.len());
        for ([u, v], d) in items {
            pairs.push(u);
            pairs.push(v);
            distances.push(d);
        }
        WasmClosestPairsResult { pairs, distances }
    }

    /// Representative geometric $t$-spanner graph.
    pub fn spanner(&self) -> WasmSpannerResult {
        let sp = self.wspd.spanner(self.tree.as_ref());
        WasmSpannerResult {
            edges: flatten_edges(&sp.edges),
            weights: sp.weights,
            stretch: sp.stretch,
        }
    }

    /// $(1 - 4/s)$-approximate diameter and certified upper bound.
    pub fn diameter(&self) -> WasmDiameterResult {
        let d = self.wspd.diameter(self.tree.as_ref());
        WasmDiameterResult {
            u: d.pair[0],
            v: d.pair[1],
            distance: d.distance,
            upper_bound: d.upper_bound,
            approx_ratio: d.approx_ratio,
        }
    }

    /// Exact (`approx=false`, default) or $(1 + 2/s)$-approximate (`approx=true`) all-1-NN.
    pub fn all_nearest_neighbors(&self, approx: Option<bool>) -> Result<WasmKnnResult, JsError> {
        let res = self
            .wspd
            .all_nearest_neighbors(self.tree.as_ref(), approx.unwrap_or(false))
            .map_err(to_js_err)?;
        Ok(wrap_knn(res))
    }

    /// Approximate (`"approx"`) or exact (`"bcp"`) minimum spanning tree from this WSPD.
    pub fn mst(&self, method: Option<String>) -> Result<WasmMstResult, JsError> {
        let m = MstMethod::from_name(method.as_deref().unwrap_or("approx")).map_err(to_js_err)?;
        let res = self.wspd.mst(self.tree.as_ref(), m).map_err(to_js_err)?;
        Ok(wrap_mst(res))
    }

    /// Returns the enclosing-ball geometry and point subsets of WSPD pair `index`.
    pub fn pair_geometry(&self, index: usize) -> Result<WasmPairGeometry, JsError> {
        let pairs = self.wspd.pairs();
        let &[u, v] = pairs
            .get(index)
            .ok_or_else(|| JsError::new("pair index out of range"))?;
        let d = self.tree.dim();
        let box_u = self.tree.node_aabb(u);
        let box_v = self.tree.node_aabb(v);
        let center_a: Vec<f64> = (0..d)
            .map(|j| 0.5 * (box_u.min[j] + box_u.max[j]))
            .collect();
        let center_b: Vec<f64> = (0..d)
            .map(|j| 0.5 * (box_v.min[j] + box_v.max[j]))
            .collect();
        Ok(WasmPairGeometry {
            a_ids: self.tree.point_slice(u).to_vec(),
            b_ids: self.tree.point_slice(v).to_vec(),
            center_a,
            radius_a: self.tree.enclosing_radius(u),
            center_b,
            radius_b: self.tree.enclosing_radius(v),
            center_dist: self.tree.center_distance(u, v),
        })
    }
}

/// Planar 2D quadtree supporting spatial queries and $O(n \log n)$ Barnes-Hut kernel sums.
#[wasm_bindgen]
pub struct QuadTree {
    inner: CoreQuadTree,
}

#[wasm_bindgen]
impl QuadTree {
    #[wasm_bindgen(constructor)]
    pub fn new(
        points: &[f64],
        weights: Option<Vec<f64>>,
        leaf_size: Option<usize>,
        max_depth: Option<u32>,
    ) -> Result<Self, JsError> {
        let view = view_2d(points, 2)?;
        let inner = CoreQuadTree::build(
            view,
            weights.as_deref(),
            leaf_size.unwrap_or(8),
            max_depth.unwrap_or(32),
        )
        .map_err(to_js_err)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter)]
    pub fn n_points(&self) -> usize {
        self.inner.num_points()
    }

    #[wasm_bindgen(getter)]
    pub fn n_nodes(&self) -> usize {
        self.inner.num_nodes()
    }

    #[wasm_bindgen(getter)]
    pub fn height(&self) -> u32 {
        self.inner.height()
    }

    pub fn query_box(
        &self,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
    ) -> Result<Vec<u32>, JsError> {
        self.inner
            .query_box([min_x, min_y], [max_x, max_y])
            .map_err(to_js_err)
    }

    pub fn query_knn(&self, queries: &[f64], k: usize) -> Result<WasmKnnResult, JsError> {
        let view = view_2d(queries, 2)?;
        Ok(wrap_knn(self.inner.query_knn(view, k).map_err(to_js_err)?))
    }

    pub fn query_radius(&self, queries: &[f64], radius: f64) -> Result<WasmRadiusGraph, JsError> {
        let view = view_2d(queries, 2)?;
        Ok(wrap_csr(
            self.inner.query_radius(view, radius).map_err(to_js_err)?,
        ))
    }

    pub fn count_radius(&self, queries: &[f64], radius: f64) -> Result<Vec<u32>, JsError> {
        let view = view_2d(queries, 2)?;
        let counts = self.inner.count_radius(view, radius).map_err(to_js_err)?;
        Ok(counts.into_iter().map(|c| c as u32).collect())
    }

    /// Evaluates a built-in Barnes-Hut kernel (`inverse_square`, `inverse_distance`, `cauchy`,
    /// `gaussian`, `logarithmic`, `laplace`, `scalar_cauchy`, or `matern32`) at order 0 or 2.
    pub fn barnes_hut(
        &self,
        kernel: &str,
        order: u8,
        theta: f64,
        param: f64,
        targets: Option<Vec<f64>>,
        exclude_self: Option<bool>,
    ) -> Result<WasmBarnesHutResult, JsError> {
        let (pts_flat, weights) = self.inner.points_and_weights_caller_order();
        let (t_pts, self_ids): (Vec<[f64; 2]>, Option<Vec<u32>>) = match targets {
            Some(flat) => {
                let view = view_2d(&flat, 2)?;
                let mut out = Vec::with_capacity(view.nrows());
                for row in view.rows() {
                    out.push([row[0], row[1]]);
                }
                (out, None)
            }
            None => {
                let n = self.inner.num_points();
                let out: Vec<[f64; 2]> = (0..n)
                    .map(|i| [pts_flat[2 * i], pts_flat[2 * i + 1]])
                    .collect();
                let skip = exclude_self
                    .unwrap_or(true)
                    .then(|| (0..n as u32).collect());
                (out, skip)
            }
        };
        let skip_ref = self_ids.as_deref();
        match (kernel, order) {
            ("inverse_square", 0) => wrap_bh_vec(evaluate_barnes_hut::<CentroidSummary, _>(
                &self.inner,
                &weights,
                &t_pts,
                &InverseSquareKernel::new(param),
                theta,
                skip_ref,
            )),
            ("inverse_square", 2) => wrap_bh_vec(evaluate_barnes_hut::<QuadraticSummary, _>(
                &self.inner,
                &weights,
                &t_pts,
                &InverseSquareKernel::new(param),
                theta,
                skip_ref,
            )),
            ("inverse_distance", 0) => wrap_bh_vec(evaluate_barnes_hut::<CentroidSummary, _>(
                &self.inner,
                &weights,
                &t_pts,
                &InverseDistanceKernel::new(param),
                theta,
                skip_ref,
            )),
            ("inverse_distance", 2) => wrap_bh_vec(evaluate_barnes_hut::<QuadraticSummary, _>(
                &self.inner,
                &weights,
                &t_pts,
                &InverseDistanceKernel::new(param),
                theta,
                skip_ref,
            )),
            ("cauchy", 0) => wrap_bh_vec(evaluate_barnes_hut::<CentroidSummary, _>(
                &self.inner,
                &weights,
                &t_pts,
                &CauchyKernel::new(param),
                theta,
                skip_ref,
            )),
            ("cauchy", 2) => wrap_bh_vec(evaluate_barnes_hut::<QuadraticSummary, _>(
                &self.inner,
                &weights,
                &t_pts,
                &CauchyKernel::new(param),
                theta,
                skip_ref,
            )),
            ("gaussian", 0) => wrap_bh_scalar(evaluate_barnes_hut::<CentroidSummary, _>(
                &self.inner,
                &weights,
                &t_pts,
                &GaussianKernel::new(param),
                theta,
                skip_ref,
            )),
            ("gaussian", 2) => wrap_bh_scalar(evaluate_barnes_hut::<QuadraticSummary, _>(
                &self.inner,
                &weights,
                &t_pts,
                &GaussianKernel::new(param),
                theta,
                skip_ref,
            )),
            ("logarithmic", 0) => wrap_bh_scalar(evaluate_barnes_hut::<CentroidSummary, _>(
                &self.inner,
                &weights,
                &t_pts,
                &LogarithmicKernel::new(param),
                theta,
                skip_ref,
            )),
            ("logarithmic", 2) => wrap_bh_scalar(evaluate_barnes_hut::<QuadraticSummary, _>(
                &self.inner,
                &weights,
                &t_pts,
                &LogarithmicKernel::new(param),
                theta,
                skip_ref,
            )),
            ("laplace", 0) => wrap_bh_scalar(evaluate_barnes_hut::<CentroidSummary, _>(
                &self.inner,
                &weights,
                &t_pts,
                &LaplaceKernel::new(param),
                theta,
                skip_ref,
            )),
            ("laplace", 2) => wrap_bh_scalar(evaluate_barnes_hut::<QuadraticSummary, _>(
                &self.inner,
                &weights,
                &t_pts,
                &LaplaceKernel::new(param),
                theta,
                skip_ref,
            )),
            ("scalar_cauchy", 0) => wrap_bh_scalar(evaluate_barnes_hut::<CentroidSummary, _>(
                &self.inner,
                &weights,
                &t_pts,
                &ScalarCauchyKernel::new(param),
                theta,
                skip_ref,
            )),
            ("scalar_cauchy", 2) => wrap_bh_scalar(evaluate_barnes_hut::<QuadraticSummary, _>(
                &self.inner,
                &weights,
                &t_pts,
                &ScalarCauchyKernel::new(param),
                theta,
                skip_ref,
            )),
            ("matern32", 0) => wrap_bh_scalar(evaluate_barnes_hut::<CentroidSummary, _>(
                &self.inner,
                &weights,
                &t_pts,
                &Matern32Kernel::new(param),
                theta,
                skip_ref,
            )),
            ("matern32", 2) => wrap_bh_scalar(evaluate_barnes_hut::<QuadraticSummary, _>(
                &self.inner,
                &weights,
                &t_pts,
                &Matern32Kernel::new(param),
                theta,
                skip_ref,
            )),
            _ => Err(JsError::new(&format!(
                "unsupported Barnes-Hut kernel/order ({kernel:?}, {order})"
            ))),
        }
    }

    pub fn mst(&self) -> Result<WasmMstResult, JsError> {
        let res = dual_tree_mst(&self.inner, TraversalConfig::default()).map_err(to_js_err)?;
        Ok(wrap_mst(res))
    }

    /// Returns a flat structural snapshot of quadtree cells and weighted centroids.
    pub fn structure_flat(&self) -> WasmQuadStructure {
        let s = self.inner.structure();
        WasmQuadStructure {
            n_nodes: s.n_nodes,
            children: ids_to_i32(&s.children),
            depths: s.depth,
            counts: s.counts,
            cell_centers: s.cell_centers,
            cell_sides: s.cell_sides,
            centroids: s.centroids,
            total_weight: s.total_weight,
        }
    }
}

fn wrap_bh_vec(
    res: Result<(Vec<[f64; 2]>, spatial_trees_core::BarnesHutStats), TreeError>,
) -> Result<WasmBarnesHutResult, JsError> {
    let (vecs, stats) = res.map_err(to_js_err)?;
    let mut flat = Vec::with_capacity(vecs.len() * 2);
    for [x, y] in vecs {
        flat.push(x);
        flat.push(y);
    }
    Ok(WasmBarnesHutResult {
        values: flat,
        direct_evals: stats.direct_evals as u32,
        far_field_evals: stats.far_field_evals as u32,
    })
}

fn wrap_bh_scalar(
    res: Result<(Vec<f64>, spatial_trees_core::BarnesHutStats), TreeError>,
) -> Result<WasmBarnesHutResult, JsError> {
    let (values, stats) = res.map_err(to_js_err)?;
    Ok(WasmBarnesHutResult {
        values,
        direct_evals: stats.direct_evals as u32,
        far_field_evals: stats.far_field_evals as u32,
    })
}

// ---------------------------------------------------------------------------
// Ordered 1D & Interval Trees
// ---------------------------------------------------------------------------

fn parse_segment_op(op: Option<String>) -> Result<SegmentOp, JsError> {
    match op.as_deref().unwrap_or("sum") {
        "sum" => Ok(SegmentOp::Sum),
        "min" => Ok(SegmentOp::Min),
        "max" => Ok(SegmentOp::Max),
        "argmin" => Ok(SegmentOp::ArgMin),
        "argmax" => Ok(SegmentOp::ArgMax),
        other => Err(JsError::new(&format!(
            "unsupported SegmentTree op {other:?}"
        ))),
    }
}

/// Unified elementary-interval and iterative flat-array lazy segment tree.
#[wasm_bindgen]
pub struct SegmentTree {
    inner: CoreSegmentTree,
}

#[wasm_bindgen]
impl SegmentTree {
    #[wasm_bindgen(constructor)]
    pub fn new(values: &[f64], op: Option<String>) -> Result<Self, JsError> {
        let parsed = parse_segment_op(op)?;
        let inner = CoreSegmentTree::build(values, parsed).map_err(to_js_err)?;
        Ok(Self { inner })
    }

    /// Builds a Lee $2m - 1$ elementary-interval segment tree over sorted unique endpoints.
    pub fn from_endpoints(endpoints: &[f64], op: Option<String>) -> Result<Self, JsError> {
        let parsed = parse_segment_op(op)?;
        let inner = CoreSegmentTree::from_endpoints(endpoints, parsed).map_err(to_js_err)?;
        Ok(Self { inner })
    }

    /// Builds an elementary-interval segment tree from flat `(m * 2)` intervals `[lo0, hi0, ...]`.
    pub fn from_intervals(
        intervals: &[f64],
        closed: Option<String>,
        weights: Option<Vec<f64>>,
        op: Option<String>,
    ) -> Result<Self, JsError> {
        let (pairs, rem) = intervals.as_chunks::<2>();
        if !rem.is_empty() {
            return Err(JsError::new("intervals flat array must have even length"));
        }
        let boundary =
            IntervalBoundary::from_name(closed.as_deref().unwrap_or("both")).map_err(to_js_err)?;
        let parsed = parse_segment_op(op)?;
        let inner = CoreSegmentTree::from_intervals(pairs, boundary, weights.as_deref(), parsed)
            .map_err(to_js_err)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter)]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    #[wasm_bindgen(getter)]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    #[wasm_bindgen(getter)]
    pub fn n_intervals(&self) -> usize {
        self.inner.num_intervals()
    }

    pub fn endpoints(&self) -> Vec<f64> {
        self.inner.endpoints().to_vec()
    }

    pub fn query(&mut self, start: usize, end: usize) -> Result<f64, JsError> {
        let v = self.inner.query(start, end).map_err(to_js_err)?;
        Ok(v.value)
    }

    /// Returns the winning index for `"argmin"` / `"argmax"` queries over `[start, end)` (or `undefined` for non-arg ops).
    pub fn query_index(&mut self, start: usize, end: usize) -> Result<Option<u32>, JsError> {
        let v = self.inner.query(start, end).map_err(to_js_err)?;
        Ok(v.index)
    }

    pub fn query_interval(
        &mut self,
        low: f64,
        high: f64,
        closed: Option<String>,
    ) -> Result<f64, JsError> {
        let b =
            IntervalBoundary::from_name(closed.as_deref().unwrap_or("both")).map_err(to_js_err)?;
        let v = self.inner.query_coord(low, high, b).map_err(to_js_err)?;
        Ok(v.value)
    }

    pub fn update_point(&mut self, index: usize, value: f64) -> Result<(), JsError> {
        self.inner.update_point(index, value).map_err(to_js_err)
    }

    pub fn range_add(&mut self, start: usize, end: usize, delta: f64) -> Result<(), JsError> {
        self.inner.range_add(start, end, delta).map_err(to_js_err)
    }

    pub fn range_assign(&mut self, start: usize, end: usize, value: f64) -> Result<(), JsError> {
        self.inner
            .range_assign(start, end, value)
            .map_err(to_js_err)
    }

    pub fn range_add_interval(
        &mut self,
        low: f64,
        high: f64,
        delta: f64,
        closed: Option<String>,
    ) -> Result<(), JsError> {
        let b =
            IntervalBoundary::from_name(closed.as_deref().unwrap_or("both")).map_err(to_js_err)?;
        self.inner
            .range_add_coord(low, high, delta, b)
            .map_err(to_js_err)
    }

    pub fn range_assign_interval(
        &mut self,
        low: f64,
        high: f64,
        value: f64,
        closed: Option<String>,
    ) -> Result<(), JsError> {
        let b =
            IntervalBoundary::from_name(closed.as_deref().unwrap_or("both")).map_err(to_js_err)?;
        self.inner
            .range_assign_coord(low, high, value, b)
            .map_err(to_js_err)
    }

    pub fn insert_interval(
        &mut self,
        low: f64,
        high: f64,
        closed: Option<String>,
        weight: Option<f64>,
    ) -> Result<u32, JsError> {
        let b =
            IntervalBoundary::from_name(closed.as_deref().unwrap_or("both")).map_err(to_js_err)?;
        self.inner
            .insert_interval(low, high, b, weight.unwrap_or(1.0))
            .map_err(to_js_err)
    }

    pub fn delete_interval(&mut self, interval_id: u32) -> Result<bool, JsError> {
        self.inner.delete_interval(interval_id).map_err(to_js_err)
    }

    pub fn stab(&self, x: f64) -> Result<Vec<u32>, JsError> {
        self.inner.stab(x).map_err(to_js_err)
    }

    pub fn stab_count(&mut self, x: f64) -> Result<f64, JsError> {
        self.inner.stab_count(x).map_err(to_js_err)
    }

    pub fn value_at(&mut self, x: f64) -> Result<f64, JsError> {
        self.inner.value_at(x).map_err(to_js_err)
    }

    pub fn measure(&mut self, low: Option<f64>, high: Option<f64>) -> Result<f64, JsError> {
        let range = match (low, high) {
            (None, None) => None,
            (Some(lo), Some(hi)) => Some((lo, hi)),
            _ => {
                return Err(JsError::new(
                    "both low and high must be supplied together, or neither",
                ));
            }
        };
        self.inner.measure(range).map_err(to_js_err)
    }

    pub fn n_components(&self) -> usize {
        self.inner.n_components()
    }

    pub fn max_depth(&mut self, low: Option<f64>, high: Option<f64>) -> Result<Vec<f64>, JsError> {
        let range = match (low, high) {
            (None, None) => None,
            (Some(lo), Some(hi)) => Some((lo, hi)),
            _ => {
                return Err(JsError::new(
                    "both low and high must be supplied together, or neither",
                ));
            }
        };
        let (val, coord) = self.inner.max_depth(range).map_err(to_js_err)?;
        Ok(match coord {
            Some(c) => vec![val, c],
            None => Vec::new(),
        })
    }

    pub fn find_first_ge(
        &mut self,
        start: usize,
        end: usize,
        threshold: f64,
    ) -> Result<Option<u32>, JsError> {
        let found = self
            .inner
            .find_first_ge(start, end, threshold)
            .map_err(to_js_err)?;
        Ok(found.map(|i| i as u32))
    }

    pub fn prefix_lower_bound(&mut self, target: f64) -> Result<Option<u32>, JsError> {
        let found = self.inner.prefix_lower_bound(target).map_err(to_js_err)?;
        Ok(found.map(|i| i as u32))
    }

    pub fn to_array(&mut self) -> Vec<f64> {
        self.inner.to_vec()
    }
}

/// Centered elementary-interval stabbing and overlap index.
#[wasm_bindgen]
pub struct IntervalTree {
    inner: CoreIntervalTree,
}

#[wasm_bindgen]
impl IntervalTree {
    /// Builds an `IntervalTree` from flat `(m * 2)` closed intervals `[lo0, hi0, ...]`.
    #[wasm_bindgen(constructor)]
    pub fn new(intervals: &[f64], points: Option<Vec<f64>>) -> Result<Self, JsError> {
        let (pairs, rem) = intervals.as_chunks::<2>();
        if !rem.is_empty() {
            return Err(JsError::new("intervals flat array must have even length"));
        }
        let inner = CoreIntervalTree::build(pairs, points.as_deref()).map_err(to_js_err)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter)]
    pub fn n_intervals(&self) -> usize {
        self.inner.num_intervals()
    }

    #[wasm_bindgen(getter)]
    pub fn n_points(&self) -> usize {
        self.inner.num_points()
    }

    pub fn stab(&self, x: f64) -> Result<Vec<u32>, JsError> {
        if !x.is_finite() {
            return Err(JsError::new("probe x must be finite"));
        }
        Ok(self.inner.stab(x))
    }

    pub fn query_overlap(&self, low: f64, high: f64) -> Result<Vec<u32>, JsError> {
        self.inner.query_overlap(low, high).map_err(to_js_err)
    }

    pub fn query_points(&self, low: f64, high: f64) -> Result<Vec<u32>, JsError> {
        self.inner.query_points(low, high).map_err(to_js_err)
    }
}

fn ordered_key(v: f64) -> Result<OrderedF64, JsError> {
    if !v.is_finite() {
        return Err(JsError::new("key must be finite"));
    }
    Ok(OrderedF64(v))
}

/// Order-statistic arena B-tree over `f64` keys.
#[wasm_bindgen]
pub struct BTree {
    inner: CoreBTree<OrderedF64>,
}

#[wasm_bindgen]
impl BTree {
    #[wasm_bindgen(constructor)]
    pub fn new(keys: &[f64], order: Option<usize>) -> Result<Self, JsError> {
        let mut entries = Vec::with_capacity(keys.len());
        for (i, &k) in keys.iter().enumerate() {
            entries.push((ordered_key(k)?, i as u32));
        }
        let inner = CoreBTree::bulk_load(&entries, order.unwrap_or(16)).map_err(to_js_err)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter)]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    #[wasm_bindgen(getter)]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    #[wasm_bindgen(getter)]
    pub fn height(&self) -> u32 {
        self.inner.height()
    }

    pub fn insert(&mut self, key: f64, value: u32) -> Result<(), JsError> {
        self.inner.insert(&[(ordered_key(key)?, value)]);
        Ok(())
    }

    pub fn remove(&mut self, key: f64) -> Result<bool, JsError> {
        let mask = self.inner.remove(&[(ordered_key(key)?, None)]);
        Ok(mask.first().copied().unwrap_or(false))
    }

    pub fn contains(&self, key: f64) -> Result<bool, JsError> {
        Ok(self.inner.contains(ordered_key(key)?))
    }

    pub fn rank(&self, key: f64) -> Result<usize, JsError> {
        Ok(self.inner.rank(ordered_key(key)?))
    }

    pub fn select(&self, index: usize) -> Result<f64, JsError> {
        let (k, _) = self.inner.select(index).map_err(to_js_err)?;
        Ok(k.0)
    }

    pub fn count_range(&self, low: f64, high: f64) -> Result<usize, JsError> {
        self.inner
            .count_range(ordered_key(low)?, ordered_key(high)?)
            .map_err(to_js_err)
    }

    pub fn range_scan(&self, low: f64, high: f64) -> Result<Vec<f64>, JsError> {
        let entries = self
            .inner
            .range_scan(ordered_key(low)?, ordered_key(high)?)
            .map_err(to_js_err)?;
        Ok(entries.into_iter().map(|(k, _)| k.0).collect())
    }
}

/// Dynamic 2D Morton-keyed spatial B-tree supporting streaming insert, remove, and box queries.
#[wasm_bindgen]
pub struct SpatialBTree {
    inner: CoreSpatialBTree,
}

#[wasm_bindgen]
impl SpatialBTree {
    #[wasm_bindgen(constructor)]
    pub fn new(points: &[f64], order: Option<usize>) -> Result<Self, JsError> {
        let view = view_2d(points, 2)?;
        let pts: Vec<[f64; 2]> = view.rows().into_iter().map(|r| [r[0], r[1]]).collect();
        let inner = CoreSpatialBTree::build(&pts, None, order.unwrap_or(16)).map_err(to_js_err)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter)]
    pub fn n_points(&self) -> usize {
        self.inner.len()
    }

    pub fn insert(&mut self, x: f64, y: f64) -> Result<u32, JsError> {
        let ids = self.inner.insert(&[[x, y]]).map_err(to_js_err)?;
        Ok(ids[0])
    }

    pub fn remove(&mut self, point_id: u32) -> bool {
        self.inner
            .remove(&[point_id])
            .first()
            .copied()
            .unwrap_or(false)
    }

    pub fn query_box(
        &self,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
    ) -> Result<Vec<u32>, JsError> {
        let (_, ids) = self
            .inner
            .query_box(&[[min_x, min_y]], &[[max_x, max_y]])
            .map_err(to_js_err)?;
        Ok(ids)
    }
}

// ---------------------------------------------------------------------------
// Standalone Algorithms & Space-Filling Curves
// ---------------------------------------------------------------------------

/// Computes an exact minimum spanning tree via Dual-Tree Borůvka (`KdTree` for $L_p$, `CoverTree` otherwise).
#[wasm_bindgen]
pub fn mst(
    points: &[f64],
    dim: usize,
    metric: Option<String>,
    p: Option<f64>,
) -> Result<WasmMstResult, JsError> {
    let view = view_2d(points, dim)?;
    let name = metric.as_deref().unwrap_or("euclidean");
    let res = if let Ok(lp) = LpMetric::from_spec(name, p) {
        let tree =
            CoreKdTree::build(view, lp, 16, SplitRule::SlidingMidpoint).map_err(to_js_err)?;
        dual_tree_mst(&tree, TraversalConfig::default()).map_err(to_js_err)?
    } else {
        let gm = parse_general_metric(name, p)?;
        let tree = CoreCoverTree::build(view, CoverMetric::from(gm), 1.3).map_err(to_js_err)?;
        dual_tree_mst(&tree, TraversalConfig::default()).map_err(to_js_err)?
    };
    Ok(wrap_mst(res))
}

/// Computes an exact mutual-reachability minimum spanning tree and per-point core distances.
#[wasm_bindgen]
pub fn mst_mutual_reachability(
    points: &[f64],
    dim: usize,
    k: usize,
    metric: Option<String>,
    p: Option<f64>,
) -> Result<WasmMrMstResult, JsError> {
    if k == 0 {
        return Err(JsError::new("k must be at least 1"));
    }
    let view = view_2d(points, dim)?;
    let n = view.nrows();
    if n == 0 {
        return Ok(WasmMrMstResult {
            edges: Vec::new(),
            weights: Vec::new(),
            core_distances: Vec::new(),
        });
    }
    let k_eff = k.min(n);
    let name = metric.as_deref().unwrap_or("euclidean");
    if let Ok(lp) = LpMetric::from_spec(name, p) {
        let tree =
            CoreKdTree::build(view, lp, 16, SplitRule::SlidingMidpoint).map_err(to_js_err)?;
        let knn = tree.query_knn(view, k_eff).map_err(to_js_err)?;
        let core_distances: Vec<f64> = (0..n)
            .map(|i| knn.distances[i * k_eff + (k_eff - 1)])
            .collect();
        let res =
            dual_tree_mutual_reachability_mst(&tree, &core_distances, TraversalConfig::default())
                .map_err(to_js_err)?;
        Ok(WasmMrMstResult {
            edges: flatten_edges(&res.edges),
            weights: res.weights,
            core_distances,
        })
    } else {
        let gm = parse_general_metric(name, p)?;
        let tree = CoreCoverTree::build(view, CoverMetric::from(gm), 1.3).map_err(to_js_err)?;
        let knn = tree.query_knn(view, k_eff).map_err(to_js_err)?;
        let core_distances: Vec<f64> = (0..n)
            .map(|i| knn.distances[i * k_eff + (k_eff - 1)])
            .collect();
        let res =
            dual_tree_mutual_reachability_mst(&tree, &core_distances, TraversalConfig::default())
                .map_err(to_js_err)?;
        Ok(WasmMrMstResult {
            edges: flatten_edges(&res.edges),
            weights: res.weights,
            core_distances,
        })
    }
}

/// Computes an exact minimum spanning tree via matrix-free $O(n)$-memory on-demand Prim.
#[wasm_bindgen]
pub fn prim_mst(
    points: &[f64],
    dim: usize,
    metric: Option<String>,
    p: Option<f64>,
) -> Result<WasmMstResult, JsError> {
    let view = view_2d(points, dim)?;
    let gm = parse_general_metric(metric.as_deref().unwrap_or("euclidean"), p)?;
    let res = prim_mst_coords(view, &gm).map_err(to_js_err)?;
    Ok(wrap_mst(res))
}

/// Encodes 2D integer grid coordinates `(x, y)` into 64-bit Morton (Z-order) keys.
#[wasm_bindgen]
pub fn morton_encode_2d(xs: &[u32], ys: &[u32]) -> Result<Vec<u64>, JsError> {
    if xs.len() != ys.len() {
        return Err(JsError::new("xs and ys must have equal length"));
    }
    Ok(xs
        .iter()
        .zip(ys.iter())
        .map(|(&x, &y)| core_morton_encode_2d(x, y))
        .collect())
}

/// Encodes 2D integer grid coordinates `(x, y)` into 64-bit Hilbert curve keys at resolution `bits`.
#[wasm_bindgen]
pub fn hilbert_encode_2d(xs: &[u32], ys: &[u32], bits: u32) -> Result<Vec<u64>, JsError> {
    if xs.len() != ys.len() {
        return Err(JsError::new("xs and ys must have equal length"));
    }
    let mut out = Vec::with_capacity(xs.len());
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        out.push(core_hilbert_encode_2d(x, y, bits).map_err(to_js_err)?);
    }
    Ok(out)
}

/// Computes exact 2D union area of flat `(n * 4)` rectangles `[x0, y0, x1, y1, ...]` via 1D SegmentTree sweep.
#[wasm_bindgen]
pub fn union_area_2d(rectangles: &[f64]) -> Result<f64, JsError> {
    let (rects, rem) = rectangles.as_chunks::<4>();
    if !rem.is_empty() {
        return Err(JsError::new(
            "rectangles flat array length must be a multiple of 4",
        ));
    }
    core_union_area_2d(rects).map_err(to_js_err)
}

/// Computes exact 2D union perimeter of flat `(n * 4)` rectangles `[x0, y0, x1, y1, ...]` via 1D SegmentTree sweep.
#[wasm_bindgen]
pub fn union_perimeter_2d(rectangles: &[f64]) -> Result<f64, JsError> {
    let (rects, rem) = rectangles.as_chunks::<4>();
    if !rem.is_empty() {
        return Err(JsError::new(
            "rectangles flat array length must be a multiple of 4",
        ));
    }
    core_union_perimeter_2d(rects).map_err(to_js_err)
}
