//! Arena-allocated Callahan–Kosaraju fair split tree built in worst-case $O(d n \log n)$ time.
//!
//! Each internal node bisects the longest side of its point set's tight axis-aligned bounding
//! box at the midpoint. Using partial split trees over doubly-linked sorted coordinate lists
//! (Callahan & Kosaraju, JACM 1995), construction runs in $O(d n \log n)$ worst-case time even
//! on exponentially skewed or clustered inputs while storing all nodes, tight AABBs, enclosing
//! ball radii, and tree-ordered coordinates in contiguous flat arenas.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use ndarray::ArrayView2;

use crate::bounds::AabbView;
use crate::inspect::SplitTreeStructure;
use crate::metrics::{LpMetric, Metric};
use crate::tree::MetricTree;
use crate::types::{
    CsrGraph, Distance, KnnResult, NULL_NODE, NodeId, PointId, TreeError, ensure_all_finite,
    ensure_u32_capacity,
};
use crate::veb::{TreeLayout, compute_bfs_order, compute_veb_order};

/// Compact node stored contiguously inside a [`SplitTree`] arena.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplitNode {
    /// Left child node ID, or [`NULL_NODE`] for leaves.
    pub left: NodeId,
    /// Right child node ID, or [`NULL_NODE`] for leaves.
    pub right: NodeId,
    /// Parent node ID, or [`NULL_NODE`] for the root.
    pub parent: NodeId,
    /// Start offset into the tree-ordered point arrays.
    pub points_begin: u32,
    /// Exclusive end offset into the tree-ordered point arrays.
    pub points_end: u32,
    /// Coordinate axis bisected by this split (`u32::MAX` for leaves).
    pub split_dim: u32,
    /// Midpoint threshold along `split_dim` (`NaN` for leaves).
    pub split_val: f64,
    /// Longest bounding-box side length $L_{\max}(R(u))$.
    pub max_side: f64,
    /// Tight enclosing ball radius $\rho_u = \max_{p \in S_u} d(p, c_u)$ around box center $c_u$.
    pub enclosing_radius: Distance,
    /// Depth from the root (root at depth 0).
    pub depth: u32,
}

impl SplitNode {
    /// Returns `true` when this node is a leaf.
    #[inline]
    #[must_use]
    pub fn is_leaf(&self) -> bool {
        self.left == NULL_NODE
    }
}

/// Callahan–Kosaraju fair split tree supporting exact proximity queries, dual-tree traversals,
/// and linear-size Well-Separated Pair Decompositions (WSPDs).
#[derive(Debug, Clone)]
pub struct SplitTree<M: Metric = LpMetric> {
    metric: M,
    layout: TreeLayout,
    n_points: usize,
    dim: usize,
    height: u32,
    nodes: Vec<SplitNode>,
    aabb_mins: Vec<f64>,
    aabb_maxs: Vec<f64>,
    /// Maps tree position `pos` -> caller point ID.
    order: Vec<PointId>,
    /// Maps caller point ID -> tree position `pos`.
    inv_order: Vec<PointId>,
    /// Flat row-major `(n_points, dim)` coordinates stored in contiguous tree order.
    coords: Vec<f64>,
}

impl<M: Metric> SplitTree<M> {
    /// Builds a fair split tree from row-major `points` of shape `(n_points, dim)`.
    ///
    /// # Errors
    /// Returns [`TreeError`] if `metric` does not support AABB bounds, `dim == 0`,
    /// `points` contains non-finite values, or `n_points` exceeds `u32` capacity.
    pub fn build(points: ArrayView2<'_, f64>, metric: M) -> Result<Self, TreeError> {
        if !metric.supports_aabb() {
            return Err(TreeError::UnsupportedMetric(format!(
                "SplitTree requires an AABB-compatible Lp metric, got '{}'",
                metric.name()
            )));
        }
        let (n_points, dim) = points.dim();
        if dim == 0 {
            return Err(TreeError::InvalidParameter(
                "points must have at least 1 dimension".to_string(),
            ));
        }
        ensure_u32_capacity(n_points)?;
        let raw_coords = collect_contiguous_rows(points)?;
        if n_points == 0 {
            return Ok(Self::empty(metric, dim));
        }

        // Initial O(d n log n) sort along each coordinate axis.
        let mut sorted: Vec<Vec<u32>> = Vec::with_capacity(dim);
        for d in 0..dim {
            let mut idx: Vec<u32> = (0..n_points as u32).collect();
            idx.sort_unstable_by(|&a, &b| {
                let va = raw_coords[a as usize * dim + d];
                let vb = raw_coords[b as usize * dim + d];
                va.total_cmp(&vb).then_with(|| a.cmp(&b))
            });
            sorted.push(idx);
        }

        let mut builder = SplitBuilder::new(&raw_coords, n_points, dim);
        let root = builder.build_subset(sorted);
        let mut tree = builder.finish(root, metric);
        tree.compute_node_geometry();
        Ok(tree)
    }

    fn empty(metric: M, dim: usize) -> Self {
        Self {
            metric,
            layout: TreeLayout::Dfs,
            n_points: 0,
            dim,
            height: 0,
            nodes: Vec::new(),
            aabb_mins: Vec::new(),
            aabb_maxs: Vec::new(),
            order: Vec::new(),
            inv_order: Vec::new(),
            coords: Vec::new(),
        }
    }

    /// Returns a reference to the tree's metric.
    #[inline]
    #[must_use]
    pub fn metric(&self) -> &M {
        &self.metric
    }

    /// Returns the maximum depth of the tree (0 when empty or containing a single node).
    #[inline]
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Returns the current arena memory layout (`Dfs`, `Bfs`, or `Veb`).
    #[inline]
    #[must_use]
    pub fn layout(&self) -> TreeLayout {
        self.layout
    }

    /// Returns the root axis-aligned bounding box `(min, max)` slices, or `None` when empty.
    #[inline]
    #[must_use]
    pub fn bounds(&self) -> Option<(&[f64], &[f64])> {
        if self.nodes.is_empty() {
            None
        } else {
            let aabb = self.node_aabb(0);
            Some((aabb.min, aabb.max))
        }
    }

    /// Returns the enclosing ball radius $\rho_{\text{root}}$ of the root node (0.0 when empty).
    #[inline]
    #[must_use]
    pub fn root_radius(&self) -> Distance {
        self.nodes.first().map_or(0.0, |n| n.enclosing_radius)
    }

    /// Returns the tight enclosing ball radius $\rho_u = \max_{p \in S_u} d(p, c_u)$ of `node`.
    #[inline]
    #[must_use]
    pub fn enclosing_radius(&self, node: NodeId) -> Distance {
        self.nodes[node as usize].enclosing_radius
    }

    /// Returns the metric distance between the bounding-box centers of nodes `u` and `v`.
    #[inline]
    #[must_use]
    pub fn center_distance(&self, u: NodeId, v: NodeId) -> Distance {
        let a = self.node_aabb(u);
        let b = self.node_aabb(v);
        let d = self.dim;
        if d <= 32 {
            let mut ca = [0.0_f64; 32];
            let mut cb = [0.0_f64; 32];
            for j in 0..d {
                ca[j] = 0.5 * (a.min[j] + a.max[j]);
                cb[j] = 0.5 * (b.min[j] + b.max[j]);
            }
            self.metric.distance(&ca[..d], &cb[..d])
        } else {
            let ca: Vec<f64> = (0..d).map(|j| 0.5 * (a.min[j] + a.max[j])).collect();
            let cb: Vec<f64> = (0..d).map(|j| 0.5 * (b.min[j] + b.max[j])).collect();
            self.metric.distance(&ca, &cb)
        }
    }

    /// Returns the longest bounding-box side length $L_{\max}(R(u))$ of `node`.
    #[inline]
    #[must_use]
    pub fn max_side(&self, node: NodeId) -> f64 {
        self.nodes[node as usize].max_side
    }

    /// Returns the flat node arena slice.
    #[inline]
    #[must_use]
    pub fn nodes(&self) -> &[SplitNode] {
        &self.nodes
    }

    /// Returns the tight axis-aligned bounding box of `node`.
    #[inline]
    #[must_use]
    pub fn node_aabb(&self, node: NodeId) -> AabbView<'_> {
        let start = node as usize * self.dim;
        AabbView::new(
            &self.aabb_mins[start..start + self.dim],
            &self.aabb_maxs[start..start + self.dim],
        )
    }

    /// Returns the coordinate slice of the point at tree position `pos`.
    #[inline]
    #[must_use]
    pub fn coord_at_pos(&self, pos: usize) -> &[f64] {
        let start = pos * self.dim;
        &self.coords[start..start + self.dim]
    }

    /// Returns the coordinate slice of caller point `point_id`.
    #[inline]
    #[must_use]
    pub fn coord_of_point(&self, point_id: PointId) -> &[f64] {
        let pos = self.inv_order[point_id as usize] as usize;
        self.coord_at_pos(pos)
    }

    /// Materializes indexed coordinates in flat row-major caller order `(n_points, dim)`.
    #[must_use]
    pub fn points_in_caller_order(&self) -> Vec<f64> {
        let mut points = vec![0.0_f64; self.n_points * self.dim];
        for (pos, &caller_id) in self.order.iter().enumerate() {
            let dst = caller_id as usize * self.dim;
            let src = pos * self.dim;
            points[dst..dst + self.dim].copy_from_slice(&self.coords[src..src + self.dim]);
        }
        points
    }

    /// Reorders the node arena in-place into `layout` (`Dfs`, `Bfs`, or `Veb`) in $O(n)$ time.
    pub fn compact(&mut self, layout: TreeLayout) {
        if self.nodes.len() <= 1 {
            self.layout = layout;
            return;
        }
        let n_nodes = self.nodes.len();
        let new_to_old = match layout {
            TreeLayout::Dfs => {
                let mut ord = Vec::with_capacity(n_nodes);
                let mut stack = vec![0u32];
                while let Some(u) = stack.pop() {
                    ord.push(u);
                    let node = self.nodes[u as usize];
                    if !node.is_leaf() {
                        stack.push(node.right);
                        stack.push(node.left);
                    }
                }
                ord
            }
            TreeLayout::Bfs => compute_bfs_order(0, n_nodes, |u, out| {
                let node = self.nodes[u as usize];
                if !node.is_leaf() {
                    out.push(node.left);
                    out.push(node.right);
                }
            }),
            TreeLayout::Veb => compute_veb_order(0, n_nodes, |u, out| {
                let node = self.nodes[u as usize];
                if !node.is_leaf() {
                    out.push(node.left);
                    out.push(node.right);
                }
            }),
        };

        let mut old_to_new = vec![NULL_NODE; n_nodes];
        for (new_id, &old_id) in new_to_old.iter().enumerate() {
            old_to_new[old_id as usize] = new_id as NodeId;
        }
        let remap = |id: NodeId| -> NodeId {
            if id == NULL_NODE {
                NULL_NODE
            } else {
                old_to_new[id as usize]
            }
        };

        let mut new_nodes = Vec::with_capacity(n_nodes);
        let mut new_mins = vec![0.0_f64; n_nodes * self.dim];
        let mut new_maxs = vec![0.0_f64; n_nodes * self.dim];
        for (new_id, &old_id) in new_to_old.iter().enumerate() {
            let mut node = self.nodes[old_id as usize];
            node.left = remap(node.left);
            node.right = remap(node.right);
            node.parent = remap(node.parent);
            new_nodes.push(node);
            let src = old_id as usize * self.dim;
            let dst = new_id * self.dim;
            new_mins[dst..dst + self.dim].copy_from_slice(&self.aabb_mins[src..src + self.dim]);
            new_maxs[dst..dst + self.dim].copy_from_slice(&self.aabb_maxs[src..src + self.dim]);
        }

        self.nodes = new_nodes;
        self.aabb_mins = new_mins;
        self.aabb_maxs = new_maxs;
        self.layout = layout;
    }

    /// Verifies structural and fair-split geometric invariants on every node of this tree.
    pub fn verify_invariants(&self) -> Result<(), TreeError> {
        let mut center = vec![0.0_f64; self.dim];
        for (idx, node) in self.nodes.iter().enumerate() {
            let aabb = self.node_aabb(idx as NodeId);
            let mut max_side = 0.0_f64;
            for d in 0..self.dim {
                if aabb.min[d] > aabb.max[d] {
                    return Err(TreeError::InvalidParameter(format!(
                        "node {idx} has inverted AABB on dim {d}"
                    )));
                }
                let side = aabb.max[d] - aabb.min[d];
                if side > max_side {
                    max_side = side;
                }
                center[d] = 0.5 * (aabb.min[d] + aabb.max[d]);
            }
            if (node.max_side - max_side).abs() > 1e-10 * (1.0 + max_side) {
                return Err(TreeError::InvalidParameter(format!(
                    "node {idx} max_side mismatch: {} vs {max_side}",
                    node.max_side
                )));
            }
            let mut max_r = 0.0_f64;
            for pos in node.points_begin as usize..node.points_end as usize {
                let pt = self.coord_at_pos(pos);
                for d in 0..self.dim {
                    if pt[d] < aabb.min[d] - 1e-12 || pt[d] > aabb.max[d] + 1e-12 {
                        return Err(TreeError::InvalidParameter(format!(
                            "point outside AABB at node {idx}"
                        )));
                    }
                }
                let dist = self.metric.distance(&center, pt);
                if dist > max_r {
                    max_r = dist;
                }
            }
            if node.enclosing_radius + 1e-10 < max_r {
                return Err(TreeError::InvalidParameter(format!(
                    "node {idx} enclosing_radius {} < max point dist {max_r}",
                    node.enclosing_radius
                )));
            }
            if !node.is_leaf() {
                let left = self.nodes[node.left as usize];
                let right = self.nodes[node.right as usize];
                if left.points_begin != node.points_begin
                    || left.points_end != right.points_begin
                    || right.points_end != node.points_end
                {
                    return Err(TreeError::InvalidParameter(format!(
                        "node {idx} child point ranges are not contiguous"
                    )));
                }
                let sd = node.split_dim as usize;
                let sd_len = aabb.max[sd] - aabb.min[sd];
                if sd_len + 1e-10 * (1.0 + max_side) < max_side {
                    return Err(TreeError::InvalidParameter(format!(
                        "node {idx} split_dim {sd} is not longest axis"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Exports a read-only structural snapshot for visualization and inspection.
    #[must_use]
    pub fn structure(&self) -> SplitTreeStructure {
        let n_nodes = self.nodes.len();
        let mut left = Vec::with_capacity(n_nodes);
        let mut right = Vec::with_capacity(n_nodes);
        let mut parent = Vec::with_capacity(n_nodes);
        let mut depth = Vec::with_capacity(n_nodes);
        let mut counts = Vec::with_capacity(n_nodes);
        let mut split_dim = Vec::with_capacity(n_nodes);
        let mut split_val = Vec::with_capacity(n_nodes);
        let mut max_side = Vec::with_capacity(n_nodes);
        let mut radii = Vec::with_capacity(n_nodes);
        for node in &self.nodes {
            left.push(node.left);
            right.push(node.right);
            parent.push(node.parent);
            depth.push(node.depth);
            counts.push(node.points_end - node.points_begin);
            split_dim.push(node.split_dim);
            split_val.push(node.split_val);
            max_side.push(node.max_side);
            radii.push(node.enclosing_radius);
        }
        SplitTreeStructure {
            n_points: self.n_points,
            dim: self.dim,
            n_nodes,
            height: self.height,
            left,
            right,
            parent,
            depth,
            counts,
            split_dim,
            split_val,
            max_side,
            radii,
            aabb_mins: self.aabb_mins.clone(),
            aabb_maxs: self.aabb_maxs.clone(),
            points: self.points_in_caller_order(),
        }
    }

    /// Exact single-tree $k$-nearest neighbors for a batch of `queries`.
    pub fn query_knn(
        &self,
        queries: ArrayView2<'_, f64>,
        k: usize,
    ) -> Result<KnnResult, TreeError> {
        self.query_knn_approx(queries, k, 0.0)
    }

    /// Exact or $(1 + \varepsilon)$-approximate single-tree $k$-NN for a batch of `queries`.
    pub fn query_knn_approx(
        &self,
        queries: ArrayView2<'_, f64>,
        k: usize,
        eps: Distance,
    ) -> Result<KnnResult, TreeError> {
        if !eps.is_finite() || eps < 0.0 {
            return Err(TreeError::InvalidParameter(format!(
                "eps must be finite and non-negative, got {eps}"
            )));
        }
        let (num_queries, q_dim) = queries.dim();
        if q_dim != self.dim {
            return Err(TreeError::DimensionMismatch {
                expected: self.dim,
                actual: q_dim,
            });
        }
        let k_eff = k.min(self.n_points);
        let mut indices = Vec::with_capacity(num_queries * k_eff);
        let mut distances = Vec::with_capacity(num_queries * k_eff);
        if num_queries == 0 || k_eff == 0 {
            return Ok(KnnResult {
                num_queries,
                k: k_eff,
                indices,
                distances,
            });
        }

        let mut q_buf = vec![0.0_f64; self.dim];
        let mut heap: BinaryHeap<Neighbor> = BinaryHeap::with_capacity(k_eff + 1);
        let mut stack: Vec<(NodeId, f64)> = Vec::with_capacity(self.height as usize * 2 + 16);
        let mut sorted: Vec<Neighbor> = Vec::with_capacity(k_eff);

        for row in queries.rows() {
            for (d, &v) in row.iter().enumerate() {
                if !v.is_finite() {
                    return Err(TreeError::NonFiniteValue(
                        "queries contains non-finite values".to_string(),
                    ));
                }
                q_buf[d] = v;
            }
            heap.clear();
            stack.clear();
            let root_lb = self.metric.min_dist_point_aabb(&q_buf, self.node_aabb(0));
            stack.push((0, root_lb));
            let inv_one_plus_eps = 1.0 / (1.0 + eps);

            while let Some((nid, lb)) = stack.pop() {
                if heap.len() == k_eff {
                    let worst = heap.peek().map_or(f64::INFINITY, |n| n.dist);
                    if lb > worst * inv_one_plus_eps {
                        continue;
                    }
                }
                let node = self.nodes[nid as usize];
                if node.is_leaf() {
                    for pos in node.points_begin as usize..node.points_end as usize {
                        let dist = self.metric.distance(&q_buf, self.coord_at_pos(pos));
                        let cand = Neighbor {
                            dist,
                            id: self.order[pos],
                        };
                        if heap.len() < k_eff {
                            heap.push(cand);
                        } else if let Some(&top) = heap.peek()
                            && cand < top
                        {
                            heap.pop();
                            heap.push(cand);
                        }
                    }
                    continue;
                }
                let l_lb = self
                    .metric
                    .min_dist_point_aabb(&q_buf, self.node_aabb(node.left));
                let r_lb = self
                    .metric
                    .min_dist_point_aabb(&q_buf, self.node_aabb(node.right));
                let cutoff = if heap.len() == k_eff {
                    heap.peek().map_or(f64::INFINITY, |n| n.dist) * inv_one_plus_eps
                } else {
                    f64::INFINITY
                };
                if l_lb <= r_lb {
                    if r_lb <= cutoff {
                        stack.push((node.right, r_lb));
                    }
                    if l_lb <= cutoff {
                        stack.push((node.left, l_lb));
                    }
                } else {
                    if l_lb <= cutoff {
                        stack.push((node.left, l_lb));
                    }
                    if r_lb <= cutoff {
                        stack.push((node.right, r_lb));
                    }
                }
            }

            sorted.clear();
            sorted.extend(heap.drain());
            sorted.sort_unstable();
            for nb in &sorted {
                indices.push(nb.id);
                distances.push(nb.dist);
            }
        }

        Ok(KnnResult {
            num_queries,
            k: k_eff,
            indices,
            distances,
        })
    }

    /// Finds all reference points within closed metric ball `radius` for each query row.
    pub fn query_radius(
        &self,
        queries: ArrayView2<'_, f64>,
        radius: Distance,
    ) -> Result<CsrGraph, TreeError> {
        if radius.is_nan() || radius < 0.0 {
            return Err(TreeError::InvalidParameter(format!(
                "radius must be non-negative and non-NaN, got {radius}"
            )));
        }
        let (num_queries, q_dim) = queries.dim();
        if q_dim != self.dim {
            return Err(TreeError::DimensionMismatch {
                expected: self.dim,
                actual: q_dim,
            });
        }
        let mut indptr = Vec::with_capacity(num_queries + 1);
        indptr.push(0);
        let mut indices = Vec::new();
        let mut data = Vec::new();
        if self.nodes.is_empty() || num_queries == 0 {
            indptr.resize(num_queries + 1, 0);
            return Ok(CsrGraph {
                indptr,
                indices,
                data,
            });
        }

        let mut q_buf = vec![0.0_f64; self.dim];
        let mut stack: Vec<NodeId> = Vec::with_capacity(self.height as usize * 2 + 16);
        let mut row_hits: Vec<Neighbor> = Vec::new();
        for row in queries.rows() {
            for (d, &v) in row.iter().enumerate() {
                if !v.is_finite() {
                    return Err(TreeError::NonFiniteValue(
                        "queries contains non-finite values".to_string(),
                    ));
                }
                q_buf[d] = v;
            }
            row_hits.clear();
            stack.clear();
            stack.push(0);
            while let Some(nid) = stack.pop() {
                let aabb = self.node_aabb(nid);
                if self.metric.min_dist_point_aabb(&q_buf, aabb) > radius {
                    continue;
                }
                let node = self.nodes[nid as usize];
                if self.metric.max_dist_point_aabb(&q_buf, aabb) <= radius {
                    for pos in node.points_begin as usize..node.points_end as usize {
                        row_hits.push(Neighbor {
                            dist: self.metric.distance(&q_buf, self.coord_at_pos(pos)),
                            id: self.order[pos],
                        });
                    }
                    continue;
                }
                if node.is_leaf() {
                    for pos in node.points_begin as usize..node.points_end as usize {
                        let dist = self.metric.distance(&q_buf, self.coord_at_pos(pos));
                        if dist <= radius {
                            row_hits.push(Neighbor {
                                dist,
                                id: self.order[pos],
                            });
                        }
                    }
                } else {
                    stack.push(node.right);
                    stack.push(node.left);
                }
            }
            row_hits.sort_unstable();
            for nb in &row_hits {
                indices.push(nb.id);
                data.push(nb.dist);
            }
            indptr.push(indices.len());
        }
        Ok(CsrGraph {
            indptr,
            indices,
            data,
        })
    }

    /// Counts reference points within closed metric ball `radius` for each query row.
    pub fn count_radius(
        &self,
        queries: ArrayView2<'_, f64>,
        radius: Distance,
    ) -> Result<Vec<usize>, TreeError> {
        if radius.is_nan() || radius < 0.0 {
            return Err(TreeError::InvalidParameter(format!(
                "radius must be non-negative and non-NaN, got {radius}"
            )));
        }
        let (num_queries, q_dim) = queries.dim();
        if q_dim != self.dim {
            return Err(TreeError::DimensionMismatch {
                expected: self.dim,
                actual: q_dim,
            });
        }
        if self.nodes.is_empty() || num_queries == 0 {
            return Ok(vec![0; num_queries]);
        }

        let mut counts = Vec::with_capacity(num_queries);
        let mut q_buf = vec![0.0_f64; self.dim];
        let mut stack: Vec<NodeId> = Vec::with_capacity(self.height as usize * 2 + 16);
        for row in queries.rows() {
            for (d, &v) in row.iter().enumerate() {
                if !v.is_finite() {
                    return Err(TreeError::NonFiniteValue(
                        "queries contains non-finite values".to_string(),
                    ));
                }
                q_buf[d] = v;
            }
            let mut cnt = 0usize;
            stack.clear();
            stack.push(0);
            while let Some(nid) = stack.pop() {
                let aabb = self.node_aabb(nid);
                if self.metric.min_dist_point_aabb(&q_buf, aabb) > radius {
                    continue;
                }
                let node = self.nodes[nid as usize];
                if self.metric.max_dist_point_aabb(&q_buf, aabb) <= radius {
                    cnt += (node.points_end - node.points_begin) as usize;
                    continue;
                }
                if node.is_leaf() {
                    for pos in node.points_begin as usize..node.points_end as usize {
                        if self.metric.distance(&q_buf, self.coord_at_pos(pos)) <= radius {
                            cnt += 1;
                        }
                    }
                } else {
                    stack.push(node.right);
                    stack.push(node.left);
                }
            }
            counts.push(cnt);
        }
        Ok(counts)
    }

    /// Returns sorted caller indices of all points inside the closed box `[low, high]`.
    pub fn query_box(&self, low: &[f64], high: &[f64]) -> Result<Vec<PointId>, TreeError> {
        if low.len() != self.dim || high.len() != self.dim {
            return Err(TreeError::DimensionMismatch {
                expected: self.dim,
                actual: low.len().max(high.len()),
            });
        }
        ensure_all_finite(low, "low")?;
        ensure_all_finite(high, "high")?;
        for d in 0..self.dim {
            if low[d] > high[d] {
                return Err(TreeError::InvalidParameter(format!(
                    "low[{d}] ({}) must be <= high[{d}] ({})",
                    low[d], high[d]
                )));
            }
        }
        if self.nodes.is_empty() {
            return Ok(Vec::new());
        }
        let mut hits = Vec::new();
        let mut stack = vec![0u32];
        while let Some(nid) = stack.pop() {
            let aabb = self.node_aabb(nid);
            if !boxes_intersect(aabb, low, high) {
                continue;
            }
            let node = self.nodes[nid as usize];
            if box_enclosed(aabb, low, high) {
                hits.extend_from_slice(
                    &self.order[node.points_begin as usize..node.points_end as usize],
                );
                continue;
            }
            if node.is_leaf() {
                for pos in node.points_begin as usize..node.points_end as usize {
                    let pt = self.coord_at_pos(pos);
                    if (0..self.dim).all(|d| pt[d] >= low[d] && pt[d] <= high[d]) {
                        hits.push(self.order[pos]);
                    }
                }
            } else {
                stack.push(node.right);
                stack.push(node.left);
            }
        }
        hits.sort_unstable();
        Ok(hits)
    }

    /// Computes exact tight AABBs, `max_side`, and `enclosing_radius` bottom-up for every node.
    fn compute_node_geometry(&mut self) {
        let n_nodes = self.nodes.len();
        if n_nodes == 0 {
            return;
        }
        self.aabb_mins = vec![f64::INFINITY; n_nodes * self.dim];
        self.aabb_maxs = vec![f64::NEG_INFINITY; n_nodes * self.dim];

        // Postorder via reverse DFS (nodes are already in DFS preorder after builder.finish).
        for nid in (0..n_nodes).rev() {
            let node = self.nodes[nid];
            let base = nid * self.dim;
            if node.is_leaf() {
                for pos in node.points_begin as usize..node.points_end as usize {
                    let pt = &self.coords[pos * self.dim..(pos + 1) * self.dim];
                    for d in 0..self.dim {
                        self.aabb_mins[base + d] = self.aabb_mins[base + d].min(pt[d]);
                        self.aabb_maxs[base + d] = self.aabb_maxs[base + d].max(pt[d]);
                    }
                }
            } else {
                let lb = node.left as usize * self.dim;
                let rb = node.right as usize * self.dim;
                for d in 0..self.dim {
                    self.aabb_mins[base + d] = self.aabb_mins[lb + d].min(self.aabb_mins[rb + d]);
                    self.aabb_maxs[base + d] = self.aabb_maxs[lb + d].max(self.aabb_maxs[rb + d]);
                }
            }
            let mut max_side = 0.0_f64;
            for d in 0..self.dim {
                let side = self.aabb_maxs[base + d] - self.aabb_mins[base + d];
                if side > max_side {
                    max_side = side;
                }
            }
            self.nodes[nid].max_side = max_side;
        }

        // Enclosing ball radius around each node's bounding-box center: half the box diagonal
        // 0.5 * d(aabb_min, aabb_max), computed in O(d) per node (O(d n) total worst-case) and
        // matching the exact Callahan–Kosaraju enclosing ball of R(u).
        for nid in 0..n_nodes {
            let aabb = self.node_aabb(nid as NodeId);
            self.nodes[nid].enclosing_radius = 0.5 * self.metric.distance(aabb.min, aabb.max);
        }
    }
}

impl<M: Metric> MetricTree for SplitTree<M> {
    #[inline]
    fn root(&self) -> NodeId {
        if self.nodes.is_empty() { NULL_NODE } else { 0 }
    }

    #[inline]
    fn parent(&self, node: NodeId) -> NodeId {
        self.nodes[node as usize].parent
    }

    #[inline]
    fn num_points(&self) -> usize {
        self.n_points
    }

    #[inline]
    fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    fn is_leaf(&self, node: NodeId) -> bool {
        self.nodes[node as usize].is_leaf()
    }

    #[inline]
    fn children(&self, node: NodeId, out: &mut Vec<NodeId>) {
        let n = self.nodes[node as usize];
        if !n.is_leaf() {
            out.push(n.left);
            out.push(n.right);
        }
    }

    #[inline]
    fn point_slice(&self, node: NodeId) -> &[PointId] {
        let n = self.nodes[node as usize];
        &self.order[n.points_begin as usize..n.points_end as usize]
    }

    #[inline]
    fn furthest_descendant_dist(&self, node: NodeId) -> Distance {
        self.nodes[node as usize].enclosing_radius
    }

    #[inline]
    fn point_distance(&self, self_pt: PointId, other: &Self, other_pt: PointId) -> Distance {
        self.metric
            .distance(self.coord_of_point(self_pt), other.coord_of_point(other_pt))
    }

    #[inline]
    fn min_distance(&self, self_node: NodeId, other: &Self, other_node: NodeId) -> Distance {
        self.metric
            .min_dist_aabb_aabb(self.node_aabb(self_node), other.node_aabb(other_node))
    }

    #[inline]
    fn max_distance(&self, self_node: NodeId, other: &Self, other_node: NodeId) -> Distance {
        self.metric
            .max_dist_aabb_aabb(self.node_aabb(self_node), other.node_aabb(other_node))
    }

    #[inline]
    fn min_distance_point(&self, node: NodeId, point: &[f64]) -> Distance {
        self.metric.min_dist_point_aabb(point, self.node_aabb(node))
    }
}

/// Internal raw node built during the Callahan–Kosaraju partial-split-tree recursion.
struct RawNode {
    left: NodeId,
    right: NodeId,
    split_dim: u32,
    split_val: f64,
    leaf_pts: Vec<PointId>,
}

/// Scratch builder implementing Callahan–Kosaraju's worst-case $O(d n \log n)$ partial split tree.
struct SplitBuilder<'a> {
    raw_coords: &'a [f64],
    n_points: usize,
    dim: usize,
    raw_nodes: Vec<RawNode>,
    /// Reusable global map `caller point ID -> local slot in current subset`.
    local_idx: Vec<u32>,
}

impl<'a> SplitBuilder<'a> {
    fn new(raw_coords: &'a [f64], n_points: usize, dim: usize) -> Self {
        Self {
            raw_coords,
            n_points,
            dim,
            raw_nodes: Vec::with_capacity(2 * n_points),
            local_idx: vec![0; n_points],
        }
    }

    #[inline]
    fn coord(&self, pid: u32, d: usize) -> f64 {
        self.raw_coords[pid as usize * self.dim + d]
    }

    fn push_leaf(&mut self, pts: Vec<PointId>) -> NodeId {
        let id = self.raw_nodes.len() as NodeId;
        self.raw_nodes.push(RawNode {
            left: NULL_NODE,
            right: NULL_NODE,
            split_dim: u32::MAX,
            split_val: f64::NAN,
            leaf_pts: pts,
        });
        id
    }

    fn push_internal(&mut self, split_dim: u32, split_val: f64) -> NodeId {
        let id = self.raw_nodes.len() as NodeId;
        self.raw_nodes.push(RawNode {
            left: NULL_NODE,
            right: NULL_NODE,
            split_dim,
            split_val,
            leaf_pts: Vec::new(),
        });
        id
    }

    /// Recursively constructs a fair split tree on a subset represented by $d$ sorted index lists.
    fn build_subset(&mut self, lists: Vec<Vec<u32>>) -> NodeId {
        let m = lists[0].len();
        debug_assert!(m >= 1);
        if m == 1 {
            return self.push_leaf(vec![lists[0][0]]);
        }

        // Map each point in this subset to a compact local slot `0..m`.
        let slot_to_pid = &lists[0];
        for (slot, &pid) in slot_to_pid.iter().enumerate() {
            self.local_idx[pid as usize] = slot as u32;
        }

        // Build d flat doubly-linked lists over local slots `0..m` in O(d m).
        let dim = self.dim;
        let mut prev = vec![NULL_NODE; dim * m];
        let mut next = vec![NULL_NODE; dim * m];
        let mut head = vec![NULL_NODE; dim];
        let mut tail = vec![NULL_NODE; dim];
        for d in 0..dim {
            let base = d * m;
            let list = &lists[d];
            head[d] = self.local_idx[list[0] as usize];
            tail[d] = self.local_idx[list[m - 1] as usize];
            for k in 0..m {
                let s = self.local_idx[list[k] as usize];
                if k > 0 {
                    prev[base + s as usize] = self.local_idx[list[k - 1] as usize];
                }
                if k + 1 < m {
                    next[base + s as usize] = self.local_idx[list[k + 1] as usize];
                }
            }
        }

        let mut bucket = vec![u32::MAX; m];
        let mut bucket_sizes: Vec<usize> = Vec::new();
        // Records (internal_node_id, small_is_left, small_bucket_id) along the heavy spine.
        let mut spine: Vec<(NodeId, bool, usize)> = Vec::new();
        let mut active_count = m;
        let half = m / 2;
        let mut remaining_is_dup = false;
        let mut small_slots: Vec<u32> = Vec::new();

        while active_count > half && active_count > 1 {
            // Find tight bounding box and longest axis in O(d).
            let mut best_d = 0usize;
            let mut best_min = 0.0_f64;
            let mut best_max = 0.0_f64;
            let mut best_side = -1.0_f64;
            for d in 0..dim {
                let lo_val = self.coord(slot_to_pid[head[d] as usize], d);
                let hi_val = self.coord(slot_to_pid[tail[d] as usize], d);
                let side = hi_val - lo_val;
                if side > best_side {
                    best_side = side;
                    best_d = d;
                    best_min = lo_val;
                    best_max = hi_val;
                }
            }
            if best_side <= 0.0 {
                remaining_is_dup = true;
                break;
            }

            let mid = 0.5 * (best_min + best_max);
            let strict_mid = mid > best_min && mid < best_max;
            let is_left = |slot: u32| -> bool {
                let v = self.coord(slot_to_pid[slot as usize], best_d);
                if strict_mid { v < mid } else { v <= best_min }
            };

            // Lockstep walk from both ends of sorted list `best_d` to isolate the smaller side
            // in O(|smaller_side|) steps.
            let base = best_d * m;
            let mut left_end = head[best_d];
            let mut right_start = tail[best_d];
            let mut ln = next[base + left_end as usize];
            let mut rp = prev[base + right_start as usize];
            while ln != NULL_NODE && is_left(ln) && rp != NULL_NODE && !is_left(rp) {
                left_end = ln;
                ln = next[base + left_end as usize];
                right_start = rp;
                rp = prev[base + right_start as usize];
            }

            let small_is_left = ln == NULL_NODE || !is_left(ln);
            small_slots.clear();
            if small_is_left {
                let mut cur = head[best_d];
                loop {
                    small_slots.push(cur);
                    if cur == left_end {
                        break;
                    }
                    cur = next[base + cur as usize];
                }
            } else {
                let mut cur = right_start;
                while cur != NULL_NODE {
                    small_slots.push(cur);
                    cur = next[base + cur as usize];
                }
            }

            // Unlink every point in `small_slots` from all d doubly-linked lists in O(d |B|).
            let b_id = bucket_sizes.len();
            bucket_sizes.push(small_slots.len());
            for &s in &small_slots {
                bucket[s as usize] = b_id as u32;
                for d in 0..dim {
                    let db = d * m;
                    let p = prev[db + s as usize];
                    let n = next[db + s as usize];
                    if p != NULL_NODE {
                        next[db + p as usize] = n;
                    } else {
                        head[d] = n;
                    }
                    if n != NULL_NODE {
                        prev[db + n as usize] = p;
                    } else {
                        tail[d] = p;
                    }
                }
            }
            active_count -= small_slots.len();
            let nid = self.push_internal(best_d as u32, mid);
            spine.push((nid, small_is_left, b_id));
        }

        // All remaining active points form the terminal bucket at the bottom of the heavy spine.
        let final_bucket_id = bucket_sizes.len();
        bucket_sizes.push(active_count);
        let mut cur = head[0];
        while cur != NULL_NODE {
            bucket[cur as usize] = final_bucket_id as u32;
            cur = next[cur as usize];
        }

        // One O(d m) pass distributes the original sorted lists into per-bucket sorted sublists
        // without re-sorting.
        let num_buckets = bucket_sizes.len();
        let mut sub_lists: Vec<Vec<Vec<u32>>> = bucket_sizes
            .iter()
            .map(|&sz| (0..dim).map(|_| Vec::with_capacity(sz)).collect())
            .collect();
        for (d, list) in lists.iter().enumerate() {
            for &pid in list {
                let b = bucket[self.local_idx[pid as usize] as usize] as usize;
                sub_lists[b][d].push(pid);
            }
        }

        // Free temporary working arrays before recursing so peak memory stays O(d n).
        drop(lists);
        drop(prev);
        drop(next);
        drop(head);
        drop(tail);
        drop(bucket);
        drop(small_slots);

        let mut bucket_roots = vec![NULL_NODE; num_buckets];
        for (b, sub) in sub_lists.into_iter().enumerate() {
            if b == final_bucket_id && remaining_is_dup {
                bucket_roots[b] = self.push_leaf(sub.into_iter().next().unwrap_or_default());
            } else {
                bucket_roots[b] = self.build_subset(sub);
            }
        }

        if spine.is_empty() {
            return bucket_roots[final_bucket_id];
        }

        // Stitch the heavy spine bottom-up.
        let mut heavy_child = bucket_roots[final_bucket_id];
        for &(nid, small_is_left, b_id) in spine.iter().rev() {
            let small_child = bucket_roots[b_id];
            let node = &mut self.raw_nodes[nid as usize];
            if small_is_left {
                node.left = small_child;
                node.right = heavy_child;
            } else {
                node.left = heavy_child;
                node.right = small_child;
            }
            heavy_child = nid;
        }
        spine[0].0
    }

    /// Re-indexes the raw nodes into contiguous DFS preorder and packs tree-ordered coordinates.
    fn finish<M: Metric>(self, root: NodeId, metric: M) -> SplitTree<M> {
        let n_nodes = self.raw_nodes.len();
        let mut nodes: Vec<SplitNode> = Vec::with_capacity(n_nodes);
        let mut order = Vec::with_capacity(self.n_points);
        let mut inv_order = vec![0u32; self.n_points];
        let mut coords = Vec::with_capacity(self.n_points * self.dim);
        let mut height = 0u32;

        // Iterative DFS emitting nodes in preorder with exact contiguous point slices.
        enum Frame {
            Enter {
                raw: NodeId,
                parent: NodeId,
                depth: u32,
                is_left: bool,
            },
            Exit {
                new_id: NodeId,
            },
        }
        let mut stack = vec![Frame::Enter {
            raw: root,
            parent: NULL_NODE,
            depth: 0,
            is_left: false,
        }];

        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Enter {
                    raw,
                    parent,
                    depth,
                    is_left,
                } => {
                    let new_id = nodes.len() as NodeId;
                    height = height.max(depth);
                    if parent != NULL_NODE {
                        if is_left {
                            nodes[parent as usize].left = new_id;
                        } else {
                            nodes[parent as usize].right = new_id;
                        }
                    }
                    let rn = &self.raw_nodes[raw as usize];
                    let begin = order.len() as u32;
                    if rn.left == NULL_NODE {
                        for &pid in &rn.leaf_pts {
                            let pos = order.len() as u32;
                            order.push(pid);
                            inv_order[pid as usize] = pos;
                            let src = pid as usize * self.dim;
                            coords.extend_from_slice(&self.raw_coords[src..src + self.dim]);
                        }
                        let end = order.len() as u32;
                        nodes.push(SplitNode {
                            left: NULL_NODE,
                            right: NULL_NODE,
                            parent,
                            points_begin: begin,
                            points_end: end,
                            split_dim: u32::MAX,
                            split_val: f64::NAN,
                            max_side: 0.0,
                            enclosing_radius: 0.0,
                            depth,
                        });
                    } else {
                        nodes.push(SplitNode {
                            left: NULL_NODE,
                            right: NULL_NODE,
                            parent,
                            points_begin: begin,
                            points_end: begin,
                            split_dim: rn.split_dim,
                            split_val: rn.split_val,
                            max_side: 0.0,
                            enclosing_radius: 0.0,
                            depth,
                        });
                        stack.push(Frame::Exit { new_id });
                        stack.push(Frame::Enter {
                            raw: rn.right,
                            parent: new_id,
                            depth: depth + 1,
                            is_left: false,
                        });
                        stack.push(Frame::Enter {
                            raw: rn.left,
                            parent: new_id,
                            depth: depth + 1,
                            is_left: true,
                        });
                    }
                }
                Frame::Exit { new_id } => {
                    nodes[new_id as usize].points_end = order.len() as u32;
                }
            }
        }

        SplitTree {
            metric,
            layout: TreeLayout::Dfs,
            n_points: self.n_points,
            dim: self.dim,
            height,
            nodes,
            aabb_mins: Vec::new(),
            aabb_maxs: Vec::new(),
            order,
            inv_order,
            coords,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Neighbor {
    dist: Distance,
    id: PointId,
}

impl PartialEq for Neighbor {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits() && self.id == other.id
    }
}

impl Eq for Neighbor {}

impl PartialOrd for Neighbor {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Neighbor {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.id.cmp(&other.id))
    }
}

#[inline]
fn boxes_intersect(aabb: AabbView<'_>, low: &[f64], high: &[f64]) -> bool {
    for d in 0..low.len() {
        if aabb.max[d] < low[d] || aabb.min[d] > high[d] {
            return false;
        }
    }
    true
}

#[inline]
fn box_enclosed(aabb: AabbView<'_>, low: &[f64], high: &[f64]) -> bool {
    for d in 0..low.len() {
        if aabb.min[d] < low[d] || aabb.max[d] > high[d] {
            return false;
        }
    }
    true
}

fn collect_contiguous_rows(points: ArrayView2<'_, f64>) -> Result<Vec<f64>, TreeError> {
    let (n, d) = points.dim();
    let mut flat = Vec::with_capacity(n * d);
    for row in points.rows() {
        for &v in row {
            if !v.is_finite() {
                return Err(TreeError::NonFiniteValue(
                    "points contains non-finite values".to_string(),
                ));
            }
            flat.push(v);
        }
    }
    Ok(flat)
}
