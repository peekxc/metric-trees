//! Arena-allocated axis-aligned $k$-d tree supporting $L_p$ metrics, sliding-midpoint and median splits.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use ndarray::ArrayView2;

use crate::bounds::AabbView;
use crate::inspect::KdTreeStructure;
use crate::metrics::{LpMetric, Metric};
use crate::tree::MetricTree;
use crate::types::{
    CsrGraph, Distance, KnnResult, NULL_NODE, NodeId, PointId, TreeError, ensure_all_finite,
    ensure_u32_capacity,
};
use crate::veb::{TreeLayout, compute_bfs_order, compute_veb_order};

/// Hyperplane splitting heuristic used during [`KdTree`] construction.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SplitRule {
    /// Arya–Mount sliding-midpoint split: bisects the longest cell side (breaking ties
    /// by maximum data spread) and slides the cut to avoid empty children.
    #[default]
    SlidingMidpoint,
    /// Balanced median split along the coordinate axis of maximum data spread.
    Median,
}

impl SplitRule {
    /// Parses a canonical split-rule name (`"sliding_midpoint"` or `"median"`).
    pub fn from_name(name: &str) -> Result<Self, TreeError> {
        match name {
            "sliding_midpoint" => Ok(Self::SlidingMidpoint),
            "median" => Ok(Self::Median),
            other => Err(TreeError::InvalidParameter(format!(
                "split_rule must be 'sliding_midpoint' or 'median', got '{other}'"
            ))),
        }
    }

    /// Returns the canonical string identifier of this split rule.
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::SlidingMidpoint => "sliding_midpoint",
            Self::Median => "median",
        }
    }
}

/// Compact node stored contiguously inside a [`KdTree`] arena.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KdNode {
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
    /// Coordinate axis used to partition this node (`u32::MAX` for leaves).
    pub split_dim: u32,
    /// Coordinate threshold value (`NaN` for leaves).
    pub split_val: f64,
    /// Exact maximum distance from this node's AABB center to any descendant point.
    pub furthest_descendant_dist: Distance,
    /// Depth from the root (root has depth 0).
    pub depth: u32,
}

impl KdNode {
    /// Returns `true` when this node is a leaf.
    #[inline]
    #[must_use]
    pub fn is_leaf(&self) -> bool {
        self.left == NULL_NODE
    }
}

/// Arena-allocated $k$-d tree for exact spatial indexing in $\mathbb{R}^d$ under $L_p$ metrics.
///
/// Nodes, tight bounding boxes, and tree-ordered point coordinates live in flat contiguous
/// `Vec` arenas so single-tree and dual-tree traversals avoid pointer chasing and indirect
/// coordinate gathers.
#[derive(Debug, Clone)]
pub struct KdTree<M: Metric = LpMetric> {
    metric: M,
    split_rule: SplitRule,
    layout: TreeLayout,
    leaf_size: usize,
    n_points: usize,
    dim: usize,
    height: u32,
    nodes: Vec<KdNode>,
    aabb_mins: Vec<f64>,
    aabb_maxs: Vec<f64>,
    /// Maps tree position `pos` -> caller point ID.
    order: Vec<PointId>,
    /// Maps caller point ID -> tree position `pos`.
    inv_order: Vec<PointId>,
    /// Flat row-major `(n_points, dim)` coordinates stored in contiguous tree order.
    coords: Vec<f64>,
}

impl<M: Metric> KdTree<M> {
    /// Builds a $k$-d tree from a 2D row-major `points` view of shape `(n_points, dim)`.
    ///
    /// # Errors
    /// Returns [`TreeError`] if `metric` does not support AABB bounds, `dim == 0`,
    /// `leaf_size == 0`, `points` contains non-finite values, or `n_points` exceeds `u32` capacity.
    pub fn build(
        points: ArrayView2<'_, f64>,
        metric: M,
        leaf_size: usize,
        split_rule: SplitRule,
    ) -> Result<Self, TreeError> {
        if !metric.supports_aabb() {
            return Err(TreeError::UnsupportedMetric(format!(
                "KdTree requires an AABB-compatible Lp metric, got '{}'",
                metric.name()
            )));
        }
        let (n_points, dim) = points.dim();
        if dim == 0 {
            return Err(TreeError::InvalidParameter(
                "points must have at least 1 dimension".to_string(),
            ));
        }
        if leaf_size == 0 {
            return Err(TreeError::InvalidParameter(
                "leaf_size must be at least 1".to_string(),
            ));
        }
        ensure_u32_capacity(n_points)?;

        let raw_coords = collect_contiguous_rows(points)?;
        if n_points == 0 {
            return Ok(Self::empty(metric, split_rule, leaf_size, dim));
        }

        let mut builder = KdBuilder::new(&raw_coords, n_points, dim, leaf_size, split_rule);
        let (mut cell_min, mut cell_max) = builder.compute_tight_aabb_vec(0, n_points);
        let _root = builder.build_node(0, n_points, NULL_NODE, 0, &mut cell_min, &mut cell_max);

        let mut tree = builder.finish(metric);
        tree.compute_furthest_descendant_dists();
        Ok(tree)
    }

    fn empty(metric: M, split_rule: SplitRule, leaf_size: usize, dim: usize) -> Self {
        Self {
            metric,
            split_rule,
            layout: TreeLayout::Dfs,
            leaf_size,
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

    /// Returns the splitting rule used to construct this tree.
    #[inline]
    #[must_use]
    pub fn split_rule(&self) -> SplitRule {
        self.split_rule
    }

    /// Returns the configured maximum leaf bucket size.
    #[inline]
    #[must_use]
    pub fn leaf_size(&self) -> usize {
        self.leaf_size
    }

    /// Returns the maximum depth of the tree (0 when empty or containing a single root).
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

    /// Returns the flat node arena slice.
    #[inline]
    #[must_use]
    pub fn nodes(&self) -> &[KdNode] {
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
    pub fn point_at_pos(&self, pos: usize) -> &[f64] {
        let start = pos * self.dim;
        &self.coords[start..start + self.dim]
    }

    /// Returns the coordinate slice for caller point identifier `id`.
    #[inline]
    #[must_use]
    pub fn point_by_id(&self, id: PointId) -> &[f64] {
        let pos = self.inv_order[id as usize] as usize;
        self.point_at_pos(pos)
    }

    /// Computes exact $k$ nearest neighbors for every row of `queries`.
    ///
    /// If `k > self.num_points()`, the returned column width is clamped to `self.num_points()`.
    /// Ties at identical distance are broken deterministically by smaller caller [`PointId`].
    pub fn query_knn(
        &self,
        queries: ArrayView2<'_, f64>,
        k: usize,
    ) -> Result<KnnResult, TreeError> {
        self.query_knn_approx(queries, k, 0.0)
    }

    /// Computes exact (`eps = 0.0`) or $(1 + \varepsilon)$-approximate $k$ nearest neighbors
    /// for every row of `queries`.
    pub fn query_knn_approx(
        &self,
        queries: ArrayView2<'_, f64>,
        k: usize,
        eps: Distance,
    ) -> Result<KnnResult, TreeError> {
        if !eps.is_finite() || eps < 0.0 {
            return Err(TreeError::InvalidParameter(format!(
                "eps must be finite and >= 0, got {eps}"
            )));
        }
        let (num_queries, q_dim) = queries.dim();
        self.validate_query_dim(q_dim)?;
        let q_coords = collect_contiguous_rows(queries)?;
        let k_eff = k.min(self.n_points);
        if num_queries == 0 || k_eff == 0 {
            return Ok(KnnResult::empty(num_queries, k_eff));
        }

        let inv_approx = 1.0 / (1.0 + eps);
        let mut indices = Vec::with_capacity(num_queries * k_eff);
        let mut distances = Vec::with_capacity(num_queries * k_eff);
        let mut heap: BinaryHeap<HeapNeighbor> = BinaryHeap::with_capacity(k_eff + 1);
        let mut stack: Vec<(NodeId, Distance)> = Vec::with_capacity(64);
        let mut row_buf: Vec<HeapNeighbor> = Vec::with_capacity(k_eff);

        for qi in 0..num_queries {
            let q = &q_coords[qi * self.dim..(qi + 1) * self.dim];
            self.knn_single(q, k_eff, eps, inv_approx, &mut heap, &mut stack);
            row_buf.clear();
            while let Some(item) = heap.pop() {
                row_buf.push(item);
            }
            for item in row_buf.iter().rev() {
                indices.push(item.id);
                distances.push(self.metric.finalize_distance(item.raw_dist));
            }
        }

        Ok(KnnResult {
            num_queries,
            k: k_eff,
            indices,
            distances,
        })
    }

    /// Counts reference points within closed radius `radius` ($d(q, x) \le r$) for every query row
    /// using whole-box acceptance without materializing CSR neighbor arrays.
    pub fn count_radius(
        &self,
        queries: ArrayView2<'_, f64>,
        radius: Distance,
    ) -> Result<Vec<usize>, TreeError> {
        let (num_queries, q_dim) = queries.dim();
        self.validate_query_dim(q_dim)?;
        if radius.is_nan() || radius < 0.0 {
            return Err(TreeError::InvalidParameter(format!(
                "radius must be non-negative and non-NaN, got {radius}"
            )));
        }
        let q_coords = collect_contiguous_rows(queries)?;
        if num_queries == 0 || self.n_points == 0 {
            return Ok(vec![0; num_queries]);
        }

        let raw_r = self.metric.raw_from_distance(radius);
        let mut counts = Vec::with_capacity(num_queries);
        let mut stack: Vec<NodeId> = Vec::with_capacity(64);
        for qi in 0..num_queries {
            let q = &q_coords[qi * self.dim..(qi + 1) * self.dim];
            counts.push(self.count_radius_single(q, raw_r, &mut stack));
        }
        Ok(counts)
    }

    /// Returns sorted caller point IDs inside the closed $d$-dimensional box `[low, high]`.
    pub fn query_box(&self, low: &[f64], high: &[f64]) -> Result<Vec<PointId>, TreeError> {
        if low.len() != self.dim {
            return Err(TreeError::DimensionMismatch {
                expected: self.dim,
                actual: low.len(),
            });
        }
        if high.len() != self.dim {
            return Err(TreeError::DimensionMismatch {
                expected: self.dim,
                actual: high.len(),
            });
        }
        ensure_all_finite(low, "low")?;
        ensure_all_finite(high, "high")?;
        for j in 0..self.dim {
            if low[j] > high[j] {
                return Err(TreeError::InvalidParameter(format!(
                    "box lower bound low[{j}]={} exceeds high[{j}]={}",
                    low[j], high[j]
                )));
            }
        }
        if self.nodes.is_empty() {
            return Ok(Vec::new());
        }

        let mut hits = Vec::new();
        let mut stack = vec![0u32];
        while let Some(node_id) = stack.pop() {
            let aabb = self.node_aabb(node_id);
            let mut disjoint = false;
            let mut contained = true;
            for j in 0..self.dim {
                if aabb.max[j] < low[j] || aabb.min[j] > high[j] {
                    disjoint = true;
                    break;
                }
                if aabb.min[j] < low[j] || aabb.max[j] > high[j] {
                    contained = false;
                }
            }
            if disjoint {
                continue;
            }
            let node = self.nodes[node_id as usize];
            if contained {
                hits.extend_from_slice(
                    &self.order[node.points_begin as usize..node.points_end as usize],
                );
                continue;
            }
            if node.is_leaf() {
                for pos in node.points_begin as usize..node.points_end as usize {
                    let pt = self.point_at_pos(pos);
                    if (0..self.dim).all(|j| pt[j] >= low[j] && pt[j] <= high[j]) {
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

    /// Computes all neighbors within closed radius `radius` ($d(q, x) \le r$) for every query row.
    ///
    /// Returns a canonical CSR graph whose rows are sorted by ascending `(distance, point_id)`.
    pub fn query_radius(
        &self,
        queries: ArrayView2<'_, f64>,
        radius: Distance,
    ) -> Result<CsrGraph, TreeError> {
        let (num_queries, q_dim) = queries.dim();
        self.validate_query_dim(q_dim)?;
        if radius.is_nan() || radius < 0.0 {
            return Err(TreeError::InvalidParameter(format!(
                "radius must be non-negative and non-NaN, got {radius}"
            )));
        }
        let q_coords = collect_contiguous_rows(queries)?;
        if num_queries == 0 || self.n_points == 0 {
            return Ok(CsrGraph::empty(num_queries));
        }

        let raw_r = self.metric.raw_from_distance(radius);
        let mut indptr = Vec::with_capacity(num_queries + 1);
        indptr.push(0);
        let mut indices = Vec::new();
        let mut data = Vec::new();
        let mut stack: Vec<NodeId> = Vec::with_capacity(64);
        let mut row_hits: Vec<(Distance, PointId)> = Vec::new();

        for qi in 0..num_queries {
            let q = &q_coords[qi * self.dim..(qi + 1) * self.dim];
            row_hits.clear();
            self.radius_single(q, raw_r, &mut stack, &mut row_hits);
            row_hits.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            for &(dist, id) in &row_hits {
                indices.push(id);
                data.push(dist);
            }
            indptr.push(indices.len());
        }

        Ok(CsrGraph {
            indptr,
            indices,
            data,
        })
    }

    /// Reorders the node arena and bounding-box buffers in $O(n)$ time into the specified
    /// memory layout (`Dfs`, `Bfs`, or cache-oblivious `Veb`) without altering query results.
    pub fn compact(&mut self, layout: TreeLayout) {
        self.layout = layout;
        let n_nodes = self.nodes.len();
        if n_nodes <= 1 {
            return;
        }
        let nodes_ref = &self.nodes;
        let new_to_old = match layout {
            TreeLayout::Dfs => {
                let mut order = Vec::with_capacity(n_nodes);
                let mut stack = vec![0u32];
                while let Some(u) = stack.pop() {
                    order.push(u);
                    let node = nodes_ref[u as usize];
                    if node.right != NULL_NODE {
                        stack.push(node.right);
                    }
                    if node.left != NULL_NODE {
                        stack.push(node.left);
                    }
                }
                order
            }
            TreeLayout::Bfs => compute_bfs_order(0, n_nodes, |u, out| {
                let node = nodes_ref[u as usize];
                if node.left != NULL_NODE {
                    out.push(node.left);
                }
                if node.right != NULL_NODE {
                    out.push(node.right);
                }
            }),
            TreeLayout::Veb => compute_veb_order(0, n_nodes, |u, out| {
                let node = nodes_ref[u as usize];
                if node.left != NULL_NODE {
                    out.push(node.left);
                }
                if node.right != NULL_NODE {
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
    }

    /// Exports a read-only structural snapshot for SVG/notebook visualization and WASM rendering.
    #[must_use]
    pub fn structure(&self) -> KdTreeStructure {
        let n_nodes = self.nodes.len();
        let mut left = Vec::with_capacity(n_nodes);
        let mut right = Vec::with_capacity(n_nodes);
        let mut parent = Vec::with_capacity(n_nodes);
        let mut depth = Vec::with_capacity(n_nodes);
        let mut counts = Vec::with_capacity(n_nodes);
        let mut split_dim = Vec::with_capacity(n_nodes);
        let mut split_val = Vec::with_capacity(n_nodes);

        for node in &self.nodes {
            left.push(node.left);
            right.push(node.right);
            parent.push(node.parent);
            depth.push(node.depth);
            counts.push(node.points_end - node.points_begin);
            split_dim.push(node.split_dim);
            split_val.push(node.split_val);
        }

        let mut points = vec![0.0_f64; self.n_points * self.dim];
        for (pos, &caller_id) in self.order.iter().enumerate() {
            let dst = caller_id as usize * self.dim;
            let src = pos * self.dim;
            points[dst..dst + self.dim].copy_from_slice(&self.coords[src..src + self.dim]);
        }

        KdTreeStructure {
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
            aabb_mins: self.aabb_mins.clone(),
            aabb_maxs: self.aabb_maxs.clone(),
            points,
        }
    }

    fn validate_query_dim(&self, q_dim: usize) -> Result<(), TreeError> {
        if q_dim != self.dim {
            return Err(TreeError::DimensionMismatch {
                expected: self.dim,
                actual: q_dim,
            });
        }
        Ok(())
    }

    #[inline]
    fn raw_pruning_bound(
        &self,
        heap_top_raw: Distance,
        eps: Distance,
        inv_approx: Distance,
    ) -> Distance {
        if eps == 0.0 || heap_top_raw.is_infinite() {
            heap_top_raw
        } else {
            self.metric
                .raw_from_distance(self.metric.finalize_distance(heap_top_raw) * inv_approx)
        }
    }

    fn knn_single(
        &self,
        query: &[f64],
        k: usize,
        eps: Distance,
        inv_approx: Distance,
        heap: &mut BinaryHeap<HeapNeighbor>,
        stack: &mut Vec<(NodeId, Distance)>,
    ) {
        heap.clear();
        stack.clear();
        let root_lb = self.metric.min_raw_point_aabb(query, self.node_aabb(0));
        stack.push((0, root_lb));

        while let Some((node_id, lb)) = stack.pop() {
            if heap.len() == k {
                let top_raw = heap.peek().map_or(f64::INFINITY, |h| h.raw_dist);
                if lb > self.raw_pruning_bound(top_raw, eps, inv_approx) {
                    continue;
                }
            }
            let node = self.nodes[node_id as usize];
            if node.is_leaf() {
                self.scan_leaf_knn(query, node, k, heap);
                continue;
            }
            let lb_left = self
                .metric
                .min_raw_point_aabb(query, self.node_aabb(node.left));
            let lb_right = self
                .metric
                .min_raw_point_aabb(query, self.node_aabb(node.right));
            let bound = if heap.len() == k {
                let top_raw = heap.peek().map_or(f64::INFINITY, |h| h.raw_dist);
                self.raw_pruning_bound(top_raw, eps, inv_approx)
            } else {
                f64::INFINITY
            };
            // Push farther child first so the nearer child is popped and explored next.
            if lb_left <= lb_right {
                if lb_right <= bound {
                    stack.push((node.right, lb_right));
                }
                if lb_left <= bound {
                    stack.push((node.left, lb_left));
                }
            } else {
                if lb_left <= bound {
                    stack.push((node.left, lb_left));
                }
                if lb_right <= bound {
                    stack.push((node.right, lb_right));
                }
            }
        }
    }

    fn count_radius_single(
        &self,
        query: &[f64],
        raw_r: Distance,
        stack: &mut Vec<NodeId>,
    ) -> usize {
        stack.clear();
        stack.push(0);
        let mut count = 0usize;

        while let Some(node_id) = stack.pop() {
            let aabb = self.node_aabb(node_id);
            if self.metric.min_raw_point_aabb(query, aabb) > raw_r {
                continue;
            }
            let node = self.nodes[node_id as usize];
            if self.metric.max_raw_point_aabb(query, aabb) <= raw_r {
                count += (node.points_end - node.points_begin) as usize;
                continue;
            }
            if node.is_leaf() {
                for pos in node.points_begin as usize..node.points_end as usize {
                    if self.metric.raw_distance(query, self.point_at_pos(pos)) <= raw_r {
                        count += 1;
                    }
                }
            } else {
                stack.push(node.right);
                stack.push(node.left);
            }
        }
        count
    }

    fn scan_leaf_knn(
        &self,
        query: &[f64],
        node: KdNode,
        k: usize,
        heap: &mut BinaryHeap<HeapNeighbor>,
    ) {
        for pos in node.points_begin as usize..node.points_end as usize {
            let raw_dist = self.metric.raw_distance(query, self.point_at_pos(pos));
            let candidate = HeapNeighbor {
                raw_dist,
                id: self.order[pos],
            };
            if heap.len() < k {
                heap.push(candidate);
            } else if let Some(&top) = heap.peek()
                && candidate < top
            {
                heap.pop();
                heap.push(candidate);
            }
        }
    }

    fn radius_single(
        &self,
        query: &[f64],
        raw_r: Distance,
        stack: &mut Vec<NodeId>,
        hits: &mut Vec<(Distance, PointId)>,
    ) {
        stack.clear();
        stack.push(0);

        while let Some(node_id) = stack.pop() {
            let aabb = self.node_aabb(node_id);
            if self.metric.min_raw_point_aabb(query, aabb) > raw_r {
                continue;
            }
            let node = self.nodes[node_id as usize];
            if self.metric.max_raw_point_aabb(query, aabb) <= raw_r {
                for pos in node.points_begin as usize..node.points_end as usize {
                    let dist = self.metric.distance(query, self.point_at_pos(pos));
                    hits.push((dist, self.order[pos]));
                }
                continue;
            }
            if node.is_leaf() {
                for pos in node.points_begin as usize..node.points_end as usize {
                    let raw_d = self.metric.raw_distance(query, self.point_at_pos(pos));
                    if raw_d <= raw_r {
                        hits.push((self.metric.finalize_distance(raw_d), self.order[pos]));
                    }
                }
            } else {
                stack.push(node.right);
                stack.push(node.left);
            }
        }
    }

    fn compute_furthest_descendant_dists(&mut self) {
        let mut center = vec![0.0_f64; self.dim];
        for node_idx in 0..self.nodes.len() {
            let start = node_idx * self.dim;
            let aabb = AabbView::new(
                &self.aabb_mins[start..start + self.dim],
                &self.aabb_maxs[start..start + self.dim],
            );
            aabb.write_center(&mut center);
            let node = self.nodes[node_idx];
            let mut max_raw = 0.0_f64;
            for pos in node.points_begin as usize..node.points_end as usize {
                let raw = self.metric.raw_distance(&center, self.point_at_pos(pos));
                max_raw = max_raw.max(raw);
            }
            self.nodes[node_idx].furthest_descendant_dist = self.metric.finalize_distance(max_raw);
        }
    }
}

impl<M: Metric> MetricTree for KdTree<M> {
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
        self.nodes[node as usize].furthest_descendant_dist
    }

    #[inline]
    fn point_distance(&self, self_pt: PointId, other: &Self, other_pt: PointId) -> Distance {
        self.metric
            .distance(self.point_by_id(self_pt), other.point_by_id(other_pt))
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

/// Max-heap entry ordered by `(raw_dist, id)` so ties break toward smaller caller `PointId`.
#[derive(Debug, Clone, Copy)]
struct HeapNeighbor {
    raw_dist: Distance,
    id: PointId,
}

impl PartialEq for HeapNeighbor {
    fn eq(&self, other: &Self) -> bool {
        self.raw_dist.to_bits() == other.raw_dist.to_bits() && self.id == other.id
    }
}

impl Eq for HeapNeighbor {}

impl PartialOrd for HeapNeighbor {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapNeighbor {
    fn cmp(&self, other: &Self) -> Ordering {
        self.raw_dist
            .total_cmp(&other.raw_dist)
            .then_with(|| self.id.cmp(&other.id))
    }
}

/// Copies a potentially strided 2D array view into a validated finite row-major `Vec<f64>`.
fn collect_contiguous_rows(view: ArrayView2<'_, f64>) -> Result<Vec<f64>, TreeError> {
    if let Some(slice) = view.as_slice() {
        ensure_all_finite(slice, "points")?;
        return Ok(slice.to_vec());
    }
    let mut buf = Vec::with_capacity(view.len());
    for row in view.rows() {
        for &val in row {
            if !val.is_finite() {
                return Err(TreeError::NonFiniteValue(
                    "points contains NaN or infinite values".to_string(),
                ));
            }
            buf.push(val);
        }
    }
    Ok(buf)
}

/// Internal arena builder that partitions point indices in place before compacting coordinates.
struct KdBuilder<'a> {
    raw_coords: &'a [f64],
    n_points: usize,
    dim: usize,
    leaf_size: usize,
    split_rule: SplitRule,
    height: u32,
    order: Vec<PointId>,
    nodes: Vec<KdNode>,
    aabb_mins: Vec<f64>,
    aabb_maxs: Vec<f64>,
}

impl<'a> KdBuilder<'a> {
    fn new(
        raw_coords: &'a [f64],
        n_points: usize,
        dim: usize,
        leaf_size: usize,
        split_rule: SplitRule,
    ) -> Self {
        let est_nodes = (2 * (n_points / leaf_size.max(1)) + 4).max(1);
        Self {
            raw_coords,
            n_points,
            dim,
            leaf_size,
            split_rule,
            height: 0,
            order: (0..n_points as PointId).collect(),
            nodes: Vec::with_capacity(est_nodes),
            aabb_mins: Vec::with_capacity(est_nodes * dim),
            aabb_maxs: Vec::with_capacity(est_nodes * dim),
        }
    }

    #[inline]
    fn coord(&self, point_id: PointId, axis: usize) -> f64 {
        self.raw_coords[point_id as usize * self.dim + axis]
    }

    fn compute_tight_aabb_vec(&self, begin: usize, end: usize) -> (Vec<f64>, Vec<f64>) {
        let mut mins = vec![f64::INFINITY; self.dim];
        let mut maxs = vec![f64::NEG_INFINITY; self.dim];
        self.write_tight_aabb(begin, end, &mut mins, &mut maxs);
        (mins, maxs)
    }

    fn write_tight_aabb(&self, begin: usize, end: usize, mins: &mut [f64], maxs: &mut [f64]) {
        mins.fill(f64::INFINITY);
        maxs.fill(f64::NEG_INFINITY);
        for &pid in &self.order[begin..end] {
            let row = &self.raw_coords[pid as usize * self.dim..(pid as usize + 1) * self.dim];
            for d in 0..self.dim {
                mins[d] = mins[d].min(row[d]);
                maxs[d] = maxs[d].max(row[d]);
            }
        }
    }

    fn build_node(
        &mut self,
        begin: usize,
        end: usize,
        parent: NodeId,
        depth: u32,
        cell_min: &mut [f64],
        cell_max: &mut [f64],
    ) -> NodeId {
        let node_id = self.nodes.len() as NodeId;
        self.height = self.height.max(depth);
        let aabb_start = self.aabb_mins.len();
        self.aabb_mins.resize(aabb_start + self.dim, f64::INFINITY);
        self.aabb_maxs
            .resize(aabb_start + self.dim, f64::NEG_INFINITY);
        for &pid in &self.order[begin..end] {
            let row = &self.raw_coords[pid as usize * self.dim..(pid as usize + 1) * self.dim];
            for d in 0..self.dim {
                let lo = &mut self.aabb_mins[aabb_start + d];
                let hi = &mut self.aabb_maxs[aabb_start + d];
                *lo = lo.min(row[d]);
                *hi = hi.max(row[d]);
            }
        }
        self.nodes.push(KdNode {
            left: NULL_NODE,
            right: NULL_NODE,
            parent,
            points_begin: begin as u32,
            points_end: end as u32,
            split_dim: u32::MAX,
            split_val: f64::NAN,
            furthest_descendant_dist: 0.0,
            depth,
        });

        let count = end - begin;
        if count <= self.leaf_size {
            return node_id;
        }

        let Some((split_dim, split_val, mid)) =
            self.choose_split(begin, end, cell_min, cell_max, aabb_start)
        else {
            return node_id;
        };

        let saved_max = cell_max[split_dim];
        cell_max[split_dim] = split_val;
        let left_id = self.build_node(begin, mid, node_id, depth + 1, cell_min, cell_max);
        cell_max[split_dim] = saved_max;

        let saved_min = cell_min[split_dim];
        cell_min[split_dim] = split_val;
        let right_id = self.build_node(mid, end, node_id, depth + 1, cell_min, cell_max);
        cell_min[split_dim] = saved_min;

        let node = &mut self.nodes[node_id as usize];
        node.left = left_id;
        node.right = right_id;
        node.split_dim = split_dim as u32;
        node.split_val = split_val;
        node_id
    }

    fn choose_split(
        &mut self,
        begin: usize,
        end: usize,
        cell_min: &[f64],
        cell_max: &[f64],
        aabb_start: usize,
    ) -> Option<(usize, f64, usize)> {
        let aabb_end = aabb_start + self.dim;
        match self.split_rule {
            SplitRule::SlidingMidpoint => {
                let (_, global_spread) = max_spread_axis(
                    &self.aabb_mins[aabb_start..aabb_end],
                    &self.aabb_maxs[aabb_start..aabb_end],
                );
                if global_spread <= 0.0 {
                    return None;
                }
                let cut_dim = select_sliding_axis(
                    cell_min,
                    cell_max,
                    &self.aabb_mins[aabb_start..aabb_end],
                    &self.aabb_maxs[aabb_start..aabb_end],
                );
                let pt_min = self.aabb_mins[aabb_start + cut_dim];
                let pt_max = self.aabb_maxs[aabb_start + cut_dim];
                if pt_max <= pt_min {
                    return self.split_median(begin, end, aabb_start);
                }
                let ideal = 0.5 * (cell_min[cut_dim] + cell_max[cut_dim]);
                let cut_val = ideal.clamp(pt_min, pt_max);
                let (br1, br2) = self.partition_three_way(begin, end, cut_dim, cut_val);
                let count = end - begin;
                let n_lo = if ideal < pt_min {
                    1
                } else if ideal > pt_max {
                    count - 1
                } else {
                    (count / 2).clamp(br1.max(1), br2.min(count - 1))
                };
                Some((cut_dim, cut_val, begin + n_lo))
            }
            SplitRule::Median => self.split_median(begin, end, aabb_start),
        }
    }

    fn split_median(
        &mut self,
        begin: usize,
        end: usize,
        aabb_start: usize,
    ) -> Option<(usize, f64, usize)> {
        let aabb_end = aabb_start + self.dim;
        let (cut_dim, max_spread) = max_spread_axis(
            &self.aabb_mins[aabb_start..aabb_end],
            &self.aabb_maxs[aabb_start..aabb_end],
        );
        if max_spread <= 0.0 {
            return None;
        }
        let count = end - begin;
        let n_lo = count / 2;
        let raw = self.raw_coords;
        let dim = self.dim;
        self.order[begin..end].select_nth_unstable_by(n_lo, |&a, &b| {
            let ca = raw[a as usize * dim + cut_dim];
            let cb = raw[b as usize * dim + cut_dim];
            ca.total_cmp(&cb).then_with(|| a.cmp(&b))
        });
        let split_val = self.coord(self.order[begin + n_lo], cut_dim);
        Some((cut_dim, split_val, begin + n_lo))
    }

    /// Dutch National Flag partition of `order[begin..end]` around `cut_val` on `axis`.
    /// Returns relative offsets `(br1, br2)` where `< cut_val` is `0..br1`, `==` is `br1..br2`.
    fn partition_three_way(
        &mut self,
        begin: usize,
        end: usize,
        axis: usize,
        cut_val: f64,
    ) -> (usize, usize) {
        let slice = &mut self.order[begin..end];
        let (mut lt, mut i, mut gt) = (0usize, 0usize, slice.len());
        while i < gt {
            let v = self.raw_coords[slice[i] as usize * self.dim + axis];
            if v < cut_val {
                slice.swap(lt, i);
                lt += 1;
                i += 1;
            } else if v > cut_val {
                gt -= 1;
                slice.swap(i, gt);
            } else {
                i += 1;
            }
        }
        (lt, gt)
    }

    fn finish<M: Metric>(self, metric: M) -> KdTree<M> {
        let mut inv_order = vec![0 as PointId; self.n_points];
        let mut coords = vec![0.0_f64; self.n_points * self.dim];
        for (pos, &pid) in self.order.iter().enumerate() {
            inv_order[pid as usize] = pos as PointId;
            let src = pid as usize * self.dim;
            let dst = pos * self.dim;
            coords[dst..dst + self.dim].copy_from_slice(&self.raw_coords[src..src + self.dim]);
        }

        KdTree {
            metric,
            split_rule: self.split_rule,
            layout: TreeLayout::Dfs,
            leaf_size: self.leaf_size,
            n_points: self.n_points,
            dim: self.dim,
            height: self.height,
            nodes: self.nodes,
            aabb_mins: self.aabb_mins,
            aabb_maxs: self.aabb_maxs,
            order: self.order,
            inv_order,
            coords,
        }
    }
}

fn max_spread_axis(tight_min: &[f64], tight_max: &[f64]) -> (usize, f64) {
    let mut best_dim = 0usize;
    let mut best_spread = -1.0_f64;
    for d in 0..tight_min.len() {
        let spread = tight_max[d] - tight_min[d];
        if spread > best_spread {
            best_spread = spread;
            best_dim = d;
        }
    }
    (best_dim, best_spread)
}

fn select_sliding_axis(
    cell_min: &[f64],
    cell_max: &[f64],
    tight_min: &[f64],
    tight_max: &[f64],
) -> usize {
    let mut max_side = 0.0_f64;
    for d in 0..cell_min.len() {
        max_side = max_side.max(cell_max[d] - cell_min[d]);
    }
    let threshold = (1.0 - 1e-3) * max_side;
    let mut best_dim = 0usize;
    let mut best_spread = -1.0_f64;
    for d in 0..cell_min.len() {
        if (cell_max[d] - cell_min[d]) >= threshold {
            let spread = tight_max[d] - tight_min[d];
            if spread > best_spread {
                best_spread = spread;
                best_dim = d;
            }
        }
    }
    best_dim
}
