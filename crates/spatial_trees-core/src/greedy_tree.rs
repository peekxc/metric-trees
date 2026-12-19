//! Exact greedy permutations (Gonzalez / farthest-point traversal) and binary greedy trees
//! (Chubet, Parikh, Sheehy, & Sheth, SOSA 2023).
//!
//! A greedy permutation $(p_0, \dots, p_{n-1})$ of a finite metric space $(P, d)$ repeatedly
//! selects the point farthest from its nearest already-selected predecessor $\pi(p_i)$.
//! Splitting each predecessor's leaf into `(left = predecessor, right = new point)` yields
//! a $2n - 1$ node binary hereditary ball tree whose nodes store only `(center, radius,
//! children)` and satisfy exact triangle-inequality bounds across arbitrary metric spaces.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use ndarray::ArrayView2;

use crate::inspect::GreedyTreeStructure;
use crate::metrics::{GeneralMetric, Precomputed};
use crate::tree::MetricTree;
use crate::types::{
    CsrGraph, Distance, KnnResult, NULL_NODE, NodeId, PointId, TreeError, ensure_all_finite,
    ensure_u32_capacity,
};
use crate::veb::{TreeLayout, compute_bfs_order, compute_veb_order};

/// Metric specification supported by [`GreedyTree`] and [`compute_greedy_permutation`].
pub type GreedyMetric = GeneralMetric;

/// Result of computing an exact greedy permutation (farthest-point ordering) over $(P, d)$.
#[derive(Debug, Clone, PartialEq)]
pub struct GreedyPermutation {
    /// Point indices $(p_0, \dots, p_{n-1})$ in greedy insertion order.
    pub order: Vec<PointId>,
    /// Nearest predecessor $\pi(p_i)$ among $\{p_0, \dots, p_{i-1}\}$ (`u32::MAX` for $i = 0$).
    pub predecessors: Vec<PointId>,
    /// Insertion radii $r_i = d(p_i, \pi(p_i))$ (`f64::INFINITY` for $i = 0$).
    pub radii: Vec<Distance>,
}

/// Compact node stored contiguously inside a [`GreedyTree`] arena.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GreedyNode {
    /// Caller point ID serving as this ball's center.
    pub center: PointId,
    /// Exact maximum distance from `center` to any leaf point in this subtree.
    pub radius: Distance,
    /// Left child node ID (`NULL_NODE` for leaves); shares `center` with parent.
    pub left: NodeId,
    /// Right child node ID (`NULL_NODE` for leaves).
    pub right: NodeId,
    /// Parent node ID (`NULL_NODE` for root).
    pub parent: NodeId,
    /// Contiguous start index into leaf-ordered point IDs.
    pub points_begin: u32,
    /// Exclusive end index into leaf-ordered point IDs.
    pub points_end: u32,
    /// Depth from the root (root at depth 0).
    pub depth: u32,
}

impl GreedyNode {
    /// Returns `true` when this node is a leaf.
    #[inline]
    #[must_use]
    pub fn is_leaf(&self) -> bool {
        self.left == NULL_NODE
    }
}

/// Binary hereditary ball tree built over a greedy permutation (Chubet et al., SOSA 2023).
///
/// Implements [`MetricTree`] across arbitrary metric spaces (Euclidean, $L_p$, cosine, and
/// precomputed finite metrics), supporting exact and $\epsilon$-approximate $k$-NN, radius
/// queries, dual-tree traversals, Dual-Tree Borůvka MST, and instant $r$-net extraction.
#[derive(Debug, Clone)]
pub struct GreedyTree {
    metric: GreedyMetric,
    layout: TreeLayout,
    n_points: usize,
    dim: usize,
    height: u32,
    /// Flat row-major `(n_points, dim)` coordinates in caller order (empty for Precomputed).
    coords: Vec<f64>,
    /// Underlying exact greedy permutation.
    permutation: GreedyPermutation,
    /// Contiguous binary tree arena (`2 * n_points - 1` nodes when `n_points > 0`).
    nodes: Vec<GreedyNode>,
    /// Leaf-order permutation of caller point IDs so every node owns `points_begin..points_end`.
    leaf_order: Vec<PointId>,
}

impl GreedyTree {
    /// Builds a [`GreedyTree`] from coordinate points and a metric in $O(n \log \Delta)$
    /// time in doubling spaces.
    pub fn build(
        points: ArrayView2<'_, f64>,
        metric: GreedyMetric,
        start: usize,
    ) -> Result<Self, TreeError> {
        if matches!(metric, GreedyMetric::Precomputed(_)) {
            return Err(TreeError::InvalidParameter(
                "use GreedyTree::from_precomputed for precomputed metrics".to_string(),
            ));
        }
        let (n_points, dim) = points.dim();
        if dim == 0 {
            return Err(TreeError::InvalidParameter(
                "points must have at least 1 dimension".to_string(),
            ));
        }
        ensure_u32_capacity(n_points)?;
        let coords = collect_rows(points)?;
        metric.validate_points(&coords, dim)?;
        if n_points == 0 {
            return Ok(Self::empty(metric, dim));
        }
        if start >= n_points {
            return Err(TreeError::InvalidParameter(format!(
                "start index {start} out of range for {n_points} points"
            )));
        }
        let dist = |i: PointId, j: PointId| -> Distance {
            let a = &coords[i as usize * dim..(i as usize + 1) * dim];
            let b = &coords[j as usize * dim..(j as usize + 1) * dim];
            metric.coord_distance(a, b)
        };
        let (perm, mut nodes) = build_permutation_and_topology(n_points, start, &dist);
        let (leaf_order, height) = finalize_tree_slices_and_radii(&mut nodes, n_points, &dist);
        Ok(Self {
            metric,
            layout: TreeLayout::Dfs,
            n_points,
            dim,
            height,
            coords,
            permutation: perm,
            nodes,
            leaf_order,
        })
    }

    /// Builds a [`GreedyTree`] over a precomputed finite metric space.
    pub fn from_precomputed(precomputed: Precomputed, start: usize) -> Result<Self, TreeError> {
        let n_points = precomputed.len();
        ensure_u32_capacity(n_points)?;
        if n_points == 0 {
            return Ok(Self::empty(GreedyMetric::Precomputed(precomputed), 0));
        }
        if start >= n_points {
            return Err(TreeError::InvalidParameter(format!(
                "start index {start} out of range for {n_points} points"
            )));
        }
        let dist = |i: PointId, j: PointId| -> Distance { precomputed.distance_ids(i, j) };
        let (perm, mut nodes) = build_permutation_and_topology(n_points, start, &dist);
        let (leaf_order, height) = finalize_tree_slices_and_radii(&mut nodes, n_points, &dist);
        Ok(Self {
            metric: GreedyMetric::Precomputed(precomputed),
            layout: TreeLayout::Dfs,
            n_points,
            dim: 0,
            height,
            coords: Vec::new(),
            permutation: perm,
            nodes,
            leaf_order,
        })
    }

    fn empty(metric: GreedyMetric, dim: usize) -> Self {
        Self {
            metric,
            layout: TreeLayout::Dfs,
            n_points: 0,
            dim,
            height: 0,
            coords: Vec::new(),
            permutation: GreedyPermutation {
                order: Vec::new(),
                predecessors: Vec::new(),
                radii: Vec::new(),
            },
            nodes: Vec::new(),
            leaf_order: Vec::new(),
        }
    }

    /// Number of indexed points.
    #[must_use]
    pub fn num_points(&self) -> usize {
        self.n_points
    }

    /// Ambient coordinate dimension (`0` for precomputed metrics).
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Number of nodes in the binary arena.
    #[must_use]
    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Contiguous binary node arena slice.
    #[inline]
    #[must_use]
    pub fn nodes(&self) -> &[GreedyNode] {
        &self.nodes
    }

    /// Maximum depth of the tree.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Current arena memory layout (`Dfs`, `Bfs`, or `Veb`).
    #[must_use]
    pub fn layout(&self) -> TreeLayout {
        self.layout
    }

    /// Flat row-major `(n_points, dim)` coordinate buffer (empty for precomputed metrics).
    #[must_use]
    pub fn coords(&self) -> &[f64] {
        &self.coords
    }

    /// Canonical lowercase metric name.
    #[must_use]
    pub fn metric_name(&self) -> String {
        self.metric.name()
    }

    /// Reference to the underlying exact [`GreedyPermutation`].
    #[must_use]
    pub fn permutation(&self) -> &GreedyPermutation {
        &self.permutation
    }

    /// Extracts the first `k` points of the greedy permutation (an exact $r_k$-net).
    #[must_use]
    pub fn prefix_net(&self, k: usize) -> &[PointId] {
        let take = k.min(self.n_points);
        &self.permutation.order[..take]
    }

    /// Extracts the maximal greedy prefix whose insertion radii are all $\ge \text{radius}$.
    #[must_use]
    pub fn net_at_radius(&self, radius: Distance) -> &[PointId] {
        if self.n_points == 0 {
            return &[];
        }
        // `radii[0] == inf`, followed by monotonically non-increasing radii.
        let count = self.permutation.radii.partition_point(|&r| r >= radius);
        &self.permutation.order[..count]
    }

    #[inline]
    fn dist_ids(&self, i: PointId, j: PointId) -> Distance {
        if i == j {
            return 0.0;
        }
        match &self.metric {
            GreedyMetric::Precomputed(pre) => pre.distance_ids(i, j),
            _ => {
                let d = self.dim;
                let a = &self.coords[i as usize * d..(i as usize + 1) * d];
                let b = &self.coords[j as usize * d..(j as usize + 1) * d];
                self.metric.coord_distance(a, b)
            }
        }
    }

    #[inline]
    fn dist_to_query(&self, id: PointId, query: &[f64]) -> Distance {
        let d = self.dim;
        let a = &self.coords[id as usize * d..(id as usize + 1) * d];
        self.metric.coord_distance(a, query)
    }

    /// Reorders the binary node arena in $O(n)$ time (`Dfs`, `Bfs`, or `Veb` layout).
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
        for &old_id in &new_to_old {
            let mut node = self.nodes[old_id as usize];
            node.left = remap(node.left);
            node.right = remap(node.right);
            node.parent = remap(node.parent);
            new_nodes.push(node);
        }
        self.nodes = new_nodes;
    }

    /// Exact (when `eps == 0.0`) or $(1 + \varepsilon)$-approximate $k$-NN via best-first
    /// greedy-tree proximity search (Chubet et al., SOSA 2023).
    pub fn query_knn(
        &self,
        queries: ArrayView2<'_, f64>,
        k: usize,
        eps: f64,
    ) -> Result<KnnResult, TreeError> {
        if matches!(self.metric, GreedyMetric::Precomputed(_)) {
            return Err(TreeError::UnsupportedMetric(
                "coordinate query_knn is unsupported on precomputed GreedyTree; use dual_tree_knn"
                    .to_string(),
            ));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(TreeError::InvalidParameter(format!(
                "eps must be finite and >= 0, got {eps}"
            )));
        }
        let (num_queries, q_dim) = queries.dim();
        if q_dim != self.dim {
            return Err(TreeError::DimensionMismatch {
                expected: self.dim,
                actual: q_dim,
            });
        }
        let q_coords = collect_rows(queries)?;
        self.metric.validate_points(&q_coords, q_dim)?;
        let k_eff = k.min(self.n_points);
        if num_queries == 0 || k_eff == 0 {
            return Ok(KnnResult {
                num_queries,
                k: k_eff,
                indices: Vec::new(),
                distances: Vec::new(),
            });
        }

        let approx_factor = 1.0 + eps;
        let mut indices = Vec::with_capacity(num_queries * k_eff);
        let mut distances = Vec::with_capacity(num_queries * k_eff);
        let mut knn_heap: BinaryHeap<MaxNeighbor> = BinaryHeap::with_capacity(k_eff + 1);
        let mut pq: BinaryHeap<MinNodeEntry> = BinaryHeap::new();

        for qi in 0..num_queries {
            let q = &q_coords[qi * self.dim..(qi + 1) * self.dim];
            knn_heap.clear();
            pq.clear();

            let root = self.nodes[0];
            let root_cd = self.dist_to_query(root.center, q);
            pq.push(MinNodeEntry {
                lb: (root_cd - root.radius).max(0.0),
                center_dist: root_cd,
                node: 0,
            });

            while let Some(top) = pq.pop() {
                let bound = if knn_heap.len() == k_eff {
                    knn_heap.peek().map_or(f64::INFINITY, |h| h.dist)
                } else {
                    f64::INFINITY
                };
                if top.lb * approx_factor > bound {
                    break;
                }
                let node = self.nodes[top.node as usize];
                if node.is_leaf() {
                    push_knn(&mut knn_heap, k_eff, top.center_dist, node.center);
                    continue;
                }
                // Left child shares `node.center`, so we reuse `top.center_dist` with 0 distance calls!
                let left = self.nodes[node.left as usize];
                let lb_l = (top.center_dist - left.radius).max(0.0);
                if lb_l * approx_factor <= bound {
                    pq.push(MinNodeEntry {
                        lb: lb_l,
                        center_dist: top.center_dist,
                        node: node.left,
                    });
                }
                let right = self.nodes[node.right as usize];
                let rd = self.dist_to_query(right.center, q);
                let lb_r = (rd - right.radius).max(0.0);
                if lb_r * approx_factor <= bound {
                    pq.push(MinNodeEntry {
                        lb: lb_r,
                        center_dist: rd,
                        node: node.right,
                    });
                }
            }

            let mut sorted: Vec<MaxNeighbor> = knn_heap.drain().collect();
            sorted.sort_unstable_by(|a, b| a.dist.total_cmp(&b.dist).then_with(|| a.id.cmp(&b.id)));
            for h in sorted {
                indices.push(h.id);
                distances.push(h.dist);
            }
        }
        Ok(KnnResult {
            num_queries,
            k: k_eff,
            indices,
            distances,
        })
    }

    /// Exact closed-ball radius search returning a canonical sorted CSR graph.
    pub fn query_radius(
        &self,
        queries: ArrayView2<'_, f64>,
        radius: Distance,
    ) -> Result<CsrGraph, TreeError> {
        if matches!(self.metric, GreedyMetric::Precomputed(_)) {
            return Err(TreeError::UnsupportedMetric(
                "coordinate query_radius is unsupported on precomputed GreedyTree; use dual_tree_radius"
                    .to_string(),
            ));
        }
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
        let q_coords = collect_rows(queries)?;
        self.metric.validate_points(&q_coords, q_dim)?;
        if num_queries == 0 || self.n_points == 0 {
            return Ok(CsrGraph::empty(num_queries));
        }

        let mut indptr = Vec::with_capacity(num_queries + 1);
        indptr.push(0);
        let mut indices = Vec::new();
        let mut data = Vec::new();
        let mut stack: Vec<(NodeId, Distance)> = Vec::with_capacity(64);
        let mut hits: Vec<(Distance, PointId)> = Vec::new();

        for qi in 0..num_queries {
            let q = &q_coords[qi * self.dim..(qi + 1) * self.dim];
            hits.clear();
            stack.clear();
            let root_cd = self.dist_to_query(self.nodes[0].center, q);
            stack.push((0, root_cd));

            while let Some((nid, cd)) = stack.pop() {
                let node = self.nodes[nid as usize];
                if cd - node.radius > radius {
                    continue;
                }
                if node.is_leaf() {
                    if cd <= radius {
                        hits.push((cd, node.center));
                    }
                    continue;
                }
                // Entire ball enclosed fast path? Still need exact distances for CSR.
                let rd = self.dist_to_query(self.nodes[node.right as usize].center, q);
                if rd - self.nodes[node.right as usize].radius <= radius {
                    stack.push((node.right, rd));
                }
                if cd - self.nodes[node.left as usize].radius <= radius {
                    stack.push((node.left, cd));
                }
            }
            hits.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            for &(d, id) in &hits {
                indices.push(id);
                data.push(d);
            }
            indptr.push(indices.len());
        }
        Ok(CsrGraph {
            indptr,
            indices,
            data,
        })
    }

    /// Counts reference points within closed metric radius `radius` per query row
    /// using whole-ball acceptance without materializing CSR neighbor arrays.
    pub fn count_radius(
        &self,
        queries: ArrayView2<'_, f64>,
        radius: Distance,
    ) -> Result<Vec<usize>, TreeError> {
        if matches!(self.metric, GreedyMetric::Precomputed(_)) {
            return Err(TreeError::UnsupportedMetric(
                "coordinate count_radius is unsupported on precomputed GreedyTree".to_string(),
            ));
        }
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
        let q_coords = collect_rows(queries)?;
        self.metric.validate_points(&q_coords, q_dim)?;
        if num_queries == 0 || self.n_points == 0 {
            return Ok(vec![0; num_queries]);
        }

        let mut counts = Vec::with_capacity(num_queries);
        let mut stack: Vec<(NodeId, Distance)> = Vec::with_capacity(64);
        for qi in 0..num_queries {
            let q = &q_coords[qi * self.dim..(qi + 1) * self.dim];
            let mut cnt = 0usize;
            stack.clear();
            let root_cd = self.dist_to_query(self.nodes[0].center, q);
            stack.push((0, root_cd));
            while let Some((nid, cd)) = stack.pop() {
                let node = self.nodes[nid as usize];
                if cd - node.radius > radius {
                    continue;
                }
                if cd + node.radius <= radius {
                    cnt += (node.points_end - node.points_begin) as usize;
                    continue;
                }
                if node.is_leaf() {
                    if cd <= radius {
                        cnt += 1;
                    }
                    continue;
                }
                let rd = self.dist_to_query(self.nodes[node.right as usize].center, q);
                if rd - self.nodes[node.right as usize].radius <= radius {
                    stack.push((node.right, rd));
                }
                if cd - self.nodes[node.left as usize].radius <= radius {
                    stack.push((node.left, cd));
                }
            }
            counts.push(cnt);
        }
        Ok(counts)
    }

    /// Verifies greedy-permutation monotonicity, predecessor exactness, hereditary centers,
    /// and ball-radius covering invariants across every node.
    pub fn verify_invariants(&self) -> Result<(), TreeError> {
        if self.n_points == 0 {
            return Ok(());
        }
        let n = self.n_points;
        let perm = &self.permutation;
        if perm.order.len() != n || perm.predecessors.len() != n || perm.radii.len() != n {
            return Err(TreeError::InvalidParameter(
                "greedy permutation length mismatch".to_string(),
            ));
        }
        // Check permutation is a bijection and insertion radii are non-increasing.
        let mut seen = vec![false; n];
        for i in 0..n {
            let pid = perm.order[i] as usize;
            if pid >= n || seen[pid] {
                return Err(TreeError::InvalidParameter(
                    "greedy permutation is not a bijection".to_string(),
                ));
            }
            seen[pid] = true;
            if i > 0 {
                let pred = perm.predecessors[i];
                let d_pred = self.dist_ids(perm.order[i], pred);
                if (d_pred - perm.radii[i]).abs() > 1e-10 {
                    return Err(TreeError::InvalidParameter(format!(
                        "predecessor distance mismatch at step {i}: {d_pred} vs {}",
                        perm.radii[i]
                    )));
                }
                if i > 1 && perm.radii[i] > perm.radii[i - 1] + 1e-10 {
                    return Err(TreeError::InvalidParameter(format!(
                        "non-monotone greedy radii at step {i}: {} > {}",
                        perm.radii[i],
                        perm.radii[i - 1]
                    )));
                }
            }
        }
        // Check binary hereditary property and ball covering invariant at every node.
        for (nid, node) in self.nodes.iter().enumerate() {
            if !node.is_leaf() {
                let left = self.nodes[node.left as usize];
                if left.center != node.center {
                    return Err(TreeError::InvalidParameter(format!(
                        "hereditary center mismatch at node {nid}"
                    )));
                }
            }
            for &pid in &self.leaf_order[node.points_begin as usize..node.points_end as usize] {
                let d = self.dist_ids(node.center, pid);
                if d > node.radius + 1e-10 {
                    return Err(TreeError::InvalidParameter(format!(
                        "covering ball violated at node {nid}: d={d} > r={}",
                        node.radius
                    )));
                }
            }
        }
        Ok(())
    }

    /// Exports a read-only structural snapshot for visualization.
    #[must_use]
    pub fn structure(&self) -> GreedyTreeStructure {
        let n_nodes = self.nodes.len();
        let mut left = Vec::with_capacity(n_nodes);
        let mut right = Vec::with_capacity(n_nodes);
        let mut parent = Vec::with_capacity(n_nodes);
        let mut depth = Vec::with_capacity(n_nodes);
        let mut centers = Vec::with_capacity(n_nodes);
        let mut radii = Vec::with_capacity(n_nodes);
        for node in &self.nodes {
            left.push(node.left);
            right.push(node.right);
            parent.push(node.parent);
            depth.push(node.depth);
            centers.push(node.center);
            radii.push(node.radius);
        }
        GreedyTreeStructure {
            n_points: self.n_points,
            dim: self.dim,
            n_nodes,
            height: self.height,
            left,
            right,
            parent,
            depth,
            centers,
            radii,
            permutation: self.permutation.order.clone(),
            predecessors: self.permutation.predecessors.clone(),
            insertion_radii: self.permutation.radii.clone(),
            points: self.coords.clone(),
        }
    }
}

impl MetricTree for GreedyTree {
    fn root(&self) -> NodeId {
        if self.nodes.is_empty() { NULL_NODE } else { 0 }
    }

    fn parent(&self, node: NodeId) -> NodeId {
        self.nodes[node as usize].parent
    }

    fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    fn num_points(&self) -> usize {
        self.n_points
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn is_leaf(&self, node: NodeId) -> bool {
        self.nodes[node as usize].is_leaf()
    }

    fn children(&self, node: NodeId, out: &mut Vec<NodeId>) {
        out.clear();
        let n = self.nodes[node as usize];
        if !n.is_leaf() {
            out.push(n.left);
            out.push(n.right);
        }
    }

    fn point_slice(&self, node: NodeId) -> &[PointId] {
        let n = self.nodes[node as usize];
        &self.leaf_order[n.points_begin as usize..n.points_end as usize]
    }

    fn furthest_descendant_dist(&self, node: NodeId) -> Distance {
        self.nodes[node as usize].radius
    }

    fn point_distance(&self, self_pt: PointId, other: &Self, other_pt: PointId) -> Distance {
        if std::ptr::eq(self, other) {
            return self.dist_ids(self_pt, other_pt);
        }
        match (&self.metric, &other.metric) {
            (GreedyMetric::Precomputed(p), _) => p.distance_ids(self_pt, other_pt),
            _ => {
                let d = self.dim;
                let a = &self.coords[self_pt as usize * d..(self_pt as usize + 1) * d];
                let b = &other.coords[other_pt as usize * d..(other_pt as usize + 1) * d];
                self.metric.coord_distance(a, b)
            }
        }
    }

    fn min_distance(&self, self_node: NodeId, other: &Self, other_node: NodeId) -> Distance {
        let qn = self.nodes[self_node as usize];
        let rn = other.nodes[other_node as usize];
        let cd = self.point_distance(qn.center, other, rn.center);
        (cd - qn.radius - rn.radius).max(0.0)
    }

    fn max_distance(&self, self_node: NodeId, other: &Self, other_node: NodeId) -> Distance {
        let qn = self.nodes[self_node as usize];
        let rn = other.nodes[other_node as usize];
        self.point_distance(qn.center, other, rn.center) + qn.radius + rn.radius
    }

    fn min_distance_point(&self, node: NodeId, point: &[f64]) -> Distance {
        let n = self.nodes[node as usize];
        (self.dist_to_query(n.center, point) - n.radius).max(0.0)
    }
}

/// Computes an exact greedy permutation (Gonzalez / farthest-point traversal) over coordinates.
pub fn compute_greedy_permutation(
    points: ArrayView2<'_, f64>,
    metric: GreedyMetric,
    start: usize,
) -> Result<GreedyPermutation, TreeError> {
    let tree = GreedyTree::build(points, metric, start)?;
    Ok(tree.permutation)
}

// ---------------------------------------------------------------------------
// Internal exact cell-splitting builder using the partial GreedyTree for O(n log Delta)
// ---------------------------------------------------------------------------

struct Cell {
    center: PointId,
    /// `(point_id, dist_to_center)` for all points currently owned by this cell.
    members: Vec<(PointId, Distance)>,
    radius: Distance,
    furthest_idx: usize,
    version: u32,
}

impl Cell {
    fn refresh(&mut self) {
        self.radius = -1.0;
        self.furthest_idx = 0;
        for (idx, &(pid, d)) in self.members.iter().enumerate() {
            let better =
                d > self.radius || (d == self.radius && pid < self.members[self.furthest_idx].0);
            if better {
                self.radius = d;
                self.furthest_idx = idx;
            }
        }
        if self.members.is_empty() {
            self.radius = -1.0;
        }
    }
}

#[derive(Clone, Copy)]
struct HeapCell {
    radius: Distance,
    furthest_pt: PointId,
    cell_id: usize,
    version: u32,
}

impl PartialEq for HeapCell {
    fn eq(&self, other: &Self) -> bool {
        self.radius.to_bits() == other.radius.to_bits()
            && self.furthest_pt == other.furthest_pt
            && self.cell_id == other.cell_id
    }
}
impl Eq for HeapCell {}
impl PartialOrd for HeapCell {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapCell {
    fn cmp(&self, other: &Self) -> Ordering {
        self.radius
            .total_cmp(&other.radius)
            .then_with(|| other.furthest_pt.cmp(&self.furthest_pt))
            .then_with(|| other.cell_id.cmp(&self.cell_id))
    }
}

fn build_permutation_and_topology<F>(
    n: usize,
    start: usize,
    dist: &F,
) -> (GreedyPermutation, Vec<GreedyNode>)
where
    F: Fn(PointId, PointId) -> Distance,
{
    let p0 = start as PointId;
    let mut order = Vec::with_capacity(n);
    let mut predecessors = Vec::with_capacity(n);
    let mut radii = Vec::with_capacity(n);
    order.push(p0);
    predecessors.push(u32::MAX);
    radii.push(f64::INFINITY);

    let mut nodes = Vec::with_capacity(2 * n - 1);
    nodes.push(GreedyNode {
        center: p0,
        radius: 0.0,
        left: NULL_NODE,
        right: NULL_NODE,
        parent: NULL_NODE,
        points_begin: 0,
        points_end: 0,
        depth: 0,
    });
    // `center_rad[v]` upper-bounds max distance from `nodes[v].center` to any active cell center in `v`.
    let mut center_rad = Vec::with_capacity(2 * n - 1);
    center_rad.push(0.0_f64);
    let mut cell_of_leaf = Vec::with_capacity(2 * n - 1);
    cell_of_leaf.push(0usize);

    if n == 1 {
        return (
            GreedyPermutation {
                order,
                predecessors,
                radii,
            },
            nodes,
        );
    }

    let mut leaf_of_cell = Vec::with_capacity(n);
    leaf_of_cell.push(0 as NodeId);

    let mut init_members = Vec::with_capacity(n - 1);
    for pid in 0..n as PointId {
        if pid != p0 {
            init_members.push((pid, dist(p0, pid)));
        }
    }
    let mut c0 = Cell {
        center: p0,
        members: init_members,
        radius: -1.0,
        furthest_idx: 0,
        version: 0,
    };
    c0.refresh();

    let mut cells = Vec::with_capacity(n);
    let mut heap = BinaryHeap::with_capacity(n * 2);
    heap.push(HeapCell {
        radius: c0.radius,
        furthest_pt: c0.members[c0.furthest_idx].0,
        cell_id: 0,
        version: 0,
    });
    cells.push(c0);

    let mut cand_cells: Vec<usize> = Vec::new();
    let mut dfs_stack: Vec<(NodeId, Distance)> = Vec::with_capacity(64);

    while order.len() < n {
        let Some(top) = heap.pop() else {
            break;
        };
        if cells[top.cell_id].version != top.version || cells[top.cell_id].members.is_empty() {
            continue;
        }
        let parent_cell = top.cell_id;
        let pred_pt = cells[parent_cell].center;
        let f_idx = cells[parent_cell].furthest_idx;
        let (new_pt, ins_rad) = cells[parent_cell].members.swap_remove(f_idx);

        order.push(new_pt);
        predecessors.push(pred_pt);
        radii.push(ins_rad);

        // Split the leaf corresponding to `parent_cell` in the binary GreedyTree.
        let parent_leaf = leaf_of_cell[parent_cell];
        let new_cell_id = cells.len();
        let left_id = nodes.len() as NodeId;
        let right_id = left_id + 1;
        let p_depth = nodes[parent_leaf as usize].depth;
        nodes[parent_leaf as usize].left = left_id;
        nodes[parent_leaf as usize].right = right_id;

        nodes.push(GreedyNode {
            center: pred_pt,
            radius: 0.0,
            left: NULL_NODE,
            right: NULL_NODE,
            parent: parent_leaf,
            points_begin: 0,
            points_end: 0,
            depth: p_depth + 1,
        });
        nodes.push(GreedyNode {
            center: new_pt,
            radius: 0.0,
            left: NULL_NODE,
            right: NULL_NODE,
            parent: parent_leaf,
            points_begin: 0,
            points_end: 0,
            depth: p_depth + 1,
        });
        center_rad.push(0.0);
        center_rad.push(0.0);
        cell_of_leaf.push(parent_cell);
        cell_of_leaf.push(new_cell_id);
        leaf_of_cell[parent_cell] = left_id;
        leaf_of_cell.push(right_id);

        // Update ancestor `center_rad` upper bounds along root path.
        let mut anc = parent_leaf;
        while anc != NULL_NODE {
            let d_anc = dist(nodes[anc as usize].center, new_pt);
            if d_anc > center_rad[anc as usize] {
                center_rad[anc as usize] = d_anc;
            }
            anc = nodes[anc as usize].parent;
        }

        // Fast path when remaining distances are all zero (coincident duplicates).
        if ins_rad == 0.0 {
            cells[parent_cell].refresh();
            cells[parent_cell].version += 1;
            if !cells[parent_cell].members.is_empty() {
                heap.push(HeapCell {
                    radius: cells[parent_cell].radius,
                    furthest_pt: cells[parent_cell].members[cells[parent_cell].furthest_idx].0,
                    cell_id: parent_cell,
                    version: cells[parent_cell].version,
                });
            }
            cells.push(Cell {
                center: new_pt,
                members: Vec::new(),
                radius: -1.0,
                furthest_idx: 0,
                version: 0,
            });
            continue;
        }

        // Refresh `parent_cell` before scanning candidate cells within `2 * ins_rad`.
        cells[parent_cell].refresh();
        let search_rad = 2.0 * ins_rad;
        cand_cells.clear();
        dfs_stack.clear();
        let root_d = dist(nodes[0].center, new_pt);
        dfs_stack.push((0, root_d));
        while let Some((nid, cd)) = dfs_stack.pop() {
            if cd - center_rad[nid as usize] > search_rad {
                continue;
            }
            let node = nodes[nid as usize];
            if node.is_leaf() {
                let cid = cell_of_leaf[nid as usize];
                if cid != new_cell_id && !cells[cid].members.is_empty() {
                    // Exact cell-level triangle-inequality filter: only scan if `d(c_B, p_i) <= 2 * rad(B)`.
                    if cid == parent_cell || cd <= 2.0 * cells[cid].radius + 1e-12 {
                        cand_cells.push(cid);
                    }
                }
                continue;
            }
            let rd = dist(nodes[node.right as usize].center, new_pt);
            if rd - center_rad[node.right as usize] <= search_rad {
                dfs_stack.push((node.right, rd));
            }
            if cd - center_rad[node.left as usize] <= search_rad {
                dfs_stack.push((node.left, cd));
            }
        }

        let mut new_members = Vec::new();
        let mut parent_touched = false;
        for &cid in &cand_cells {
            let mut moved = false;
            let mut k = 0usize;
            while k < cells[cid].members.len() {
                let (pt, cur_d) = cells[cid].members[k];
                let d_new = dist(new_pt, pt);
                if d_new < cur_d {
                    cells[cid].members.swap_remove(k);
                    new_members.push((pt, d_new));
                    moved = true;
                } else {
                    k += 1;
                }
            }
            if moved || cid == parent_cell {
                if cid == parent_cell {
                    parent_touched = true;
                }
                cells[cid].refresh();
                cells[cid].version += 1;
                if !cells[cid].members.is_empty() {
                    heap.push(HeapCell {
                        radius: cells[cid].radius,
                        furthest_pt: cells[cid].members[cells[cid].furthest_idx].0,
                        cell_id: cid,
                        version: cells[cid].version,
                    });
                }
            }
        }
        if !parent_touched {
            cells[parent_cell].version += 1;
            if !cells[parent_cell].members.is_empty() {
                heap.push(HeapCell {
                    radius: cells[parent_cell].radius,
                    furthest_pt: cells[parent_cell].members[cells[parent_cell].furthest_idx].0,
                    cell_id: parent_cell,
                    version: cells[parent_cell].version,
                });
            }
        }

        let mut new_cell = Cell {
            center: new_pt,
            members: new_members,
            radius: -1.0,
            furthest_idx: 0,
            version: 0,
        };
        new_cell.refresh();
        if !new_cell.members.is_empty() {
            heap.push(HeapCell {
                radius: new_cell.radius,
                furthest_pt: new_cell.members[new_cell.furthest_idx].0,
                cell_id: new_cell_id,
                version: 0,
            });
        }
        cells.push(new_cell);
    }

    (
        GreedyPermutation {
            order,
            predecessors,
            radii,
        },
        nodes,
    )
}

fn finalize_tree_slices_and_radii<F>(
    nodes: &mut [GreedyNode],
    n_points: usize,
    dist: &F,
) -> (Vec<PointId>, u32)
where
    F: Fn(PointId, PointId) -> Distance,
{
    let mut leaf_order = Vec::with_capacity(n_points);
    let mut postorder = Vec::with_capacity(nodes.len());
    let mut max_depth = 0u32;

    let mut stack = vec![(0u32, false)];
    while let Some((nid, expanded)) = stack.pop() {
        let node = nodes[nid as usize];
        if expanded {
            postorder.push(nid);
            continue;
        }
        max_depth = max_depth.max(node.depth);
        if node.is_leaf() {
            let pos = leaf_order.len() as u32;
            leaf_order.push(node.center);
            nodes[nid as usize].points_begin = pos;
            nodes[nid as usize].points_end = pos + 1;
            nodes[nid as usize].radius = 0.0;
            continue;
        }
        stack.push((nid, true));
        stack.push((node.right, false));
        stack.push((node.left, false));
    }

    for nid in postorder {
        let left = nodes[nid as usize].left;
        let right = nodes[nid as usize].right;
        let begin = nodes[left as usize].points_begin;
        let end = nodes[right as usize].points_end;
        let center = nodes[nid as usize].center;
        // Exact tight covering ball radius over all leaves in this subtree.
        let mut rad = nodes[left as usize].radius;
        for &pid in &leaf_order[nodes[right as usize].points_begin as usize..end as usize] {
            rad = rad.max(dist(center, pid));
        }
        nodes[nid as usize].points_begin = begin;
        nodes[nid as usize].points_end = end;
        nodes[nid as usize].radius = rad;
    }
    (leaf_order, max_depth)
}

fn collect_rows(points: ArrayView2<'_, f64>) -> Result<Vec<f64>, TreeError> {
    let mut flat = Vec::with_capacity(points.len());
    if let Some(slice) = points.as_slice() {
        ensure_all_finite(slice, "points")?;
        flat.extend_from_slice(slice);
    } else {
        for row in points.rows() {
            for &v in row {
                if !v.is_finite() {
                    return Err(TreeError::NonFiniteValue(
                        "input coordinates contain NaN or infinity".to_string(),
                    ));
                }
                flat.push(v);
            }
        }
    }
    Ok(flat)
}

#[derive(Clone, Copy)]
struct MaxNeighbor {
    dist: Distance,
    id: PointId,
}
impl PartialEq for MaxNeighbor {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits() && self.id == other.id
    }
}
impl Eq for MaxNeighbor {}
impl PartialOrd for MaxNeighbor {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MaxNeighbor {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.id.cmp(&other.id))
    }
}

fn push_knn(heap: &mut BinaryHeap<MaxNeighbor>, k: usize, dist: Distance, id: PointId) {
    let cand = MaxNeighbor { dist, id };
    if heap.len() < k {
        heap.push(cand);
    } else if let Some(&worst) = heap.peek()
        && cand < worst
    {
        heap.pop();
        heap.push(cand);
    }
}

#[derive(Clone, Copy)]
struct MinNodeEntry {
    lb: Distance,
    center_dist: Distance,
    node: NodeId,
}
impl PartialEq for MinNodeEntry {
    fn eq(&self, other: &Self) -> bool {
        self.lb.to_bits() == other.lb.to_bits() && self.node == other.node
    }
}
impl Eq for MinNodeEntry {}
impl PartialOrd for MinNodeEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MinNodeEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .lb
            .total_cmp(&self.lb)
            .then_with(|| other.node.cmp(&self.node))
    }
}
