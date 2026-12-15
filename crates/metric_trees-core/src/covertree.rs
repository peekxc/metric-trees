//! Simplified Nearest-Ancestor Cover Tree for arbitrary metric spaces.
//!
//! Implements an arena-backed cover tree (Izbicki & Shelton 2015, refining
//! Beygelzimer–Kakade–Langford 2006) over any metric satisfying the triangle inequality
//! (Euclidean, $L_1$, $L_\infty$, Minkowski $L_p$, angular/cosine, and precomputed finite
//! metric matrices), with cached exact `max_dist`, dynamic `insert`/`remove`, $O(n)$ flat
//! arena compaction, and full [`MetricTree`] integration for dual-tree queries and EMST.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use ndarray::ArrayView2;

use crate::inspect::CoverTreeStructure;
use crate::metrics::{Angular, Chebyshev, Euclidean, Manhattan, Metric, Minkowski, Precomputed};
use crate::tree::MetricTree;
use crate::types::{
    CsrGraph, Distance, KnnResult, NULL_NODE, NodeId, PointId, TreeError, ensure_all_finite,
    ensure_u32_capacity,
};

/// Metric specification supported by [`CoverTree`].
#[derive(Debug, Clone, PartialEq)]
pub enum CoverMetric {
    /// Euclidean ($L_2$) metric.
    Euclidean,
    /// Manhattan ($L_1$) metric.
    Manhattan,
    /// Chebyshev ($L_\infty$) metric.
    Chebyshev,
    /// Minkowski ($L_p$) metric with $p \ge 1$.
    Minkowski(Minkowski),
    /// Angular (cosine) metric $d_\angle(x, y) = \arccos(\langle \hat{x}, \hat{y}\rangle)$.
    Cosine,
    /// Arbitrary finite metric space supplied as a symmetric distance matrix.
    Precomputed(Precomputed),
}

impl CoverMetric {
    /// Parses a coordinate-space metric name and optional Minkowski exponent `p`.
    pub fn from_spec(name: &str, p: Option<f64>) -> Result<Self, TreeError> {
        match name {
            "euclidean" | "l2" => Ok(Self::Euclidean),
            "manhattan" | "cityblock" | "l1" => Ok(Self::Manhattan),
            "chebyshev" | "linf" | "max" => Ok(Self::Chebyshev),
            "cosine" | "angular" => Ok(Self::Cosine),
            "minkowski" | "lp" => {
                let order = p.unwrap_or(2.0);
                if order == f64::INFINITY {
                    Ok(Self::Chebyshev)
                } else if order == 1.0 {
                    Ok(Self::Manhattan)
                } else if order == 2.0 {
                    Ok(Self::Euclidean)
                } else {
                    Ok(Self::Minkowski(Minkowski::new(order)?))
                }
            }
            other => Err(TreeError::UnsupportedMetric(format!(
                "unsupported CoverTree metric '{other}'"
            ))),
        }
    }

    /// Returns the canonical human-readable name of this metric.
    #[must_use]
    pub fn name(&self) -> String {
        match self {
            Self::Euclidean => Euclidean.name(),
            Self::Manhattan => Manhattan.name(),
            Self::Chebyshev => Chebyshev.name(),
            Self::Minkowski(m) => m.name(),
            Self::Cosine => Angular.name(),
            Self::Precomputed(_) => "precomputed".to_string(),
        }
    }

    #[inline]
    fn coord_distance(&self, a: &[f64], b: &[f64]) -> Distance {
        match self {
            Self::Euclidean => Euclidean.distance(a, b),
            Self::Manhattan => Manhattan.distance(a, b),
            Self::Chebyshev => Chebyshev.distance(a, b),
            Self::Minkowski(m) => m.distance(a, b),
            Self::Cosine => Angular.distance(a, b),
            Self::Precomputed(_) => 0.0,
        }
    }
}

/// Logical cover-tree node used for bulk build, dynamic updates, and invariant verification.
#[derive(Debug, Clone)]
struct LogicalNode {
    point_id: PointId,
    level: i32,
    parent: NodeId,
    children: Vec<NodeId>,
    duplicates: Vec<PointId>,
    max_dist: Distance,
}

/// Compact arena node exposed through [`MetricTree`] for zero-pointer-chasing dual-tree passes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoverNode {
    /// Representative caller point ID for this node.
    pub point_id: PointId,
    /// Scale level $i$ (`i32::MIN` for explicit self-leaves).
    pub level: i32,
    /// Parent arena node ID (`NULL_NODE` for the root).
    pub parent: NodeId,
    /// Cached exact furthest descendant distance from `point_id`.
    pub max_dist: Distance,
    /// Start index into the flat `children_arena` slice.
    pub children_begin: u32,
    /// Exclusive end index into the flat `children_arena` slice.
    pub children_end: u32,
    /// Start index into the DFS-preorder `order` slice.
    pub points_begin: u32,
    /// Exclusive end index into the DFS-preorder `order` slice.
    pub points_end: u32,
}

impl CoverNode {
    /// Returns `true` when this arena node is a leaf.
    #[inline]
    #[must_use]
    pub fn is_leaf(&self) -> bool {
        self.children_begin == self.children_end
    }
}

/// Simplified Nearest-Ancestor Cover Tree over any metric space.
///
/// Maintains a logical cover hierarchy supporting dynamic `insert`/`remove` and an $O(n)$
/// compacted flat arena implementing [`MetricTree`] for fast dual-tree queries and EMST.
#[derive(Debug, Clone)]
pub struct CoverTree {
    metric: CoverMetric,
    base: f64,
    inv_ln_base: f64,
    n_points: usize,
    dim: usize,
    /// Flat row-major `(n_points, dim)` coordinates in caller order (empty for `Precomputed`).
    coords: Vec<f64>,
    /// Logical cover-tree nodes (root at index 0 when non-empty).
    logical: Vec<LogicalNode>,
    /// Compacted flat arena nodes for [`MetricTree`] traversals.
    arena: Vec<CoverNode>,
    /// Flat child-index storage referenced by `CoverNode::children_begin..children_end`.
    children_arena: Vec<NodeId>,
    /// Contiguous DFS-preorder caller point IDs referenced by `CoverNode::points_begin..points_end`.
    order: Vec<PointId>,
}

impl CoverTree {
    /// Bulk-constructs a Cover Tree from a 2D coordinate view `(n_points, dim)` under `metric`.
    pub fn build(
        points: ArrayView2<'_, f64>,
        metric: CoverMetric,
        base: f64,
    ) -> Result<Self, TreeError> {
        validate_base(base)?;
        if matches!(metric, CoverMetric::Precomputed(_)) {
            return Err(TreeError::UnsupportedMetric(
                "use CoverTree::from_precomputed for precomputed distance matrices".to_string(),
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

        let mut tree = Self {
            metric,
            base,
            inv_ln_base: 1.0 / base.ln(),
            n_points,
            dim,
            coords,
            logical: Vec::new(),
            arena: Vec::new(),
            children_arena: Vec::new(),
            order: Vec::new(),
        };
        if n_points > 0 {
            tree.rebuild_bulk();
        }
        Ok(tree)
    }

    /// Bulk-constructs a Cover Tree over an arbitrary finite metric space given by [`Precomputed`].
    pub fn from_precomputed(pre: Precomputed, base: f64) -> Result<Self, TreeError> {
        validate_base(base)?;
        let n_points = pre.len();
        ensure_u32_capacity(n_points)?;
        let mut tree = Self {
            metric: CoverMetric::Precomputed(pre),
            base,
            inv_ln_base: 1.0 / base.ln(),
            n_points,
            dim: 0,
            coords: Vec::new(),
            logical: Vec::new(),
            arena: Vec::new(),
            children_arena: Vec::new(),
            order: Vec::new(),
        };
        if n_points > 0 {
            tree.rebuild_bulk();
        }
        Ok(tree)
    }

    /// Returns the scale base $b > 1$.
    #[inline]
    #[must_use]
    pub fn base(&self) -> f64 {
        self.base
    }

    /// Returns a reference to the tree's metric.
    #[inline]
    #[must_use]
    pub fn metric(&self) -> &CoverMetric {
        &self.metric
    }

    /// Returns the number of logical cover nodes (unique metric locations).
    #[inline]
    #[must_use]
    pub fn num_logical_nodes(&self) -> usize {
        self.logical.len()
    }

    /// Returns the compacted arena nodes slice.
    #[inline]
    #[must_use]
    pub fn arena_nodes(&self) -> &[CoverNode] {
        &self.arena
    }

    /// Evaluates the exact distance between two indexed point IDs in `self`.
    #[inline]
    #[must_use]
    pub fn distance_ids(&self, a: PointId, b: PointId) -> Distance {
        if a == b {
            return 0.0;
        }
        match &self.metric {
            CoverMetric::Precomputed(pre) => pre.distance_ids(a, b),
            _ => self
                .metric
                .coord_distance(self.coord_slice(a), self.coord_slice(b)),
        }
    }

    /// Evaluates the exact distance between indexed point `id` and an external coordinate query.
    #[inline]
    #[must_use]
    pub fn distance_to_point(&self, id: PointId, query: &[f64]) -> Distance {
        self.metric.coord_distance(self.coord_slice(id), query)
    }

    #[inline]
    fn coord_slice(&self, id: PointId) -> &[f64] {
        let start = id as usize * self.dim;
        &self.coords[start..start + self.dim]
    }

    /// Dynamically inserts a new coordinate point, preserving all cover-tree invariants,
    /// and returns its assigned caller [`PointId`].
    pub fn insert(&mut self, point: &[f64]) -> Result<PointId, TreeError> {
        if matches!(self.metric, CoverMetric::Precomputed(_)) {
            return Err(TreeError::UnsupportedMetric(
                "dynamic insert is not supported for Precomputed cover trees".to_string(),
            ));
        }
        if point.len() != self.dim {
            return Err(TreeError::DimensionMismatch {
                expected: self.dim,
                actual: point.len(),
            });
        }
        ensure_all_finite(point, "point")?;
        ensure_u32_capacity(self.n_points + 1)?;

        let new_id = self.n_points as PointId;
        self.coords.extend_from_slice(point);
        self.n_points += 1;

        if self.logical.is_empty() {
            self.logical.push(LogicalNode {
                point_id: new_id,
                level: 0,
                parent: NULL_NODE,
                children: Vec::new(),
                duplicates: Vec::new(),
                max_dist: 0.0,
            });
            self.compact();
            return Ok(new_id);
        }

        let root_dist = self.distance_ids(self.logical[0].point_id, new_id);
        if root_dist == 0.0 {
            self.logical[0].duplicates.push(new_id);
            self.compact();
            return Ok(new_id);
        }
        if root_dist > self.scale(self.logical[0].level) {
            self.logical[0].level = self.ceil_level(root_dist);
        }

        self.insert_point_into_subtree(0, new_id);
        self.recompute_all_max_dists();
        self.compact();
        Ok(new_id)
    }

    /// Dynamically removes point `point_id`, shifting higher caller point IDs down by one
    /// (preserving dense `0..n_points` indexing) and maintaining all cover-tree invariants.
    pub fn remove(&mut self, point_id: PointId) -> Result<(), TreeError> {
        if matches!(self.metric, CoverMetric::Precomputed(_)) {
            return Err(TreeError::UnsupportedMetric(
                "dynamic remove is not supported for Precomputed cover trees".to_string(),
            ));
        }
        let idx = point_id as usize;
        if idx >= self.n_points {
            return Err(TreeError::InvalidParameter(format!(
                "point_id {point_id} out of range for n_points={}",
                self.n_points
            )));
        }

        // Remove coordinates for `point_id` and decrement n_points.
        let start = idx * self.dim;
        self.coords.drain(start..start + self.dim);
        self.n_points -= 1;

        if self.n_points == 0 {
            self.logical.clear();
            self.arena.clear();
            self.children_arena.clear();
            self.order.clear();
            return Ok(());
        }

        // Locate the logical node owning `point_id` (either as representative or duplicate).
        if let Some((owner_idx, dup_pos)) = self.find_duplicate_owner(point_id) {
            self.logical[owner_idx].duplicates.remove(dup_pos);
            self.shift_point_ids_after_removal(point_id);
            self.compact();
            return Ok(());
        }

        // Collect all remaining point IDs in the affected subtree if root, or detach & reinsert.
        let target_node = self
            .logical
            .iter()
            .position(|n| n.point_id == point_id)
            .ok_or_else(|| {
                TreeError::InvariantViolation(format!("point_id {point_id} missing from tree"))
            })?;

        if target_node == 0 {
            // Removing the root: promote a duplicate if present, else rebuild from remaining points.
            if let Some(replacement) = self.logical[0].duplicates.pop() {
                self.logical[0].point_id = replacement;
                self.shift_point_ids_after_removal(point_id);
                self.compact();
                return Ok(());
            }
            self.rebuild_bulk();
            return Ok(());
        }

        if let Some(replacement) = self.logical[target_node].duplicates.pop() {
            self.logical[target_node].point_id = replacement;
            self.shift_point_ids_after_removal(point_id);
            self.compact();
            return Ok(());
        }

        // Extract descendants of `target_node`, detach it from parent, shift IDs, and reinsert.
        let mut orphaned = Vec::new();
        self.collect_subtree_points(target_node as NodeId, &mut orphaned);
        orphaned.retain(|&pid| pid != point_id);

        let parent_id = self.logical[target_node].parent as usize;
        self.logical[parent_id]
            .children
            .retain(|&c| c as usize != target_node);

        // Shift remaining point IDs in surviving nodes and orphaned list.
        self.shift_point_ids_after_removal(point_id);
        for pid in &mut orphaned {
            if *pid > point_id {
                *pid -= 1;
            }
        }
        self.prune_unreachable_logical_nodes();

        for pid in orphaned {
            let root_dist = self.distance_ids(self.logical[0].point_id, pid);
            if root_dist > self.scale(self.logical[0].level) {
                self.logical[0].level = self.ceil_level(root_dist);
            }
            self.insert_point_into_subtree(0, pid);
        }
        self.recompute_all_max_dists();
        self.compact();
        Ok(())
    }

    /// Rebuilds the flat contiguous [`MetricTree`] arena in $O(n)$ DFS preorder.
    pub fn compact(&mut self) {
        self.arena.clear();
        self.children_arena.clear();
        self.order.clear();
        if self.logical.is_empty() {
            return;
        }
        self.arena.reserve(self.logical.len() * 2);
        self.children_arena.reserve(self.logical.len() * 2);
        self.order.reserve(self.n_points);
        let _root = self.compact_subtree(0, NULL_NODE);
    }

    /// Verifies all four cover-tree invariants (nesting, covering, sibling separation,
    /// nearest-ancestor, and exact `max_dist` bounds).
    pub fn verify_invariants(&self) -> Result<(), TreeError> {
        if self.logical.is_empty() {
            return Ok(());
        }
        let tol = 1e-10;
        let geo_factor = self.base / (self.base - 1.0);
        let mut subtree_pts: Vec<Vec<PointId>> = vec![Vec::new(); self.logical.len()];

        // Compute subtree point lists bottom-up via logical postorder.
        let post = self.logical_postorder();
        for &uid in &post {
            let u = &self.logical[uid as usize];
            let mut pts = Vec::new();
            pts.push(u.point_id);
            pts.extend_from_slice(&u.duplicates);
            for &cid in &u.children {
                pts.extend_from_slice(&subtree_pts[cid as usize]);
            }
            subtree_pts[uid as usize] = pts;
        }

        for (uid, u) in self.logical.iter().enumerate() {
            let cover_r = self.scale(u.level);
            // 1. Nesting & Covering for every proper child.
            for &cid in &u.children {
                let c = &self.logical[cid as usize];
                if c.level >= u.level {
                    return Err(TreeError::InvariantViolation(format!(
                        "nesting violated: child {cid} level {} >= parent {uid} level {}",
                        c.level, u.level
                    )));
                }
                let d_pc = self.distance_ids(u.point_id, c.point_id);
                if d_pc > cover_r * (1.0 + tol) + tol {
                    return Err(TreeError::InvariantViolation(format!(
                        "covering violated: d({uid}, {cid}) = {d_pc} > b^{} = {cover_r}",
                        u.level
                    )));
                }
            }

            // 2. Sibling Separation at matching scale levels.
            for i in 0..u.children.len() {
                let ci = &self.logical[u.children[i] as usize];
                for j in (i + 1)..u.children.len() {
                    let cj = &self.logical[u.children[j] as usize];
                    if ci.level == cj.level {
                        let sep = self.scale(ci.level);
                        let d_ij = self.distance_ids(ci.point_id, cj.point_id);
                        if d_ij + tol < sep * (1.0 - tol) {
                            return Err(TreeError::InvariantViolation(format!(
                                "separation violated: siblings ({}, {}) at level {} have d={d_ij} < {sep}",
                                u.children[i], u.children[j], ci.level
                            )));
                        }
                    }
                }
            }

            // 3. Nearest-Ancestor among same-scale siblings.
            for &cid in &u.children {
                let c = &self.logical[cid as usize];
                for &q in &subtree_pts[cid as usize] {
                    let d_cq = self.distance_ids(c.point_id, q);
                    for &sid in &u.children {
                        if sid == cid {
                            continue;
                        }
                        let s = &self.logical[sid as usize];
                        if s.level == c.level {
                            let d_sq = self.distance_ids(s.point_id, q);
                            if d_cq > d_sq + 1e-9 {
                                return Err(TreeError::InvariantViolation(format!(
                                    "nearest-ancestor violated: point {q} in child {cid} (d={d_cq}) closer to sibling {sid} (d={d_sq})"
                                )));
                            }
                        }
                    }
                }
            }

            // 4. Exact `max_dist` soundness and geometric upper bound.
            let mut exact_max = 0.0_f64;
            for &q in &subtree_pts[uid] {
                exact_max = exact_max.max(self.distance_ids(u.point_id, q));
            }
            if u.max_dist + tol < exact_max {
                return Err(TreeError::InvariantViolation(format!(
                    "max_dist underestimates subtree at node {uid}: {} < {exact_max}",
                    u.max_dist
                )));
            }
            let geo_bound = geo_factor * cover_r;
            if u.max_dist > geo_bound * (1.0 + 1e-6) + 1e-9 {
                return Err(TreeError::InvariantViolation(format!(
                    "max_dist exceeds geometric bound at node {uid}: {} > {geo_bound}",
                    u.max_dist
                )));
            }
        }
        Ok(())
    }

    /// Computes exact $k$ nearest neighbors for coordinate `queries` of shape `(m, dim)`.
    pub fn query_knn(
        &self,
        queries: ArrayView2<'_, f64>,
        k: usize,
    ) -> Result<KnnResult, TreeError> {
        if matches!(self.metric, CoverMetric::Precomputed(_)) {
            return Err(TreeError::UnsupportedMetric(
                "coordinate query_knn is not available for Precomputed trees; use dual_knn"
                    .to_string(),
            ));
        }
        let (num_queries, q_dim) = queries.dim();
        if q_dim != self.dim {
            return Err(TreeError::DimensionMismatch {
                expected: self.dim,
                actual: q_dim,
            });
        }
        let q_coords = collect_rows(queries)?;
        let k_eff = k.min(self.n_points);
        if num_queries == 0 || k_eff == 0 {
            return Ok(KnnResult::empty(num_queries, k_eff));
        }

        let mut indices = Vec::with_capacity(num_queries * k_eff);
        let mut distances = Vec::with_capacity(num_queries * k_eff);
        let mut best: BinaryHeap<MaxNeighbor> = BinaryHeap::with_capacity(k_eff + 1);
        let mut pq: BinaryHeap<MinNodeCand> = BinaryHeap::with_capacity(64);
        let mut row = Vec::with_capacity(k_eff);

        for qi in 0..num_queries {
            let q = &q_coords[qi * self.dim..(qi + 1) * self.dim];
            self.knn_single(q, k_eff, &mut best, &mut pq);
            row.clear();
            while let Some(item) = best.pop() {
                row.push(item);
            }
            for item in row.iter().rev() {
                indices.push(item.id);
                distances.push(item.dist);
            }
        }

        Ok(KnnResult {
            num_queries,
            k: k_eff,
            indices,
            distances,
        })
    }

    /// Computes all neighbors within closed radius `radius` ($d(q, x) \le r$) for coordinate queries.
    pub fn query_radius(
        &self,
        queries: ArrayView2<'_, f64>,
        radius: Distance,
    ) -> Result<CsrGraph, TreeError> {
        if matches!(self.metric, CoverMetric::Precomputed(_)) {
            return Err(TreeError::UnsupportedMetric(
                "coordinate query_radius is not available for Precomputed trees; use dual_radius"
                    .to_string(),
            ));
        }
        let (num_queries, q_dim) = queries.dim();
        if q_dim != self.dim {
            return Err(TreeError::DimensionMismatch {
                expected: self.dim,
                actual: q_dim,
            });
        }
        if radius.is_nan() || radius < 0.0 {
            return Err(TreeError::InvalidParameter(format!(
                "radius must be non-negative and non-NaN, got {radius}"
            )));
        }
        let q_coords = collect_rows(queries)?;
        if num_queries == 0 || self.n_points == 0 {
            return Ok(CsrGraph::empty(num_queries));
        }

        let mut indptr = Vec::with_capacity(num_queries + 1);
        indptr.push(0);
        let mut indices = Vec::new();
        let mut data = Vec::new();
        let mut stack = Vec::with_capacity(64);
        let mut hits = Vec::new();

        for qi in 0..num_queries {
            let q = &q_coords[qi * self.dim..(qi + 1) * self.dim];
            hits.clear();
            self.radius_single(q, radius, &mut stack, &mut hits);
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

    /// Exports a read-only structural snapshot of the logical cover hierarchy for visualization.
    #[must_use]
    pub fn structure(&self) -> CoverTreeStructure {
        let n_nodes = self.logical.len();
        let mut point_ids = Vec::with_capacity(n_nodes);
        let mut parent = Vec::with_capacity(n_nodes);
        let mut level = Vec::with_capacity(n_nodes);
        let mut max_dist = Vec::with_capacity(n_nodes);
        let mut counts = vec![0u32; n_nodes];

        for u in &self.logical {
            point_ids.push(u.point_id);
            parent.push(u.parent);
            level.push(u.level);
            max_dist.push(u.max_dist);
        }
        let post = self.logical_postorder();
        for &uid in &post {
            let u = &self.logical[uid as usize];
            let mut cnt = 1u32 + u.duplicates.len() as u32;
            for &cid in &u.children {
                cnt += counts[cid as usize];
            }
            counts[uid as usize] = cnt;
        }

        CoverTreeStructure {
            n_points: self.n_points,
            dim: self.dim,
            n_nodes,
            base: self.base,
            point_ids,
            parent,
            level,
            max_dist,
            counts,
            points: self.coords.clone(),
        }
    }

    #[inline]
    fn scale(&self, level: i32) -> Distance {
        self.base.powi(level)
    }

    #[inline]
    fn ceil_level(&self, dist: Distance) -> i32 {
        if dist <= 0.0 {
            return 0;
        }
        let mut lvl = (dist.ln() * self.inv_ln_base).ceil() as i32;
        while self.scale(lvl) < dist {
            lvl += 1;
        }
        lvl
    }

    #[inline]
    fn strict_below_level(&self, dist: Distance, upper_exclusive: i32) -> i32 {
        let mut lvl = ((dist.ln() * self.inv_ln_base).ceil() as i32 - 1).min(upper_exclusive - 1);
        while self.scale(lvl) >= dist {
            lvl -= 1;
        }
        lvl
    }

    /// Top-down batch nearest-ancestor cover tree construction (exact 4-invariant build).
    fn rebuild_bulk(&mut self) {
        self.logical.clear();
        if self.n_points == 0 {
            self.compact();
            return;
        }
        let mut candidates: Vec<PointId> = (1..self.n_points as PointId).collect();
        let mut max_d = 0.0_f64;
        for &pid in &candidates {
            max_d = max_d.max(self.distance_ids(0, pid));
        }
        let root_level = if max_d > 0.0 {
            self.ceil_level(max_d)
        } else {
            0
        };
        self.logical.push(LogicalNode {
            point_id: 0,
            level: root_level,
            parent: NULL_NODE,
            children: Vec::new(),
            duplicates: Vec::new(),
            max_dist: 0.0,
        });
        self.build_subtree_batch(0, root_level, &mut candidates);
        self.recompute_all_max_dists();
        self.compact();
    }

    fn build_subtree_batch(
        &mut self,
        node_id: NodeId,
        mut cur_level: i32,
        candidates: &mut Vec<PointId>,
    ) {
        let center_pid = self.logical[node_id as usize].point_id;

        loop {
            // Separate exact zero-distance duplicates and find farthest remaining candidate.
            let mut max_d = 0.0_f64;
            let mut remaining = Vec::with_capacity(candidates.len());
            for &pid in candidates.iter() {
                let d = self.distance_ids(center_pid, pid);
                if d == 0.0 {
                    self.logical[node_id as usize].duplicates.push(pid);
                } else {
                    max_d = max_d.max(d);
                    remaining.push((d, pid));
                }
            }
            if remaining.is_empty() {
                return;
            }

            // Compress directly to the highest scale j < cur_level with b^j < max_d.
            let child_level = self.strict_below_level(max_d, cur_level);
            let sep = self.scale(child_level);

            // Order by descending distance from center (farthest-first Gonzalez net).
            remaining.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

            let mut landmark_pids: Vec<PointId> = vec![center_pid];
            let mut landmark_nodes: Vec<NodeId> = vec![node_id];
            let mut non_landmarks: Vec<PointId> = Vec::new();

            for &(_, pid) in &remaining {
                let mut is_far = true;
                for &lpid in &landmark_pids {
                    if self.distance_ids(lpid, pid) <= sep {
                        is_far = false;
                        break;
                    }
                }
                if is_far {
                    let cid = self.logical.len() as NodeId;
                    self.logical.push(LogicalNode {
                        point_id: pid,
                        level: child_level,
                        parent: node_id,
                        children: Vec::new(),
                        duplicates: Vec::new(),
                        max_dist: 0.0,
                    });
                    self.logical[node_id as usize].children.push(cid);
                    landmark_pids.push(pid);
                    landmark_nodes.push(cid);
                } else {
                    non_landmarks.push(pid);
                }
            }

            // Nearest-ancestor assignment of every non-landmark to its closest landmark in {p, c_1..c_m}.
            let mut buckets: Vec<Vec<PointId>> = vec![Vec::new(); landmark_pids.len()];
            for pid in non_landmarks {
                let mut best_k = 0usize;
                let mut best_d = self.distance_ids(landmark_pids[0], pid);
                for (k, &lpid) in landmark_pids.iter().enumerate().skip(1) {
                    let d = self.distance_ids(lpid, pid);
                    if d < best_d {
                        best_d = d;
                        best_k = k;
                    }
                }
                buckets[best_k].push(pid);
            }

            // Recurse on each newly created child landmark.
            for k in 1..landmark_nodes.len() {
                if !buckets[k].is_empty() {
                    self.build_subtree_batch(landmark_nodes[k], child_level, &mut buckets[k]);
                }
            }

            // Points closest to `node_id` continue at scale `child_level`.
            *candidates = std::mem::take(&mut buckets[0]);
            cur_level = child_level;
            if candidates.is_empty() {
                return;
            }
        }
    }

    fn insert_point_into_subtree(&mut self, node_id: NodeId, new_pid: PointId) {
        let mut cur = node_id;
        loop {
            let center_pid = self.logical[cur as usize].point_id;
            let d_center = self.distance_ids(center_pid, new_pid);
            if d_center == 0.0 {
                self.logical[cur as usize].duplicates.push(new_pid);
                return;
            }

            // Find the nearest child that covers `new_pid` at its scale.
            let children_snapshot = self.logical[cur as usize].children.clone();
            let mut best_child: Option<(Distance, NodeId)> = None;
            for &cid in &children_snapshot {
                let c = &self.logical[cid as usize];
                let d_c = self.distance_ids(c.point_id, new_pid);
                if d_c == 0.0 {
                    self.logical[cid as usize].duplicates.push(new_pid);
                    return;
                }
                if d_c <= self.scale(c.level) {
                    let is_better = best_child.is_none_or(|(bd, _)| d_c < bd);
                    if is_better {
                        best_child = Some((d_c, cid));
                    }
                }
            }

            if let Some((d_best, best_cid)) = best_child
                && d_best < d_center
            {
                cur = best_cid;
                continue;
            }

            // Choose the highest child level j < cur.level where new_pid is strictly separated
            // from cur and from all existing children at level j.
            let cur_level = self.logical[cur as usize].level;
            let mut min_sep_dist = d_center;
            for &cid in &children_snapshot {
                let c_pid = self.logical[cid as usize].point_id;
                let d_c = self.distance_ids(c_pid, new_pid);
                min_sep_dist = min_sep_dist.min(d_c);
            }
            let new_level = self.strict_below_level(min_sep_dist, cur_level);
            let new_nid = self.logical.len() as NodeId;
            self.logical.push(LogicalNode {
                point_id: new_pid,
                level: new_level,
                parent: cur,
                children: Vec::new(),
                duplicates: Vec::new(),
                max_dist: 0.0,
            });
            self.logical[cur as usize].children.push(new_nid);

            // Rebalance any same-level siblings whose descendants are strictly closer to `new_pid`.
            self.rebalance_same_level_siblings(cur, new_nid, new_level);
            return;
        }
    }

    fn rebalance_same_level_siblings(&mut self, parent: NodeId, new_nid: NodeId, level: i32) {
        let new_pid = self.logical[new_nid as usize].point_id;
        let siblings: Vec<NodeId> = self.logical[parent as usize]
            .children
            .iter()
            .copied()
            .filter(|&cid| cid != new_nid && self.logical[cid as usize].level == level)
            .collect();

        let mut stolen: Vec<PointId> = Vec::new();
        for sid in siblings {
            let s_pid = self.logical[sid as usize].point_id;
            let mut sub_pts = Vec::new();
            self.collect_subtree_points(sid, &mut sub_pts);
            let has_violation = sub_pts.iter().any(|&q| {
                q != s_pid && self.distance_ids(new_pid, q) < self.distance_ids(s_pid, q)
            });
            if !has_violation {
                continue;
            }
            // Extract all proper descendants of `sid`, keeping `sid` itself, and re-partition.
            let mut stay = Vec::new();
            for q in sub_pts {
                if q == s_pid {
                    continue;
                }
                if self.distance_ids(new_pid, q) < self.distance_ids(s_pid, q) {
                    stolen.push(q);
                } else {
                    stay.push(q);
                }
            }
            self.logical[sid as usize].children.clear();
            self.logical[sid as usize].duplicates.clear();
            if !stay.is_empty() {
                self.build_subtree_batch(sid, level, &mut stay);
            }
        }
        if !stolen.is_empty() {
            self.build_subtree_batch(new_nid, level, &mut stolen);
            self.prune_unreachable_logical_nodes();
        }
    }

    fn find_duplicate_owner(&self, pid: PointId) -> Option<(usize, usize)> {
        for (i, node) in self.logical.iter().enumerate() {
            if let Some(pos) = node.duplicates.iter().position(|&d| d == pid) {
                return Some((i, pos));
            }
        }
        None
    }

    fn shift_point_ids_after_removal(&mut self, removed: PointId) {
        for node in &mut self.logical {
            if node.point_id > removed {
                node.point_id -= 1;
            }
            for d in &mut node.duplicates {
                if *d > removed {
                    *d -= 1;
                }
            }
        }
    }

    fn collect_subtree_points(&self, root: NodeId, out: &mut Vec<PointId>) {
        let mut stack = vec![root];
        while let Some(u) = stack.pop() {
            let node = &self.logical[u as usize];
            out.push(node.point_id);
            out.extend_from_slice(&node.duplicates);
            for &c in &node.children {
                stack.push(c);
            }
        }
    }

    fn prune_unreachable_logical_nodes(&mut self) {
        if self.logical.is_empty() {
            return;
        }
        let mut reachable = vec![false; self.logical.len()];
        let mut stack = vec![0u32];
        while let Some(u) = stack.pop() {
            if reachable[u as usize] {
                continue;
            }
            reachable[u as usize] = true;
            for &c in &self.logical[u as usize].children {
                stack.push(c);
            }
        }
        if reachable.iter().all(|&r| r) {
            return;
        }
        let mut remap = vec![NULL_NODE; self.logical.len()];
        let mut new_logical = Vec::new();
        for (old_id, node) in self.logical.drain(..).enumerate() {
            if reachable[old_id] {
                remap[old_id] = new_logical.len() as NodeId;
                new_logical.push(node);
            }
        }
        for node in &mut new_logical {
            if node.parent != NULL_NODE {
                node.parent = remap[node.parent as usize];
            }
            for c in &mut node.children {
                *c = remap[*c as usize];
            }
        }
        self.logical = new_logical;
    }

    fn logical_postorder(&self) -> Vec<NodeId> {
        if self.logical.is_empty() {
            return Vec::new();
        }
        let mut stack = vec![0u32];
        let mut post = Vec::with_capacity(self.logical.len());
        while let Some(u) = stack.pop() {
            post.push(u);
            for &c in &self.logical[u as usize].children {
                stack.push(c);
            }
        }
        post.reverse();
        post
    }

    fn recompute_all_max_dists(&mut self) {
        let post = self.logical_postorder();
        let mut sub_pts: Vec<Vec<PointId>> = vec![Vec::new(); self.logical.len()];
        for &uid in &post {
            let center = self.logical[uid as usize].point_id;
            let mut pts = Vec::new();
            pts.push(center);
            pts.extend_from_slice(&self.logical[uid as usize].duplicates);
            for &cid in &self.logical[uid as usize].children {
                pts.extend_from_slice(&sub_pts[cid as usize]);
            }
            let mut md = 0.0_f64;
            for &q in &pts {
                md = md.max(self.distance_ids(center, q));
            }
            self.logical[uid as usize].max_dist = md;
            sub_pts[uid as usize] = pts;
        }
    }

    fn compact_subtree(&mut self, log_id: NodeId, arena_parent: NodeId) -> NodeId {
        let log_node = self.logical[log_id as usize].clone();
        let arena_id = self.arena.len() as NodeId;
        let pts_begin = self.order.len() as u32;

        if log_node.children.is_empty() {
            self.order.push(log_node.point_id);
            self.order.extend_from_slice(&log_node.duplicates);
            let pts_end = self.order.len() as u32;
            self.arena.push(CoverNode {
                point_id: log_node.point_id,
                level: log_node.level,
                parent: arena_parent,
                max_dist: 0.0,
                children_begin: 0,
                children_end: 0,
                points_begin: pts_begin,
                points_end: pts_end,
            });
            return arena_id;
        }

        // Internal cover node: reserve slot, create explicit self-leaf first, then proper children.
        self.arena.push(CoverNode {
            point_id: log_node.point_id,
            level: log_node.level,
            parent: arena_parent,
            max_dist: log_node.max_dist,
            children_begin: 0,
            children_end: 0,
            points_begin: pts_begin,
            points_end: pts_begin,
        });

        let self_leaf_id = self.arena.len() as NodeId;
        self.order.push(log_node.point_id);
        self.order.extend_from_slice(&log_node.duplicates);
        let self_end = self.order.len() as u32;
        self.arena.push(CoverNode {
            point_id: log_node.point_id,
            level: i32::MIN,
            parent: arena_id,
            max_dist: 0.0,
            children_begin: 0,
            children_end: 0,
            points_begin: pts_begin,
            points_end: self_end,
        });

        let mut child_arena_ids = Vec::with_capacity(log_node.children.len() + 1);
        child_arena_ids.push(self_leaf_id);
        for &cid in &log_node.children {
            let child_aid = self.compact_subtree(cid, arena_id);
            child_arena_ids.push(child_aid);
        }

        let children_begin = self.children_arena.len() as u32;
        self.children_arena.extend_from_slice(&child_arena_ids);
        let children_end = self.children_arena.len() as u32;
        let pts_end = self.order.len() as u32;

        let slot = &mut self.arena[arena_id as usize];
        slot.children_begin = children_begin;
        slot.children_end = children_end;
        slot.points_end = pts_end;
        arena_id
    }

    fn knn_single(
        &self,
        query: &[f64],
        k: usize,
        best: &mut BinaryHeap<MaxNeighbor>,
        pq: &mut BinaryHeap<MinNodeCand>,
    ) {
        best.clear();
        pq.clear();
        let root = &self.arena[0];
        let d_root = self.distance_to_point(root.point_id, query);
        pq.push(MinNodeCand {
            lb: (d_root - root.max_dist).max(0.0),
            center_dist: d_root,
            node: 0,
        });

        while let Some(cand) = pq.pop() {
            let bound = if best.len() == k {
                best.peek().map_or(f64::INFINITY, |h| h.dist)
            } else {
                f64::INFINITY
            };
            if cand.lb > bound {
                break;
            }
            let node = self.arena[cand.node as usize];
            if node.is_leaf() {
                for &pid in &self.order[node.points_begin as usize..node.points_end as usize] {
                    let item = MaxNeighbor {
                        dist: cand.center_dist,
                        id: pid,
                    };
                    if best.len() < k {
                        best.push(item);
                    } else if let Some(&top) = best.peek()
                        && item < top
                    {
                        best.pop();
                        best.push(item);
                    }
                }
                continue;
            }
            for &cid in
                &self.children_arena[node.children_begin as usize..node.children_end as usize]
            {
                let child = self.arena[cid as usize];
                let d_c = if child.point_id == node.point_id {
                    cand.center_dist
                } else {
                    self.distance_to_point(child.point_id, query)
                };
                let lb = (d_c - child.max_dist).max(0.0);
                let cur_bound = if best.len() == k {
                    best.peek().map_or(f64::INFINITY, |h| h.dist)
                } else {
                    f64::INFINITY
                };
                if lb <= cur_bound {
                    pq.push(MinNodeCand {
                        lb,
                        center_dist: d_c,
                        node: cid,
                    });
                }
            }
        }
    }

    fn radius_single(
        &self,
        query: &[f64],
        radius: Distance,
        stack: &mut Vec<(NodeId, Distance)>,
        hits: &mut Vec<(Distance, PointId)>,
    ) {
        stack.clear();
        let d_root = self.distance_to_point(self.arena[0].point_id, query);
        stack.push((0, d_root));

        while let Some((nid, d_center)) = stack.pop() {
            let node = self.arena[nid as usize];
            if d_center - node.max_dist > radius {
                continue;
            }
            if node.is_leaf() {
                if d_center <= radius {
                    for &pid in &self.order[node.points_begin as usize..node.points_end as usize] {
                        hits.push((d_center, pid));
                    }
                }
                continue;
            }
            if d_center + node.max_dist <= radius {
                for &pid in &self.order[node.points_begin as usize..node.points_end as usize] {
                    hits.push((self.distance_to_point(pid, query), pid));
                }
                continue;
            }
            for &cid in
                &self.children_arena[node.children_begin as usize..node.children_end as usize]
            {
                let child = self.arena[cid as usize];
                let d_c = if child.point_id == node.point_id {
                    d_center
                } else {
                    self.distance_to_point(child.point_id, query)
                };
                if d_c - child.max_dist <= radius {
                    stack.push((cid, d_c));
                }
            }
        }
    }
}

impl MetricTree for CoverTree {
    #[inline]
    fn root(&self) -> NodeId {
        if self.arena.is_empty() { NULL_NODE } else { 0 }
    }

    #[inline]
    fn parent(&self, node: NodeId) -> NodeId {
        self.arena[node as usize].parent
    }

    #[inline]
    fn num_points(&self) -> usize {
        self.n_points
    }

    #[inline]
    fn num_nodes(&self) -> usize {
        self.arena.len()
    }

    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    fn is_leaf(&self, node: NodeId) -> bool {
        self.arena[node as usize].is_leaf()
    }

    #[inline]
    fn children(&self, node: NodeId, out: &mut Vec<NodeId>) {
        let n = self.arena[node as usize];
        out.extend_from_slice(
            &self.children_arena[n.children_begin as usize..n.children_end as usize],
        );
    }

    #[inline]
    fn point_slice(&self, node: NodeId) -> &[PointId] {
        let n = self.arena[node as usize];
        &self.order[n.points_begin as usize..n.points_end as usize]
    }

    #[inline]
    fn furthest_descendant_dist(&self, node: NodeId) -> Distance {
        self.arena[node as usize].max_dist
    }

    #[inline]
    fn point_distance(&self, self_pt: PointId, other: &Self, other_pt: PointId) -> Distance {
        if std::ptr::eq(self, other) {
            return self.distance_ids(self_pt, other_pt);
        }
        self.metric
            .coord_distance(self.coord_slice(self_pt), other.coord_slice(other_pt))
    }

    #[inline]
    fn min_distance(&self, self_node: NodeId, other: &Self, other_node: NodeId) -> Distance {
        let a = self.arena[self_node as usize];
        let b = other.arena[other_node as usize];
        let d_center = self.point_distance(a.point_id, other, b.point_id);
        (d_center - a.max_dist - b.max_dist).max(0.0)
    }

    #[inline]
    fn max_distance(&self, self_node: NodeId, other: &Self, other_node: NodeId) -> Distance {
        let a = self.arena[self_node as usize];
        let b = other.arena[other_node as usize];
        let d_center = self.point_distance(a.point_id, other, b.point_id);
        d_center + a.max_dist + b.max_dist
    }

    #[inline]
    fn min_distance_point(&self, node: NodeId, point: &[f64]) -> Distance {
        let n = self.arena[node as usize];
        (self.distance_to_point(n.point_id, point) - n.max_dist).max(0.0)
    }
}

fn validate_base(base: f64) -> Result<(), TreeError> {
    if !base.is_finite() || base <= 1.0 {
        return Err(TreeError::InvalidParameter(format!(
            "CoverTree base must be finite and strictly greater than 1.0, got {base}"
        )));
    }
    Ok(())
}

fn collect_rows(view: ArrayView2<'_, f64>) -> Result<Vec<f64>, TreeError> {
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

#[derive(Debug, Clone, Copy)]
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

#[derive(Debug, Clone, Copy)]
struct MinNodeCand {
    lb: Distance,
    center_dist: Distance,
    node: NodeId,
}

impl PartialEq for MinNodeCand {
    fn eq(&self, other: &Self) -> bool {
        self.lb.to_bits() == other.lb.to_bits() && self.node == other.node
    }
}

impl Eq for MinNodeCand {}

impl PartialOrd for MinNodeCand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MinNodeCand {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .lb
            .total_cmp(&self.lb)
            .then_with(|| other.center_dist.total_cmp(&self.center_dist))
            .then_with(|| other.node.cmp(&self.node))
    }
}
