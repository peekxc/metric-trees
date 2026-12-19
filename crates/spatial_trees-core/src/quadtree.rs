//! Arena-allocated 2D `QuadTree` with in-place quadrant partitioning, exact queries, and cell summaries.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::ops::{BitOr, BitOrAssign};

use ndarray::ArrayView2;

use crate::inspect::QuadTreeStructure;
use crate::tree::MetricTree;
use crate::types::{
    CsrGraph, Distance, KnnResult, NULL_NODE, NodeId, PointId, TreeError, ensure_all_finite,
    ensure_u32_capacity,
};

/// Two-dimensional axis-aligned bounding box supporting `|` union and point inclusion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BBox2D {
    /// Minimum `[x, y]` corner.
    pub min: [f64; 2],
    /// Maximum `[x, y]` corner.
    pub max: [f64; 2],
}

impl BBox2D {
    /// Returns an empty inverted bounding box.
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            min: [f64::INFINITY, f64::INFINITY],
            max: [f64::NEG_INFINITY, f64::NEG_INFINITY],
        }
    }

    /// Creates a bounding box from explicit lower and upper corners.
    #[inline]
    #[must_use]
    pub const fn new(min: [f64; 2], max: [f64; 2]) -> Self {
        Self { min, max }
    }

    /// Returns the geometric center `[cx, cy]` of the bounding box.
    #[inline]
    #[must_use]
    pub fn center(self) -> [f64; 2] {
        [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
        ]
    }

    /// Returns the maximum side length $\max(\Delta x, \Delta y)$.
    #[inline]
    #[must_use]
    pub fn max_side(self) -> f64 {
        (self.max[0] - self.min[0]).max(self.max[1] - self.min[1])
    }

    /// Returns `true` when `pt` lies inside the closed rectangle.
    #[inline]
    #[must_use]
    pub fn contains(self, pt: [f64; 2]) -> bool {
        pt[0] >= self.min[0] && pt[0] <= self.max[0] && pt[1] >= self.min[1] && pt[1] <= self.max[1]
    }

    /// Returns `true` when `self` and `other` intersect (closed overlap).
    #[inline]
    #[must_use]
    pub fn intersects(self, other: Self) -> bool {
        self.min[0] <= other.max[0]
            && self.max[0] >= other.min[0]
            && self.min[1] <= other.max[1]
            && self.max[1] >= other.min[1]
    }

    /// Returns `true` when `other` is completely contained inside `self`.
    #[inline]
    #[must_use]
    pub fn encloses(self, other: Self) -> bool {
        self.min[0] <= other.min[0]
            && self.max[0] >= other.max[0]
            && self.min[1] <= other.min[1]
            && self.max[1] >= other.max[1]
    }

    /// Squared minimum Euclidean distance from `pt` to this bounding box.
    #[inline]
    #[must_use]
    pub fn min_dist_sq_point(self, pt: [f64; 2]) -> f64 {
        let dx = axis_gap(pt[0], self.min[0], self.max[0]);
        let dy = axis_gap(pt[1], self.min[1], self.max[1]);
        dx * dx + dy * dy
    }

    /// Squared maximum Euclidean distance from `pt` to any point in this bounding box.
    #[inline]
    #[must_use]
    pub fn max_dist_sq_point(self, pt: [f64; 2]) -> f64 {
        let dx = (pt[0] - self.min[0]).abs().max((pt[0] - self.max[0]).abs());
        let dy = (pt[1] - self.min[1]).abs().max((pt[1] - self.max[1]).abs());
        dx * dx + dy * dy
    }

    /// Squared minimum Euclidean distance between two bounding boxes.
    #[inline]
    #[must_use]
    pub fn min_dist_sq_bbox(self, other: Self) -> f64 {
        let dx = interval_gap(self.min[0], self.max[0], other.min[0], other.max[0]);
        let dy = interval_gap(self.min[1], self.max[1], other.min[1], other.max[1]);
        dx * dx + dy * dy
    }

    /// Squared maximum Euclidean distance between two bounding boxes.
    #[inline]
    #[must_use]
    pub fn max_dist_sq_bbox(self, other: Self) -> f64 {
        let dx = (self.max[0] - other.min[0])
            .abs()
            .max((other.max[0] - self.min[0]).abs());
        let dy = (self.max[1] - other.min[1])
            .abs()
            .max((other.max[1] - self.min[1]).abs());
        dx * dx + dy * dy
    }
}

impl BitOr for BBox2D {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        Self {
            min: [self.min[0].min(rhs.min[0]), self.min[1].min(rhs.min[1])],
            max: [self.max[0].max(rhs.max[0]), self.max[1].max(rhs.max[1])],
        }
    }
}

impl BitOrAssign<[f64; 2]> for BBox2D {
    #[inline]
    fn bitor_assign(&mut self, pt: [f64; 2]) {
        self.min[0] = self.min[0].min(pt[0]);
        self.min[1] = self.min[1].min(pt[1]);
        self.max[0] = self.max[0].max(pt[0]);
        self.max[1] = self.max[1].max(pt[1]);
    }
}

/// Compact arena node stored contiguously inside a [`QuadTree`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadNode {
    /// Child node IDs in `[SW, SE, NW, NE]` order (`NULL_NODE` when empty or leaf).
    pub children: [NodeId; 4],
    /// Parent node ID (`NULL_NODE` for root).
    pub parent: NodeId,
    /// Start offset into tree-ordered point arrays.
    pub points_begin: u32,
    /// Exclusive end offset into tree-ordered point arrays.
    pub points_end: u32,
    /// Node depth (root at depth 0).
    pub depth: u32,
    /// Geometric center of the subdivision square cell.
    pub cell_center: [f64; 2],
    /// Side length of the subdivision square cell (used by Barnes-Hut MAC).
    pub cell_side: f64,
    /// Tight axis-aligned bounding box enclosing all descendant points.
    pub bbox: BBox2D,
    /// Cached exact maximum distance from `bbox.center()` to any descendant point.
    pub furthest_descendant_dist: Distance,
    /// Accumulated total weight of all descendant points.
    pub total_weight: f64,
    /// Weighted centroid of all descendant points.
    pub centroid: [f64; 2],
}

impl QuadNode {
    /// Returns `true` when this node has no children.
    #[inline]
    #[must_use]
    pub fn is_leaf(&self) -> bool {
        self.children == [NULL_NODE; 4]
    }
}

/// Arena-allocated 2D hierarchical quadtree supporting exact spatial queries, dual-tree
/// traversals, and hierarchical Barnes-Hut kernel summation.
#[derive(Debug, Clone)]
pub struct QuadTree {
    leaf_size: usize,
    max_depth: u32,
    n_points: usize,
    height: u32,
    nodes: Vec<QuadNode>,
    /// Maps tree position `pos` -> caller point ID.
    order: Vec<PointId>,
    /// Maps caller point ID -> tree position `pos`.
    inv_order: Vec<PointId>,
    /// 2D point coordinates stored in contiguous tree order.
    coords: Vec<[f64; 2]>,
    /// Per-point scalar weights stored in contiguous tree order.
    weights: Vec<f64>,
}

impl QuadTree {
    /// Constructs a 2D [`QuadTree`] from an `(n, 2)` coordinate view and optional per-point weights.
    pub fn build(
        points: ArrayView2<'_, f64>,
        weights: Option<&[f64]>,
        leaf_size: usize,
        max_depth: u32,
    ) -> Result<Self, TreeError> {
        let (n_points, dim) = points.dim();
        if dim != 2 {
            return Err(TreeError::DimensionMismatch {
                expected: 2,
                actual: dim,
            });
        }
        if leaf_size == 0 {
            return Err(TreeError::InvalidParameter(
                "leaf_size must be at least 1".to_string(),
            ));
        }
        if max_depth == 0 {
            return Err(TreeError::InvalidParameter(
                "max_depth must be at least 1".to_string(),
            ));
        }
        ensure_u32_capacity(n_points)?;

        let mut raw_pts = Vec::with_capacity(n_points);
        for row in points.rows() {
            let (x, y) = (row[0], row[1]);
            if !x.is_finite() || !y.is_finite() {
                return Err(TreeError::NonFiniteValue(
                    "points contains NaN or infinite values".to_string(),
                ));
            }
            raw_pts.push([x, y]);
        }

        let raw_weights: Vec<f64> = match weights {
            Some(w) => {
                if w.len() != n_points {
                    return Err(TreeError::InvalidParameter(format!(
                        "weights length {} does not match n_points {n_points}",
                        w.len()
                    )));
                }
                ensure_all_finite(w, "weights")?;
                w.to_vec()
            }
            None => vec![1.0; n_points],
        };

        if n_points == 0 {
            return Ok(Self {
                leaf_size,
                max_depth,
                n_points: 0,
                height: 0,
                nodes: Vec::new(),
                order: Vec::new(),
                inv_order: Vec::new(),
                coords: Vec::new(),
                weights: Vec::new(),
            });
        }

        let mut root_bbox = BBox2D::empty();
        for &p in &raw_pts {
            root_bbox |= p;
        }
        let root_center = root_bbox.center();
        let root_side = root_bbox.max_side();

        let mut builder = QuadBuilder {
            raw_pts: &raw_pts,
            raw_weights: &raw_weights,
            leaf_size,
            max_depth,
            height: 0,
            order: (0..n_points as PointId).collect(),
            nodes: Vec::with_capacity((n_points / leaf_size.max(1)) * 2 + 4),
        };
        let _root = builder.build_node(0, n_points, NULL_NODE, 0, root_center, root_side);
        let mut tree = builder.finish();
        tree.compute_furthest_descendant_dists();
        Ok(tree)
    }

    /// Returns the configured leaf bucket capacity.
    #[inline]
    #[must_use]
    pub fn leaf_size(&self) -> usize {
        self.leaf_size
    }

    /// Returns the configured maximum subdivision depth.
    #[inline]
    #[must_use]
    pub fn max_depth(&self) -> u32 {
        self.max_depth
    }

    /// Returns the realized maximum depth of this quadtree.
    #[inline]
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Returns the flat arena slice of [`QuadNode`]s.
    #[inline]
    #[must_use]
    pub fn nodes(&self) -> &[QuadNode] {
        &self.nodes
    }

    /// Returns the tree-ordered point coordinates slice.
    #[inline]
    #[must_use]
    pub fn tree_coords(&self) -> &[[f64; 2]] {
        &self.coords
    }

    /// Returns the tree-ordered point weights slice.
    #[inline]
    #[must_use]
    pub fn tree_weights(&self) -> &[f64] {
        &self.weights
    }

    /// Returns the tree-position -> caller-point-ID permutation slice.
    #[inline]
    #[must_use]
    pub fn order(&self) -> &[PointId] {
        &self.order
    }

    /// Returns the caller-point-ID -> tree-position inverse permutation slice.
    #[inline]
    #[must_use]
    pub fn inv_order(&self) -> &[PointId] {
        &self.inv_order
    }

    /// Returns the 2D coordinates of caller point `id`.
    #[inline]
    #[must_use]
    pub fn point_by_id(&self, id: PointId) -> [f64; 2] {
        self.coords[self.inv_order[id as usize] as usize]
    }

    /// Returns the root tight bounding box `(min, max)`, or `None` when empty.
    #[inline]
    #[must_use]
    pub fn bounds(&self) -> Option<([f64; 2], [f64; 2])> {
        self.nodes.first().map(|r| (r.bbox.min, r.bbox.max))
    }

    /// Materializes caller-ordered flat coordinates `(n_points * 2)` and weights `(n_points)`.
    #[must_use]
    pub fn points_and_weights_caller_order(&self) -> (Vec<f64>, Vec<f64>) {
        let mut points = vec![0.0_f64; self.n_points * 2];
        let mut weights = vec![0.0_f64; self.n_points];
        for (pos, &pid) in self.order.iter().enumerate() {
            let p = self.coords[pos];
            points[pid as usize * 2] = p[0];
            points[pid as usize * 2 + 1] = p[1];
            weights[pid as usize] = self.weights[pos];
        }
        (points, weights)
    }

    /// Counts reference points within closed Euclidean disk `radius` for each query row
    /// using whole-box acceptance without materializing CSR neighbor arrays.
    pub fn count_radius(
        &self,
        queries: ArrayView2<'_, f64>,
        radius: Distance,
    ) -> Result<Vec<usize>, TreeError> {
        let (m, q_dim) = queries.dim();
        if q_dim != 2 {
            return Err(TreeError::DimensionMismatch {
                expected: 2,
                actual: q_dim,
            });
        }
        if radius.is_nan() || radius < 0.0 {
            return Err(TreeError::InvalidParameter(format!(
                "radius must be non-negative and non-NaN, got {radius}"
            )));
        }
        let mut q_pts = Vec::with_capacity(m);
        for row in queries.rows() {
            let (x, y) = (row[0], row[1]);
            if !x.is_finite() || !y.is_finite() {
                return Err(TreeError::NonFiniteValue(
                    "queries contains NaN or infinite values".to_string(),
                ));
            }
            q_pts.push([x, y]);
        }
        if m == 0 || self.n_points == 0 {
            return Ok(vec![0; m]);
        }
        let r_sq = if radius.is_infinite() {
            f64::INFINITY
        } else {
            radius * radius
        };
        let mut counts = Vec::with_capacity(m);
        let mut stack = Vec::with_capacity(64);
        for &q in &q_pts {
            stack.clear();
            stack.push(0);
            let mut cnt = 0usize;
            while let Some(nid) = stack.pop() {
                let node = self.nodes[nid as usize];
                if node.bbox.min_dist_sq_point(q) > r_sq {
                    continue;
                }
                if node.bbox.max_dist_sq_point(q) <= r_sq {
                    cnt += (node.points_end - node.points_begin) as usize;
                    continue;
                }
                if node.is_leaf() {
                    for &pt in &self.coords[node.points_begin as usize..node.points_end as usize] {
                        if dist_sq_2d(q, pt) <= r_sq {
                            cnt += 1;
                        }
                    }
                } else {
                    for &c in &node.children {
                        if c != NULL_NODE {
                            stack.push(c);
                        }
                    }
                }
            }
            counts.push(cnt);
        }
        Ok(counts)
    }

    /// Returns all caller point IDs contained in the closed axis-aligned rectangle `[min, max]`.
    pub fn query_box(&self, min: [f64; 2], max: [f64; 2]) -> Result<Vec<PointId>, TreeError> {
        ensure_all_finite(&min, "box min")?;
        ensure_all_finite(&max, "box max")?;
        if min[0] > max[0] || min[1] > max[1] {
            return Err(TreeError::InvalidParameter(
                "query_box requires min[d] <= max[d] along both axes".to_string(),
            ));
        }
        if self.nodes.is_empty() {
            return Ok(Vec::new());
        }
        let query = BBox2D::new(min, max);
        let mut hits = Vec::new();
        let mut stack = vec![0u32];
        while let Some(nid) = stack.pop() {
            let node = self.nodes[nid as usize];
            if !node.bbox.intersects(query) {
                continue;
            }
            if query.encloses(node.bbox) {
                hits.extend_from_slice(
                    &self.order[node.points_begin as usize..node.points_end as usize],
                );
                continue;
            }
            if node.is_leaf() {
                for pos in node.points_begin as usize..node.points_end as usize {
                    if query.contains(self.coords[pos]) {
                        hits.push(self.order[pos]);
                    }
                }
            } else {
                for &c in &node.children {
                    if c != NULL_NODE {
                        stack.push(c);
                    }
                }
            }
        }
        hits.sort_unstable();
        Ok(hits)
    }

    /// Computes exact 2D Euclidean $k$-nearest neighbors for every row of `queries`.
    pub fn query_knn(
        &self,
        queries: ArrayView2<'_, f64>,
        k: usize,
    ) -> Result<KnnResult, TreeError> {
        let (m, q_dim) = queries.dim();
        if q_dim != 2 {
            return Err(TreeError::DimensionMismatch {
                expected: 2,
                actual: q_dim,
            });
        }
        let q_pts = collect_2d_queries(queries)?;
        let k_eff = k.min(self.n_points);
        if m == 0 || k_eff == 0 {
            return Ok(KnnResult::empty(m, k_eff));
        }

        let mut indices = Vec::with_capacity(m * k_eff);
        let mut distances = Vec::with_capacity(m * k_eff);
        let mut heap: BinaryHeap<HeapNeighbor> = BinaryHeap::with_capacity(k_eff + 1);
        let mut stack: Vec<(NodeId, f64)> = Vec::with_capacity(64);
        let mut cands: [(NodeId, f64); 4] = [(NULL_NODE, 0.0); 4];
        let mut row_buf = Vec::with_capacity(k_eff);

        for &q in &q_pts {
            self.knn_single(q, k_eff, &mut heap, &mut stack, &mut cands);
            row_buf.clear();
            while let Some(item) = heap.pop() {
                row_buf.push(item);
            }
            for item in row_buf.iter().rev() {
                indices.push(item.id);
                distances.push(item.dist_sq.max(0.0).sqrt());
            }
        }

        Ok(KnnResult {
            num_queries: m,
            k: k_eff,
            indices,
            distances,
        })
    }

    /// Computes all 2D neighbors within closed Euclidean radius `radius` ($d(q, x) \le r$).
    pub fn query_radius(
        &self,
        queries: ArrayView2<'_, f64>,
        radius: Distance,
    ) -> Result<CsrGraph, TreeError> {
        let (m, q_dim) = queries.dim();
        if q_dim != 2 {
            return Err(TreeError::DimensionMismatch {
                expected: 2,
                actual: q_dim,
            });
        }
        if radius.is_nan() || radius < 0.0 {
            return Err(TreeError::InvalidParameter(format!(
                "radius must be non-negative and non-NaN, got {radius}"
            )));
        }
        let q_pts = collect_2d_queries(queries)?;
        if m == 0 || self.n_points == 0 {
            return Ok(CsrGraph::empty(m));
        }

        let r_sq = if radius.is_infinite() {
            f64::INFINITY
        } else {
            radius * radius
        };
        let mut indptr = Vec::with_capacity(m + 1);
        indptr.push(0);
        let mut indices = Vec::new();
        let mut data = Vec::new();
        let mut stack = Vec::with_capacity(64);
        let mut hits = Vec::new();

        for &q in &q_pts {
            hits.clear();
            self.radius_single(q, r_sq, &mut stack, &mut hits);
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

    /// Exports a read-only structural snapshot for visualization and notebook inspection.
    #[must_use]
    pub fn structure(&self) -> QuadTreeStructure {
        let n_nodes = self.nodes.len();
        let mut children = Vec::with_capacity(n_nodes * 4);
        let mut parent = Vec::with_capacity(n_nodes);
        let mut depth = Vec::with_capacity(n_nodes);
        let mut counts = Vec::with_capacity(n_nodes);
        let mut cell_centers = Vec::with_capacity(n_nodes * 2);
        let mut cell_sides = Vec::with_capacity(n_nodes);
        let mut total_weight = Vec::with_capacity(n_nodes);
        let mut centroids = Vec::with_capacity(n_nodes * 2);

        for node in &self.nodes {
            children.extend_from_slice(&node.children);
            parent.push(node.parent);
            depth.push(node.depth);
            counts.push(node.points_end - node.points_begin);
            cell_centers.extend_from_slice(&node.cell_center);
            cell_sides.push(node.cell_side);
            total_weight.push(node.total_weight);
            centroids.extend_from_slice(&node.centroid);
        }

        let mut points = vec![0.0_f64; self.n_points * 2];
        let mut weights = vec![0.0_f64; self.n_points];
        for (pos, &pid) in self.order.iter().enumerate() {
            let p = self.coords[pos];
            let dst = pid as usize * 2;
            points[dst] = p[0];
            points[dst + 1] = p[1];
            weights[pid as usize] = self.weights[pos];
        }

        QuadTreeStructure {
            n_points: self.n_points,
            n_nodes,
            height: self.height,
            children,
            parent,
            depth,
            counts,
            cell_centers,
            cell_sides,
            total_weight,
            centroids,
            points,
            weights,
        }
    }

    fn knn_single(
        &self,
        q: [f64; 2],
        k: usize,
        heap: &mut BinaryHeap<HeapNeighbor>,
        stack: &mut Vec<(NodeId, f64)>,
        cands: &mut [(NodeId, f64); 4],
    ) {
        heap.clear();
        stack.clear();
        stack.push((0, self.nodes[0].bbox.min_dist_sq_point(q)));

        while let Some((nid, lb)) = stack.pop() {
            let bound = if heap.len() == k {
                heap.peek().map_or(f64::INFINITY, |h| h.dist_sq)
            } else {
                f64::INFINITY
            };
            if lb > bound {
                continue;
            }
            let node = self.nodes[nid as usize];
            if node.is_leaf() {
                for pos in node.points_begin as usize..node.points_end as usize {
                    let d2 = dist_sq_2d(q, self.coords[pos]);
                    let item = HeapNeighbor {
                        dist_sq: d2,
                        id: self.order[pos],
                    };
                    if heap.len() < k {
                        heap.push(item);
                    } else if let Some(&top) = heap.peek()
                        && item < top
                    {
                        heap.pop();
                        heap.push(item);
                    }
                }
                continue;
            }

            let mut n_c = 0usize;
            for &c in &node.children {
                if c != NULL_NODE {
                    cands[n_c] = (c, self.nodes[c as usize].bbox.min_dist_sq_point(q));
                    n_c += 1;
                }
            }
            cands[..n_c].sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            let cur_bound = if heap.len() == k {
                heap.peek().map_or(f64::INFINITY, |h| h.dist_sq)
            } else {
                f64::INFINITY
            };
            for &(cid, clb) in &cands[..n_c] {
                if clb <= cur_bound {
                    stack.push((cid, clb));
                }
            }
        }
    }

    fn radius_single(
        &self,
        q: [f64; 2],
        r_sq: f64,
        stack: &mut Vec<NodeId>,
        hits: &mut Vec<(Distance, PointId)>,
    ) {
        stack.clear();
        stack.push(0);
        while let Some(nid) = stack.pop() {
            let node = self.nodes[nid as usize];
            if node.bbox.min_dist_sq_point(q) > r_sq {
                continue;
            }
            if node.bbox.max_dist_sq_point(q) <= r_sq {
                for pos in node.points_begin as usize..node.points_end as usize {
                    let d = dist_sq_2d(q, self.coords[pos]).sqrt();
                    hits.push((d, self.order[pos]));
                }
                continue;
            }
            if node.is_leaf() {
                for pos in node.points_begin as usize..node.points_end as usize {
                    let d2 = dist_sq_2d(q, self.coords[pos]);
                    if d2 <= r_sq {
                        hits.push((d2.sqrt(), self.order[pos]));
                    }
                }
            } else {
                for &c in &node.children {
                    if c != NULL_NODE {
                        stack.push(c);
                    }
                }
            }
        }
    }

    fn compute_furthest_descendant_dists(&mut self) {
        for idx in 0..self.nodes.len() {
            let center = self.nodes[idx].bbox.center();
            let begin = self.nodes[idx].points_begin as usize;
            let end = self.nodes[idx].points_end as usize;
            let mut max_d2 = 0.0_f64;
            for &p in &self.coords[begin..end] {
                max_d2 = max_d2.max(dist_sq_2d(center, p));
            }
            self.nodes[idx].furthest_descendant_dist = max_d2.sqrt();
        }
    }
}

impl MetricTree for QuadTree {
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
        2
    }

    #[inline]
    fn is_leaf(&self, node: NodeId) -> bool {
        self.nodes[node as usize].is_leaf()
    }

    #[inline]
    fn children(&self, node: NodeId, out: &mut Vec<NodeId>) {
        for &c in &self.nodes[node as usize].children {
            if c != NULL_NODE {
                out.push(c);
            }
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
        dist_sq_2d(self.point_by_id(self_pt), other.point_by_id(other_pt)).sqrt()
    }

    #[inline]
    fn min_distance(&self, self_node: NodeId, other: &Self, other_node: NodeId) -> Distance {
        self.nodes[self_node as usize]
            .bbox
            .min_dist_sq_bbox(other.nodes[other_node as usize].bbox)
            .sqrt()
    }

    #[inline]
    fn max_distance(&self, self_node: NodeId, other: &Self, other_node: NodeId) -> Distance {
        self.nodes[self_node as usize]
            .bbox
            .max_dist_sq_bbox(other.nodes[other_node as usize].bbox)
            .sqrt()
    }

    #[inline]
    fn min_distance_point(&self, node: NodeId, point: &[f64]) -> Distance {
        self.nodes[node as usize]
            .bbox
            .min_dist_sq_point([point[0], point[1]])
            .sqrt()
    }
}

struct QuadBuilder<'a> {
    raw_pts: &'a [[f64; 2]],
    raw_weights: &'a [f64],
    leaf_size: usize,
    max_depth: u32,
    height: u32,
    order: Vec<PointId>,
    nodes: Vec<QuadNode>,
}

impl<'a> QuadBuilder<'a> {
    fn build_node(
        &mut self,
        begin: usize,
        end: usize,
        parent: NodeId,
        depth: u32,
        cell_center: [f64; 2],
        cell_side: f64,
    ) -> NodeId {
        let node_id = self.nodes.len() as NodeId;
        self.height = self.height.max(depth);

        let mut bbox = BBox2D::empty();
        let (mut total_weight, mut wx, mut wy) = (0.0_f64, 0.0_f64, 0.0_f64);
        for &pid in &self.order[begin..end] {
            let p = self.raw_pts[pid as usize];
            let w = self.raw_weights[pid as usize];
            bbox |= p;
            total_weight += w;
            wx += w * p[0];
            wy += w * p[1];
        }
        let centroid = if total_weight.abs() > 0.0 {
            [wx / total_weight, wy / total_weight]
        } else {
            bbox.center()
        };

        self.nodes.push(QuadNode {
            children: [NULL_NODE; 4],
            parent,
            points_begin: begin as u32,
            points_end: end as u32,
            depth,
            cell_center,
            cell_side,
            bbox,
            furthest_descendant_dist: 0.0,
            total_weight,
            centroid,
        });

        let count = end - begin;
        if count <= self.leaf_size || depth >= self.max_depth || bbox.max_side() <= 0.0 {
            return node_id;
        }

        // In-place 4-way quadrant partition: first by y < cy, then each half by x < cx.
        let (cx, cy) = (cell_center[0], cell_center[1]);
        let pts = self.raw_pts;
        let split_y =
            begin + partition_in_place(&mut self.order[begin..end], |&id| pts[id as usize][1] < cy);
        let split_x_lo = begin
            + partition_in_place(&mut self.order[begin..split_y], |&id| {
                pts[id as usize][0] < cx
            });
        let split_x_hi = split_y
            + partition_in_place(&mut self.order[split_y..end], |&id| {
                pts[id as usize][0] < cx
            });

        let half = 0.5 * cell_side;
        let quarter = 0.25 * cell_side;
        let ranges = [
            (begin, split_x_lo, [cx - quarter, cy - quarter]), // SW
            (split_x_lo, split_y, [cx + quarter, cy - quarter]), // SE
            (split_y, split_x_hi, [cx - quarter, cy + quarter]), // NW
            (split_x_hi, end, [cx + quarter, cy + quarter]),   // NE
        ];

        let mut children = [NULL_NODE; 4];
        for (q_idx, &(lo, hi, q_center)) in ranges.iter().enumerate() {
            if lo < hi {
                children[q_idx] = self.build_node(lo, hi, node_id, depth + 1, q_center, half);
            }
        }
        self.nodes[node_id as usize].children = children;
        node_id
    }

    fn finish(self) -> QuadTree {
        let n_points = self.order.len();
        let mut inv_order = vec![0 as PointId; n_points];
        let mut coords = vec![[0.0, 0.0]; n_points];
        let mut weights = vec![0.0_f64; n_points];
        for (pos, &pid) in self.order.iter().enumerate() {
            inv_order[pid as usize] = pos as PointId;
            coords[pos] = self.raw_pts[pid as usize];
            weights[pos] = self.raw_weights[pid as usize];
        }
        QuadTree {
            leaf_size: self.leaf_size,
            max_depth: self.max_depth,
            n_points,
            height: self.height,
            nodes: self.nodes,
            order: self.order,
            inv_order,
            coords,
            weights,
        }
    }
}

/// Partition `slice` in place so all elements satisfying `pred` precede those that do not.
pub(crate) fn partition_in_place<T, P>(slice: &mut [T], mut pred: P) -> usize
where
    P: FnMut(&T) -> bool,
{
    let mut left = 0usize;
    let mut right = slice.len();
    while left < right {
        if pred(&slice[left]) {
            left += 1;
        } else {
            right -= 1;
            slice.swap(left, right);
        }
    }
    left
}

#[inline]
fn dist_sq_2d(a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    dx * dx + dy * dy
}

#[inline]
fn axis_gap(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo {
        lo - x
    } else if x > hi {
        x - hi
    } else {
        0.0
    }
}

#[inline]
fn interval_gap(a_lo: f64, a_hi: f64, b_lo: f64, b_hi: f64) -> f64 {
    if a_hi < b_lo {
        b_lo - a_hi
    } else if b_hi < a_lo {
        a_lo - b_hi
    } else {
        0.0
    }
}

fn collect_2d_queries(queries: ArrayView2<'_, f64>) -> Result<Vec<[f64; 2]>, TreeError> {
    let mut out = Vec::with_capacity(queries.nrows());
    for row in queries.rows() {
        let (x, y) = (row[0], row[1]);
        if !x.is_finite() || !y.is_finite() {
            return Err(TreeError::NonFiniteValue(
                "queries contains NaN or infinite values".to_string(),
            ));
        }
        out.push([x, y]);
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy)]
struct HeapNeighbor {
    dist_sq: f64,
    id: PointId,
}

impl PartialEq for HeapNeighbor {
    fn eq(&self, other: &Self) -> bool {
        self.dist_sq.to_bits() == other.dist_sq.to_bits() && self.id == other.id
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
        self.dist_sq
            .total_cmp(&other.dist_sq)
            .then_with(|| self.id.cmp(&other.id))
    }
}
