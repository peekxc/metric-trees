//! Well-Separated Pair Decomposition (WSPD) trait, builder, and downstream geometric solvers.
//!
//! Given a finite point set $S$ indexed by any [`WspdTree`] (such as a Callahan–Kosaraju
//! [`SplitTree`], [`GreedyTree`], or [`CoverTree`]) and a separation factor $s > 0$, a
//! WSPD partitions all unordered pairs of distinct-location points into $m = O(s^d n)$
//! well-separated node pairs $(u_i, v_i)$ satisfying
//! $d(c_{u_i}, c_{v_i}) \ge (s + 2)\max(\rho_{u_i}, \rho_{v_i})$.
//!
//! This module provides exact closest pair, exact $k$-closest pairs, geometric $t$-spanners,
//! exact and $(1 + \varepsilon)$-approximate all-nearest neighbors, $(1 - \varepsilon)$-approximate
//! diameter, and both $(1 + \varepsilon)$-approximate and exact (bichromatic closest pair) MSTs.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::covertree::CoverTree;
use crate::dsu::DisjointSet;
use crate::dual_tree::{MstResult, TraversalStats};
use crate::greedy_tree::GreedyTree;
use crate::metrics::Metric;
use crate::split_tree::SplitTree;
use crate::tree::MetricTree;
use crate::types::{Distance, KnnResult, NULL_NODE, NodeId, PointId, TreeError};

/// Spatial or metric tree supporting Well-Separated Pair Decompositions.
///
/// Extends [`MetricTree`] with node enclosing-ball geometry (`enclosing_radius`,
/// `center_distance`) and a monotone split measure (`split_measure`) controlling which
/// node of an unseparated pair is expanded during `find_pairs`.
pub trait WspdTree: MetricTree {
    /// Returns the enclosing ball radius $\rho_u$ of `node` around its representative center.
    fn enclosing_radius(&self, node: NodeId) -> Distance;

    /// Returns the distance between the enclosing-ball centers of nodes `u` and `v`.
    fn center_distance(&self, u: NodeId, v: NodeId) -> Distance;

    /// Returns the non-negative split priority measure of `node` (e.g., $L_{\max}(R(u))$ for
    /// [`SplitTree`] or ball radius $\rho_u$ for metric trees).
    fn split_measure(&self, node: NodeId) -> Distance;

    /// Returns a canonical representative point ID belonging to `node`.
    #[inline]
    fn representative(&self, node: NodeId) -> PointId {
        self.point_slice(node)[0]
    }

    /// Returns `true` when nodes `u` and `v` are $s$-well-separated:
    /// $d(c_u, c_v) \ge (s + 2) \max(\rho_u, \rho_v)$.
    #[inline]
    fn is_well_separated(&self, u: NodeId, v: NodeId, s: f64) -> bool {
        let r = self.enclosing_radius(u).max(self.enclosing_radius(v));
        self.center_distance(u, v) >= (s + 2.0) * r
    }
}

impl<M: Metric> WspdTree for SplitTree<M> {
    #[inline]
    fn enclosing_radius(&self, node: NodeId) -> Distance {
        SplitTree::enclosing_radius(self, node)
    }

    #[inline]
    fn center_distance(&self, u: NodeId, v: NodeId) -> Distance {
        SplitTree::center_distance(self, u, v)
    }

    #[inline]
    fn split_measure(&self, node: NodeId) -> Distance {
        self.max_side(node)
    }
}

impl WspdTree for GreedyTree {
    #[inline]
    fn enclosing_radius(&self, node: NodeId) -> Distance {
        self.nodes()[node as usize].radius
    }

    #[inline]
    fn center_distance(&self, u: NodeId, v: NodeId) -> Distance {
        let cu = self.nodes()[u as usize].center;
        let cv = self.nodes()[v as usize].center;
        self.point_distance(cu, self, cv)
    }

    #[inline]
    fn split_measure(&self, node: NodeId) -> Distance {
        self.nodes()[node as usize].radius
    }

    #[inline]
    fn representative(&self, node: NodeId) -> PointId {
        self.nodes()[node as usize].center
    }
}

impl WspdTree for CoverTree {
    #[inline]
    fn enclosing_radius(&self, node: NodeId) -> Distance {
        self.furthest_descendant_dist(node)
    }

    #[inline]
    fn center_distance(&self, u: NodeId, v: NodeId) -> Distance {
        let cu = self.node_center(u);
        let cv = self.node_center(v);
        self.point_distance(cu, self, cv)
    }

    #[inline]
    fn split_measure(&self, node: NodeId) -> Distance {
        self.furthest_descendant_dist(node)
    }

    #[inline]
    fn representative(&self, node: NodeId) -> PointId {
        self.node_center(node)
    }
}

/// Strategy used by [`Wspd::mst`] to extract a spanning tree from a WSPD.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum MstMethod {
    /// Kruskal on representative edges: certified $(1 + 4/s)$-approximate MST for $s > 2$.
    #[default]
    Approx,
    /// Kruskal on exact bichromatic closest pairs per WSPD pair: exact MST for $s > 2$.
    Bcp,
}

impl MstMethod {
    /// Parses a canonical WSPD MST method name (`"approx"` or `"bcp"`).
    pub fn from_name(name: &str) -> Result<Self, TreeError> {
        match name {
            "approx" => Ok(Self::Approx),
            "bcp" | "exact" => Ok(Self::Bcp),
            other => Err(TreeError::InvalidParameter(format!(
                "method must be 'approx' or 'bcp', got '{other}'"
            ))),
        }
    }
}

/// Geometric $t$-spanner graph extracted from a WSPD.
#[derive(Debug, Clone, PartialEq)]
pub struct SpannerResult {
    /// Deduplicated undirected edges `[u, v]` (`u < v`) sorted by ascending `(weight, u, v)`.
    pub edges: Vec<[PointId; 2]>,
    /// Edge lengths matching `edges` one-to-one.
    pub weights: Vec<Distance>,
    /// Certified worst-case stretch bound $(s + 4) / (s - 4)$ when $s > 4$, else `f64::INFINITY`.
    pub stretch: f64,
}

/// Approximate diameter and farthest-pair estimate extracted from a WSPD.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiameterResult {
    /// Representative farthest pair `[u, v]` (`u <= v`).
    pub pair: [PointId; 2],
    /// Exact metric distance $d(u, v)$ (a valid lower bound on true diameter $D$).
    pub distance: Distance,
    /// Certified upper bound $\max_{(A, B) \in \mathcal{W}} d_{\max}(A, B) \ge D$.
    pub upper_bound: Distance,
    /// Certified approximation ratio $1 - 4/s$ when $s > 4$, else `0.0`.
    pub approx_ratio: f64,
}

/// Well-Separated Pair Decomposition (WSPD) stored as flat node-pair indices over a [`WspdTree`].
#[derive(Debug, Clone, PartialEq)]
pub struct Wspd {
    s: f64,
    n_points: usize,
    pairs: Vec<[NodeId; 2]>,
    duplicate_leaves: Vec<NodeId>,
}

impl Wspd {
    /// Constructs an $s$-WSPD over `tree` using Callahan–Kosaraju's iterative `find_pairs`.
    ///
    /// # Errors
    /// Returns [`TreeError::InvalidParameter`] if `s` is not finite or `s <= 0.0`.
    pub fn build<T: WspdTree>(tree: &T, s: f64) -> Result<Self, TreeError> {
        if !s.is_finite() || s <= 0.0 {
            return Err(TreeError::InvalidParameter(format!(
                "separation factor s must be finite and > 0, got {s}"
            )));
        }
        let n_points = tree.num_points();
        let n_nodes = tree.num_nodes();
        if n_points <= 1 || n_nodes == 0 {
            return Ok(Self {
                s,
                n_points,
                pairs: Vec::new(),
                duplicate_leaves: Vec::new(),
            });
        }

        let mut pairs = Vec::with_capacity(n_points.saturating_mul(4));
        let mut duplicate_leaves = Vec::new();
        let mut stack: Vec<(NodeId, NodeId)> = Vec::with_capacity(128);
        let mut children_u: Vec<NodeId> = Vec::with_capacity(8);
        let mut children_v: Vec<NodeId> = Vec::with_capacity(8);

        // Seed `find_pairs` with all unordered child pairs of every internal node.
        for nid in 0..n_nodes as NodeId {
            if tree.is_leaf(nid) {
                if tree.num_descendants(nid) >= 2 {
                    duplicate_leaves.push(nid);
                }
                continue;
            }
            children_u.clear();
            tree.children(nid, &mut children_u);
            for i in 0..children_u.len() {
                for j in (i + 1)..children_u.len() {
                    stack.push((children_u[i], children_u[j]));
                }
            }
        }

        while let Some((u, v)) = stack.pop() {
            let u_leaf = tree.is_leaf(u);
            let v_leaf = tree.is_leaf(v);
            if (u_leaf && v_leaf) || tree.is_well_separated(u, v, s) {
                let (lo, hi) = if u < v { (u, v) } else { (v, u) };
                pairs.push([lo, hi]);
                continue;
            }
            let expand_u = if u_leaf {
                false
            } else if v_leaf {
                true
            } else {
                let mu = tree.split_measure(u);
                let mv = tree.split_measure(v);
                mu > mv || (mu == mv && tree.num_descendants(u) >= tree.num_descendants(v))
            };
            if expand_u {
                children_u.clear();
                tree.children(u, &mut children_u);
                for &c in children_u.iter().rev() {
                    stack.push((c, v));
                }
            } else {
                children_v.clear();
                tree.children(v, &mut children_v);
                for &c in children_v.iter().rev() {
                    stack.push((u, c));
                }
            }
        }

        Ok(Self {
            s,
            n_points,
            pairs,
            duplicate_leaves,
        })
    }

    /// Returns the separation factor $s > 0$.
    #[inline]
    #[must_use]
    pub fn separation(&self) -> f64 {
        self.s
    }

    /// Returns the number of indexed points.
    #[inline]
    #[must_use]
    pub fn num_points(&self) -> usize {
        self.n_points
    }

    /// Returns the number of well-separated node pairs $m = |\mathcal{W}|$.
    #[inline]
    #[must_use]
    pub fn num_pairs(&self) -> usize {
        self.pairs.len()
    }

    /// Returns the slice of canonical node pairs `[u, v]` (`u < v`).
    #[inline]
    #[must_use]
    pub fn pairs(&self) -> &[[NodeId; 2]] {
        &self.pairs
    }

    /// Returns leaf node IDs containing two or more coincident (zero-distance) points.
    #[inline]
    #[must_use]
    pub fn duplicate_leaves(&self) -> &[NodeId] {
        &self.duplicate_leaves
    }

    /// Materializes representative edges `[rep(u), rep(v)]` and their distances for every pair.
    #[must_use]
    pub fn representative_edges<T: WspdTree>(
        &self,
        tree: &T,
    ) -> (Vec<[PointId; 2]>, Vec<Distance>) {
        let mut edges = Vec::with_capacity(self.pairs.len());
        let mut weights = Vec::with_capacity(self.pairs.len());
        for &[u, v] in &self.pairs {
            let pu = tree.representative(u);
            let pv = tree.representative(v);
            let d = tree.point_distance(pu, tree, pv);
            let (lo, hi) = if pu < pv { (pu, pv) } else { (pv, pu) };
            edges.push([lo, hi]);
            weights.push(d);
        }
        (edges, weights)
    }

    /// Verifies separation bounds and (for $n \le 256$) exact partition of all $\binom{n}{2}$ pairs.
    pub fn verify_invariants<T: WspdTree>(&self, tree: &T) -> Result<(), TreeError> {
        let tol = 1e-10;
        for &(pair_idx, &[u, v]) in &self.pairs.iter().enumerate().collect::<Vec<_>>() {
            if u == v {
                return Err(TreeError::InvalidParameter(format!(
                    "WSPD pair {pair_idx} contains identical nodes {u}"
                )));
            }
            let r = tree.enclosing_radius(u).max(tree.enclosing_radius(v));
            let dc = tree.center_distance(u, v);
            if dc + tol * (1.0 + dc) < (self.s + 2.0) * r {
                return Err(TreeError::InvalidParameter(format!(
                    "WSPD pair {pair_idx} ({u}, {v}) violates separation: dc={dc} < ({}+2)*{r}",
                    self.s
                )));
            }
        }
        if self.n_points <= 256 && self.n_points >= 2 {
            let n = self.n_points;
            let mut covered = vec![0u32; n * n];
            for &leaf in &self.duplicate_leaves {
                let pts = tree.point_slice(leaf);
                for i in 0..pts.len() {
                    for j in (i + 1)..pts.len() {
                        let [lo, hi] = ordered_pair(pts[i], pts[j]);
                        covered[lo as usize * n + hi as usize] += 1;
                    }
                }
            }
            for &[u, v] in &self.pairs {
                for &p in tree.point_slice(u) {
                    for &q in tree.point_slice(v) {
                        let [lo, hi] = ordered_pair(p, q);
                        covered[lo as usize * n + hi as usize] += 1;
                    }
                }
            }
            for i in 0..n {
                for j in (i + 1)..n {
                    let count = covered[i * n + j];
                    if count != 1 {
                        return Err(TreeError::InvalidParameter(format!(
                            "unordered pair ({i}, {j}) covered {count} times instead of 1"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// Computes the exact closest pair of distinct points (requires $s > 2$).
    pub fn closest_pair<T: WspdTree>(
        &self,
        tree: &T,
    ) -> Result<Option<([PointId; 2], Distance)>, TreeError> {
        if self.n_points < 2 {
            return Ok(None);
        }
        if self.s <= 2.0 {
            return Err(TreeError::InvalidParameter(format!(
                "closest_pair requires separation s > 2, got {}",
                self.s
            )));
        }
        // Any zero-radius duplicate leaf immediately gives an exact zero-distance closest pair.
        let mut best: Option<([PointId; 2], Distance)> = None;
        for &leaf in &self.duplicate_leaves {
            let pts = tree.point_slice(leaf);
            if pts.len() >= 2 {
                let mut smallest = [pts[0], pts[1]];
                let mut a = PointId::MAX;
                let mut b = PointId::MAX;
                for &id in pts {
                    if id < a {
                        b = a;
                        a = id;
                    } else if id < b {
                        b = id;
                    }
                }
                smallest[0] = a;
                smallest[1] = b;
                let cand = (smallest, 0.0);
                best = Some(match best {
                    None => cand,
                    Some(prev) => {
                        if cand.0 < prev.0 {
                            cand
                        } else {
                            prev
                        }
                    }
                });
            }
        }
        if best.is_some() {
            return Ok(best);
        }

        // For s > 2, the closest pair is guaranteed to be a singleton-singleton WSPD pair.
        for &[u, v] in &self.pairs {
            if tree.num_descendants(u) == 1 && tree.num_descendants(v) == 1 {
                let pu = tree.point_slice(u)[0];
                let pv = tree.point_slice(v)[0];
                let d = tree.point_distance(pu, tree, pv);
                let pair = ordered_pair(pu, pv);
                let better = match best {
                    None => true,
                    Some((bp, bd)) => d < bd || (d.to_bits() == bd.to_bits() && pair < bp),
                };
                if better {
                    best = Some((pair, d));
                }
            }
        }
        Ok(best)
    }

    /// Computes the exact $k$ closest unordered pairs of points using best-first WSPD refinement.
    #[must_use]
    pub fn k_closest_pairs<T: WspdTree>(
        &self,
        tree: &T,
        k: usize,
    ) -> Vec<([PointId; 2], Distance)> {
        if k == 0 || self.n_points < 2 {
            return Vec::new();
        }
        let max_pairs = self.n_points.saturating_mul(self.n_points - 1) / 2;
        let target = k.min(max_pairs);
        let mut out: Vec<([PointId; 2], Distance)> = Vec::with_capacity(target);

        // Emit zero-distance intra-leaf pairs first (sorted deterministically).
        if !self.duplicate_leaves.is_empty() {
            let mut dup_pairs = Vec::new();
            for &leaf in &self.duplicate_leaves {
                let mut pts = tree.point_slice(leaf).to_vec();
                pts.sort_unstable();
                for i in 0..pts.len() {
                    for j in (i + 1)..pts.len() {
                        dup_pairs.push([pts[i], pts[j]]);
                    }
                }
            }
            dup_pairs.sort_unstable();
            for pair in dup_pairs.into_iter().take(target) {
                out.push((pair, 0.0));
            }
            if out.len() == target {
                return out;
            }
        }

        // Min-heap over both unexpanded node pairs (u, v) and resolved point pairs (p, q).
        let mut heap: BinaryHeap<PairHeapItem> = BinaryHeap::with_capacity(self.pairs.len());
        for &[u, v] in &self.pairs {
            let lb = tree.min_distance(u, tree, v);
            heap.push(PairHeapItem::node_pair(lb, u, v));
        }

        let mut children_buf: Vec<NodeId> = Vec::with_capacity(8);
        while out.len() < target {
            let Some(item) = heap.pop() else {
                break;
            };
            if item.is_point_pair {
                out.push(([item.a, item.b], item.dist));
                continue;
            }
            let (u, v) = (item.a, item.b);
            let u_leaf = tree.is_leaf(u);
            let v_leaf = tree.is_leaf(v);
            if u_leaf && v_leaf {
                for &p in tree.point_slice(u) {
                    for &q in tree.point_slice(v) {
                        let d = tree.point_distance(p, tree, q);
                        let [lo, hi] = ordered_pair(p, q);
                        heap.push(PairHeapItem::point_pair(d, lo, hi));
                    }
                }
                continue;
            }
            let expand_u = if u_leaf {
                false
            } else if v_leaf {
                true
            } else {
                let mu = tree.split_measure(u);
                let mv = tree.split_measure(v);
                mu > mv || (mu == mv && tree.num_descendants(u) >= tree.num_descendants(v))
            };
            children_buf.clear();
            if expand_u {
                tree.children(u, &mut children_buf);
                for &c in &children_buf {
                    let lb = tree.min_distance(c, tree, v);
                    heap.push(PairHeapItem::node_pair(lb, c, v));
                }
            } else {
                tree.children(v, &mut children_buf);
                for &c in &children_buf {
                    let lb = tree.min_distance(u, tree, c);
                    heap.push(PairHeapItem::node_pair(lb, u, c));
                }
            }
        }
        out
    }

    /// Extracts the representative geometric $t$-spanner graph of this WSPD.
    ///
    /// When $s > 4$, the returned graph is a certified $t$-spanner with
    /// $t = (s + 4) / (s - 4)$.
    #[must_use]
    pub fn spanner<T: WspdTree>(&self, tree: &T) -> SpannerResult {
        let stretch = if self.s > 4.0 {
            (self.s + 4.0) / (self.s - 4.0)
        } else {
            f64::INFINITY
        };
        if self.n_points <= 1 {
            return SpannerResult {
                edges: Vec::new(),
                weights: Vec::new(),
                stretch,
            };
        }
        let mut raw: Vec<(Distance, PointId, PointId)> =
            Vec::with_capacity(self.pairs.len() + self.n_points);
        for &leaf in &self.duplicate_leaves {
            let pts = tree.point_slice(leaf);
            if pts.len() >= 2 {
                let hub = pts[0];
                for &p in &pts[1..] {
                    let [lo, hi] = ordered_pair(hub, p);
                    raw.push((0.0, lo, hi));
                }
            }
        }
        for &[u, v] in &self.pairs {
            let pu = tree.representative(u);
            let pv = tree.representative(v);
            let d = tree.point_distance(pu, tree, pv);
            let [lo, hi] = ordered_pair(pu, pv);
            raw.push((d, lo, hi));
        }
        raw.sort_unstable_by(|a, b| {
            a.1.cmp(&b.1)
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.0.total_cmp(&b.0))
        });
        raw.dedup_by(|a, b| a.1 == b.1 && a.2 == b.2);
        raw.sort_unstable_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        let edges = raw.iter().map(|&(_, u, v)| [u, v]).collect();
        let weights = raw.iter().map(|&(w, _, _)| w).collect();
        SpannerResult {
            edges,
            weights,
            stretch,
        }
    }

    /// Computes a $(1 - 4/s)$-approximate diameter and certified upper bound in $O(|\mathcal{W}|)$ time.
    #[must_use]
    pub fn diameter<T: WspdTree>(&self, tree: &T) -> DiameterResult {
        let approx_ratio = if self.s > 4.0 {
            1.0 - 4.0 / self.s
        } else {
            0.0
        };
        if self.n_points == 0 {
            return DiameterResult {
                pair: [0, 0],
                distance: 0.0,
                upper_bound: 0.0,
                approx_ratio,
            };
        }
        if self.n_points == 1 || self.pairs.is_empty() {
            let p0 = if self.n_points >= 2 { 1 } else { 0 };
            return DiameterResult {
                pair: [0, p0],
                distance: 0.0,
                upper_bound: 0.0,
                approx_ratio,
            };
        }

        let mut best_pair = [0u32, 0u32];
        let mut best_dist = -1.0_f64;
        let mut upper_bound = 0.0_f64;
        for &[u, v] in &self.pairs {
            let pu = tree.representative(u);
            let pv = tree.representative(v);
            let d = tree.point_distance(pu, tree, pv);
            let pair = ordered_pair(pu, pv);
            if d > best_dist || (d.to_bits() == best_dist.to_bits() && pair < best_pair) {
                best_dist = d;
                best_pair = pair;
            }
            let ub = tree.max_distance(u, tree, v);
            if ub > upper_bound {
                upper_bound = ub;
            }
        }
        DiameterResult {
            pair: best_pair,
            distance: best_dist.max(0.0),
            upper_bound: upper_bound.max(best_dist.max(0.0)),
            approx_ratio,
        }
    }

    /// Computes exact (`approx = false`) or $(1 + 2/s)$-approximate (`approx = true`)
    /// all-nearest neighbors (1-NN excluding self) using this WSPD (requires $s > 2$).
    pub fn all_nearest_neighbors<T: WspdTree>(
        &self,
        tree: &T,
        approx: bool,
    ) -> Result<KnnResult, TreeError> {
        let n = self.n_points;
        if n <= 1 {
            return Ok(KnnResult {
                num_queries: n,
                k: 0,
                indices: Vec::new(),
                distances: Vec::new(),
            });
        }
        if self.s <= 2.0 {
            return Err(TreeError::InvalidParameter(format!(
                "all_nearest_neighbors requires separation s > 2, got {}",
                self.s
            )));
        }

        let mut best_dist = vec![f64::INFINITY; n];
        let mut best_id = vec![PointId::MAX; n];
        let mut leaf_of_point = vec![NULL_NODE; n];
        let mut candidates: Vec<Vec<NodeId>> = if approx {
            Vec::new()
        } else {
            vec![Vec::new(); n]
        };

        // Handle coincident points inside duplicate leaves directly (exact distance 0.0).
        for &leaf in &self.duplicate_leaves {
            let pts = tree.point_slice(leaf);
            if pts.len() >= 2 {
                let mut min1 = PointId::MAX;
                let mut min2 = PointId::MAX;
                for &p in pts {
                    if p < min1 {
                        min2 = min1;
                        min1 = p;
                    } else if p < min2 {
                        min2 = p;
                    }
                }
                for &p in pts {
                    best_dist[p as usize] = 0.0;
                    best_id[p as usize] = if p == min1 { min2 } else { min1 };
                    leaf_of_point[p as usize] = leaf;
                }
            }
        }

        // Single linear pass over WSPD pairs: for s > 2, every point's exact 1-NN belongs to
        // some pair ({p}, v) where the side containing p is a singleton.
        for &[u, v] in &self.pairs {
            if tree.num_descendants(u) == 1 {
                let p = tree.point_slice(u)[0];
                let pu = p as usize;
                leaf_of_point[pu] = u;
                let rep = tree.representative(v);
                let d = tree.point_distance(p, tree, rep);
                if d < best_dist[pu]
                    || (d.to_bits() == best_dist[pu].to_bits() && rep < best_id[pu])
                {
                    best_dist[pu] = d;
                    best_id[pu] = rep;
                }
                if !approx && (!tree.is_leaf(v) || tree.num_descendants(v) > 1) {
                    candidates[pu].push(v);
                }
            }
            if tree.num_descendants(v) == 1 {
                let p = tree.point_slice(v)[0];
                let pv = p as usize;
                leaf_of_point[pv] = v;
                let rep = tree.representative(u);
                let d = tree.point_distance(p, tree, rep);
                if d < best_dist[pv]
                    || (d.to_bits() == best_dist[pv].to_bits() && rep < best_id[pv])
                {
                    best_dist[pv] = d;
                    best_id[pv] = rep;
                }
                if !approx && (!tree.is_leaf(u) || tree.num_descendants(u) > 1) {
                    candidates[pv].push(u);
                }
            }
        }

        if !approx {
            let mut stack: Vec<NodeId> = Vec::with_capacity(64);
            let mut child_buf: Vec<NodeId> = Vec::with_capacity(8);
            for p in 0..n {
                if best_dist[p] == 0.0 || candidates[p].is_empty() {
                    continue;
                }
                let p_leaf = leaf_of_point[p];
                let pid = p as PointId;
                stack.clear();
                for &cand in &candidates[p] {
                    if tree.min_distance(p_leaf, tree, cand) <= best_dist[p] {
                        stack.push(cand);
                    }
                }
                while let Some(node) = stack.pop() {
                    if tree.min_distance(p_leaf, tree, node) > best_dist[p] {
                        continue;
                    }
                    if tree.is_leaf(node) {
                        for &q in tree.point_slice(node) {
                            if q == pid {
                                continue;
                            }
                            let d = tree.point_distance(pid, tree, q);
                            if d < best_dist[p]
                                || (d.to_bits() == best_dist[p].to_bits() && q < best_id[p])
                            {
                                best_dist[p] = d;
                                best_id[p] = q;
                            }
                        }
                    } else {
                        child_buf.clear();
                        tree.children(node, &mut child_buf);
                        for &c in &child_buf {
                            if tree.min_distance(p_leaf, tree, c) <= best_dist[p] {
                                stack.push(c);
                            }
                        }
                    }
                }
            }
        }

        Ok(KnnResult {
            num_queries: n,
            k: 1,
            indices: best_id,
            distances: best_dist,
        })
    }

    /// Extracts an approximate (`MstMethod::Approx`, certified $(1 + 4/s)$-approximate) or
    /// exact (`MstMethod::Bcp`, bichromatic closest pair per pair) minimum spanning tree
    /// from this WSPD (requires $s > 2$).
    pub fn mst<T: WspdTree>(&self, tree: &T, method: MstMethod) -> Result<MstResult, TreeError> {
        if self.n_points <= 1 {
            return Ok(MstResult::empty());
        }
        if self.s <= 2.0 {
            return Err(TreeError::InvalidParameter(format!(
                "WSPD mst requires separation s > 2, got {}",
                self.s
            )));
        }

        let mut cand_edges: Vec<(Distance, PointId, PointId)> =
            Vec::with_capacity(self.pairs.len() + self.n_points);
        let mut base_cases = 0u64;
        let mut node_scores = 0u64;
        let mut prunes = 0u64;

        for &leaf in &self.duplicate_leaves {
            let pts = tree.point_slice(leaf);
            if pts.len() >= 2 {
                let hub = pts[0];
                for &p in &pts[1..] {
                    let [lo, hi] = ordered_pair(hub, p);
                    cand_edges.push((0.0, lo, hi));
                }
            }
        }

        match method {
            MstMethod::Approx => {
                for &[u, v] in &self.pairs {
                    let pu = tree.representative(u);
                    let pv = tree.representative(v);
                    let d = tree.point_distance(pu, tree, pv);
                    base_cases += 1;
                    let [lo, hi] = ordered_pair(pu, pv);
                    cand_edges.push((d, lo, hi));
                }
            }
            MstMethod::Bcp => {
                let mut heap: BinaryHeap<PairHeapItem> = BinaryHeap::with_capacity(64);
                let mut child_buf: Vec<NodeId> = Vec::with_capacity(8);
                for &[u, v] in &self.pairs {
                    let (d, pair, bc, ns, pr) =
                        bichromatic_closest_pair(tree, u, v, &mut heap, &mut child_buf);
                    base_cases += bc;
                    node_scores += ns;
                    prunes += pr;
                    cand_edges.push((d, pair[0], pair[1]));
                }
            }
        }

        cand_edges.sort_unstable_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });

        let mut dsu = DisjointSet::new(self.n_points);
        let mut edges = Vec::with_capacity(self.n_points - 1);
        let mut weights = Vec::with_capacity(self.n_points - 1);
        for (w, u, v) in cand_edges {
            if dsu.union(u, v) {
                edges.push([u, v]);
                weights.push(w);
                if edges.len() == self.n_points - 1 {
                    break;
                }
            }
        }

        Ok(MstResult {
            edges,
            weights,
            stats: TraversalStats {
                base_cases,
                node_scores,
                prunes,
                rounds: 1,
            },
        })
    }
}

/// Computes the exact bichromatic closest pair between subtrees `u` and `v` via best-first search.
fn bichromatic_closest_pair<T: WspdTree>(
    tree: &T,
    u: NodeId,
    v: NodeId,
    heap: &mut BinaryHeap<PairHeapItem>,
    child_buf: &mut Vec<NodeId>,
) -> (Distance, [PointId; 2], u64, u64, u64) {
    let rep_u = tree.representative(u);
    let rep_v = tree.representative(v);
    let mut best_dist = tree.point_distance(rep_u, tree, rep_v);
    let mut best_pair = ordered_pair(rep_u, rep_v);
    let mut base_cases = 1u64;
    let mut node_scores = 0u64;
    let mut prunes = 0u64;

    if tree.num_descendants(u) == 1 && tree.num_descendants(v) == 1 {
        return (best_dist, best_pair, base_cases, node_scores, prunes);
    }

    heap.clear();
    let root_lb = tree.min_distance(u, tree, v);
    node_scores += 1;
    if root_lb > best_dist {
        return (best_dist, best_pair, base_cases, node_scores, prunes + 1);
    }
    heap.push(PairHeapItem::node_pair(root_lb, u, v));

    while let Some(item) = heap.pop() {
        if item.dist > best_dist {
            prunes += 1 + heap.len() as u64;
            break;
        }
        let (a, b) = (item.a, item.b);
        let a_leaf = tree.is_leaf(a);
        let b_leaf = tree.is_leaf(b);
        if a_leaf && b_leaf {
            for &p in tree.point_slice(a) {
                for &q in tree.point_slice(b) {
                    let d = tree.point_distance(p, tree, q);
                    base_cases += 1;
                    let pair = ordered_pair(p, q);
                    if d < best_dist || (d.to_bits() == best_dist.to_bits() && pair < best_pair) {
                        best_dist = d;
                        best_pair = pair;
                    }
                }
            }
            continue;
        }
        let expand_a = if a_leaf {
            false
        } else if b_leaf {
            true
        } else {
            let ma = tree.split_measure(a);
            let mb = tree.split_measure(b);
            ma > mb || (ma == mb && tree.num_descendants(a) >= tree.num_descendants(b))
        };
        child_buf.clear();
        if expand_a {
            tree.children(a, child_buf);
            for &c in child_buf.iter() {
                let lb = tree.min_distance(c, tree, b);
                node_scores += 1;
                if lb <= best_dist {
                    heap.push(PairHeapItem::node_pair(lb, c, b));
                } else {
                    prunes += 1;
                }
            }
        } else {
            tree.children(b, child_buf);
            for &c in child_buf.iter() {
                let lb = tree.min_distance(a, tree, c);
                node_scores += 1;
                if lb <= best_dist {
                    heap.push(PairHeapItem::node_pair(lb, a, c));
                } else {
                    prunes += 1;
                }
            }
        }
    }

    (best_dist, best_pair, base_cases, node_scores, prunes)
}

#[inline]
fn ordered_pair(a: PointId, b: PointId) -> [PointId; 2] {
    if a <= b { [a, b] } else { [b, a] }
}

/// Min-heap entry for best-first pair refinement (reversed ordering for `BinaryHeap`).
#[derive(Debug, Clone, Copy)]
struct PairHeapItem {
    dist: Distance,
    a: u32,
    b: u32,
    is_point_pair: bool,
}

impl PairHeapItem {
    #[inline]
    fn node_pair(lb: Distance, u: NodeId, v: NodeId) -> Self {
        Self {
            dist: lb,
            a: u,
            b: v,
            is_point_pair: false,
        }
    }

    #[inline]
    fn point_pair(dist: Distance, p: PointId, q: PointId) -> Self {
        Self {
            dist,
            a: p,
            b: q,
            is_point_pair: true,
        }
    }
}

impl PartialEq for PairHeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits()
            && self.is_point_pair == other.is_point_pair
            && self.a == other.a
            && self.b == other.b
    }
}

impl Eq for PairHeapItem {}

impl PartialOrd for PairHeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for PairHeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reversed so BinaryHeap pops smallest distance first; on ties pop resolved point pairs
        // after unexpanded node pairs (or before if identical distance? Wait: popping node pairs
        // with equal lower bound first ensures no equal-distance pair with smaller IDs is skipped).
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| other.is_point_pair.cmp(&self.is_point_pair))
            .then_with(|| other.a.cmp(&self.a))
            .then_with(|| other.b.cmp(&self.b))
    }
}
