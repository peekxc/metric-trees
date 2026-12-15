//! Fast exact spanning trees via metric-agnostic Dual-Tree Borůvka.
//!
//! Implements the March, Ram, & Gray (KDD 2010) Dual-Tree Borůvka algorithm generically over
//! any [`MetricTree`] and any [`TreeMetric`] supplying point distances and sound node lower
//! bounds. Standard Euclidean/$L_p$/cover-tree MSTs use [`BaseTreeMetric`], while
//! density-weighted metrics such as [`MutualReachabilityTreeMetric`] plug in cleanly as
//! ordinary [`TreeMetric`] implementations.

use ndarray::ArrayView2;

use crate::dsu::DisjointSet;
use crate::dual_tree::{DualTreeRule, TraversalConfig, TraversalStats, traverse_dual};
use crate::metrics::{Metric, Precomputed};
use crate::tree::{BaseTreeMetric, MetricTree, TreeMetric, tree_postorder};
use crate::types::{Distance, NULL_NODE, NodeId, PointId, TreeError, ensure_all_finite};

/// Sentinel component ID indicating a node's descendants belong to two or more DSU components.
const UNMIXED: u32 = u32::MAX;

/// Canonical undirected minimum spanning tree output.
#[derive(Debug, Clone, PartialEq)]
pub struct EmstResult {
    /// Undirected tree edges `[u, v]` (`u < v`) sorted by ascending `(weight, u, v)`.
    pub edges: Vec<[PointId; 2]>,
    /// Edge weights matching `edges` one-to-one.
    pub weights: Vec<Distance>,
    /// Cumulative dual-tree traversal diagnostics across all Borůvka rounds.
    pub stats: TraversalStats,
}

impl EmstResult {
    /// Returns the empty spanning tree result for $n \le 1$.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            edges: Vec::new(),
            weights: Vec::new(),
            stats: TraversalStats::default(),
        }
    }

    /// Returns the total edge weight of the spanning tree.
    #[must_use]
    pub fn total_weight(&self) -> Distance {
        self.weights.iter().sum()
    }
}

/// Mutual-reachability [`TreeMetric`] instantiation for density-aware spanning trees.
///
/// Precomputes the minimum core distance per subtree in $O(n)$ so node-to-node lower bounds
/// $\max\{\min_{q \in u} c(q), \min_{r \in v} c(r), d_{\min}(u, v)\}$ evaluate in $O(1)$.
#[derive(Debug, Clone, PartialEq)]
pub struct MutualReachabilityTreeMetric {
    core_distances: Vec<Distance>,
    node_min_core: Vec<Distance>,
}

impl MutualReachabilityTreeMetric {
    /// Validates `core_distances` and caches per-node minimum core distances over `tree`.
    pub fn new<T: MetricTree>(tree: &T, core_distances: &[Distance]) -> Result<Self, TreeError> {
        let n = tree.num_points();
        if core_distances.len() != n {
            return Err(TreeError::InvalidParameter(format!(
                "core_distances length must equal n_points ({n}), got {}",
                core_distances.len()
            )));
        }
        ensure_all_finite(core_distances, "core_distances")?;
        if core_distances.iter().any(|&c| c < 0.0) {
            return Err(TreeError::InvalidParameter(
                "core_distances must be non-negative".to_string(),
            ));
        }
        let postorder = tree_postorder(tree);
        let node_min_core = compute_node_min_core(tree, &postorder, core_distances);
        Ok(Self {
            core_distances: core_distances.to_vec(),
            node_min_core,
        })
    }
}

impl<T: MetricTree> TreeMetric<T> for MutualReachabilityTreeMetric {
    #[inline]
    fn point_distance(&self, tree: &T, p: PointId, q: PointId) -> Distance {
        if p == q {
            return 0.0;
        }
        tree.point_distance(p, tree, q)
            .max(self.core_distances[p as usize])
            .max(self.core_distances[q as usize])
    }

    #[inline]
    fn min_node_distance(&self, tree: &T, q_node: NodeId, r_node: NodeId) -> Distance {
        tree.min_distance(q_node, tree, r_node)
            .max(self.node_min_core[q_node as usize])
            .max(self.node_min_core[r_node as usize])
    }
}

/// Computes the exact minimum spanning tree over `tree` under any [`TreeMetric`] `metric`.
pub fn dual_tree_emst_with_metric<T, D>(
    tree: &T,
    metric: &D,
    config: TraversalConfig,
) -> Result<EmstResult, TreeError>
where
    T: MetricTree,
    D: TreeMetric<T>,
{
    config.validate()?;
    let n = tree.num_points();
    if n <= 1 {
        return Ok(EmstResult::empty());
    }

    let postorder = tree_postorder(tree);
    let mut dsu = DisjointSet::new(n);
    let mut edges: Vec<[PointId; 2]> = Vec::with_capacity(n - 1);
    let mut weights: Vec<Distance> = Vec::with_capacity(n - 1);
    let mut total_stats = TraversalStats::default();

    let n_nodes = tree.num_nodes();
    let mut node_comp = vec![UNMIXED; n_nodes];
    let mut comp_best_dist = vec![f64::INFINITY; n];
    let mut comp_best_edge = vec![[NULL_NODE, NULL_NODE]; n];
    let mut node_bounds = vec![f64::INFINITY; n_nodes];
    let mut candidates: Vec<(Distance, PointId, PointId)> = Vec::new();
    let mut children_buf: Vec<NodeId> = Vec::with_capacity(8);

    while dsu.num_components() > 1 {
        refresh_node_components(tree, &postorder, &dsu, &mut node_comp, &mut children_buf);
        comp_best_dist.fill(f64::INFINITY);
        comp_best_edge.fill([NULL_NODE, NULL_NODE]);
        node_bounds.fill(f64::INFINITY);

        let mut rule = BoruvkaRule {
            tree,
            metric,
            dsu: &dsu,
            node_comp: &node_comp,
            comp_best_dist: &mut comp_best_dist,
            comp_best_edge: &mut comp_best_edge,
            node_bounds: &mut node_bounds,
            children_buf: &mut children_buf,
        };
        let round_stats = traverse_dual(tree, tree, &mut rule, config);
        total_stats.accumulate(round_stats);

        candidates.clear();
        for c in 0..n {
            let d = comp_best_dist[c];
            let [u, v] = comp_best_edge[c];
            if d.is_finite() && u != NULL_NODE && v != NULL_NODE {
                let (lo, hi) = if u < v { (u, v) } else { (v, u) };
                candidates.push((d, lo, hi));
            }
        }
        candidates.sort_unstable_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });

        let mut merged = 0usize;
        for &(w, u, v) in &candidates {
            if dsu.union(u, v) {
                edges.push([u, v]);
                weights.push(w);
                merged += 1;
            }
        }
        if merged == 0 {
            break;
        }
    }

    sort_mst_edges(&mut edges, &mut weights);
    Ok(EmstResult {
        edges,
        weights,
        stats: total_stats,
    })
}

/// Computes the exact minimum spanning tree of `tree` under its native metric via [`BaseTreeMetric`].
pub fn dual_tree_emst<T: MetricTree>(
    tree: &T,
    config: TraversalConfig,
) -> Result<EmstResult, TreeError> {
    dual_tree_emst_with_metric(tree, &BaseTreeMetric, config)
}

/// Computes the exact mutual-reachability MST via [`MutualReachabilityTreeMetric`].
pub fn dual_tree_mutual_reachability_emst<T: MetricTree>(
    tree: &T,
    core_distances: &[Distance],
    config: TraversalConfig,
) -> Result<EmstResult, TreeError> {
    let metric = MutualReachabilityTreeMetric::new(tree, core_distances)?;
    dual_tree_emst_with_metric(tree, &metric, config)
}

/// Reference exact MST via Prim's algorithm computing pairwise distances on demand ($O(n^2)$ time, $O(n)$ memory).
pub fn prim_emst_coords<M: Metric>(
    points: ArrayView2<'_, f64>,
    metric: &M,
) -> Result<EmstResult, TreeError> {
    let (n, d) = points.dim();
    if d == 0 {
        return Err(TreeError::InvalidParameter(
            "points must have at least 1 dimension".to_string(),
        ));
    }
    let coords: Vec<f64> = if let Some(s) = points.as_slice() {
        ensure_all_finite(s, "points")?;
        s.to_vec()
    } else {
        let mut buf = Vec::with_capacity(n * d);
        for row in points.rows() {
            for &v in row {
                if !v.is_finite() {
                    return Err(TreeError::NonFiniteValue(
                        "points contains NaN or infinite values".to_string(),
                    ));
                }
                buf.push(v);
            }
        }
        buf
    };
    Ok(run_prim(n, |i, j| {
        metric.distance(&coords[i * d..(i + 1) * d], &coords[j * d..(j + 1) * d])
    }))
}

/// Reference exact MST via Prim's algorithm over a precomputed finite distance matrix ($O(n^2)$ time & space).
pub fn prim_emst_precomputed(pre: &Precomputed) -> EmstResult {
    run_prim(pre.len(), |i, j| {
        pre.distance_ids(i as PointId, j as PointId)
    })
}

fn run_prim<F>(n: usize, dist_fn: F) -> EmstResult
where
    F: Fn(usize, usize) -> Distance,
{
    if n <= 1 {
        return EmstResult::empty();
    }
    let mut in_tree = vec![false; n];
    let mut min_dist = vec![f64::INFINITY; n];
    let mut parent = vec![NULL_NODE; n];
    let mut edges = Vec::with_capacity(n - 1);
    let mut weights = Vec::with_capacity(n - 1);
    let mut base_cases = 0u64;

    in_tree[0] = true;
    for v in 1..n {
        min_dist[v] = dist_fn(0, v);
        parent[v] = 0;
        base_cases += 1;
    }

    for _ in 1..n {
        let mut best_v = usize::MAX;
        let mut best_d = f64::INFINITY;
        for v in 0..n {
            if !in_tree[v] && min_dist[v] < best_d {
                best_d = min_dist[v];
                best_v = v;
            }
        }
        if best_v == usize::MAX || !best_d.is_finite() {
            break;
        }
        in_tree[best_v] = true;
        let p = parent[best_v];
        let v_id = best_v as PointId;
        let (u, v) = if p < v_id { (p, v_id) } else { (v_id, p) };
        edges.push([u, v]);
        weights.push(best_d);

        for w in 0..n {
            if !in_tree[w] {
                let d = dist_fn(best_v, w);
                base_cases += 1;
                if d < min_dist[w] {
                    min_dist[w] = d;
                    parent[w] = v_id;
                }
            }
        }
    }

    sort_mst_edges(&mut edges, &mut weights);
    EmstResult {
        edges,
        weights,
        stats: TraversalStats {
            base_cases,
            node_scores: 0,
            prunes: 0,
            rounds: 1,
        },
    }
}

fn compute_node_min_core<T: MetricTree>(
    tree: &T,
    postorder: &[NodeId],
    cores: &[Distance],
) -> Vec<Distance> {
    let mut min_core = vec![f64::INFINITY; tree.num_nodes()];
    let mut children = Vec::with_capacity(8);
    for &u in postorder {
        if tree.is_leaf(u) {
            let mut m = f64::INFINITY;
            for &pid in tree.point_slice(u) {
                m = m.min(cores[pid as usize]);
            }
            min_core[u as usize] = m;
        } else {
            children.clear();
            tree.children(u, &mut children);
            let mut m = f64::INFINITY;
            for &c in &children {
                m = m.min(min_core[c as usize]);
            }
            min_core[u as usize] = m;
        }
    }
    min_core
}

fn refresh_node_components<T: MetricTree>(
    tree: &T,
    postorder: &[NodeId],
    dsu: &DisjointSet,
    node_comp: &mut [u32],
    children: &mut Vec<NodeId>,
) {
    for &u in postorder {
        if tree.is_leaf(u) {
            let pts = tree.point_slice(u);
            let Some(&first) = pts.first() else {
                node_comp[u as usize] = UNMIXED;
                continue;
            };
            let c0 = dsu.find_const(first);
            let same = pts[1..].iter().all(|&p| dsu.find_const(p) == c0);
            node_comp[u as usize] = if same { c0 } else { UNMIXED };
        } else {
            children.clear();
            tree.children(u, children);
            let first = node_comp[children[0] as usize];
            let same = first != UNMIXED
                && children[1..]
                    .iter()
                    .all(|&c| node_comp[c as usize] == first);
            node_comp[u as usize] = if same { first } else { UNMIXED };
        }
    }
}

fn sort_mst_edges(edges: &mut Vec<[PointId; 2]>, weights: &mut Vec<Distance>) {
    let mut zipped: Vec<(Distance, PointId, PointId)> = edges
        .iter()
        .zip(weights.iter())
        .map(|(&[u, v], &w)| (w, u, v))
        .collect();
    zipped.sort_unstable_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    edges.clear();
    weights.clear();
    for (w, u, v) in zipped {
        edges.push([u, v]);
        weights.push(w);
    }
}

struct BoruvkaRule<'a, T: MetricTree, D: TreeMetric<T>> {
    tree: &'a T,
    metric: &'a D,
    dsu: &'a DisjointSet,
    node_comp: &'a [u32],
    comp_best_dist: &'a mut [Distance],
    comp_best_edge: &'a mut [[PointId; 2]],
    node_bounds: &'a mut [Distance],
    children_buf: &'a mut Vec<NodeId>,
}

impl<T: MetricTree, D: TreeMetric<T>> BoruvkaRule<'_, T, D> {
    #[inline]
    fn current_q_bound(&self, q_node: NodeId) -> Distance {
        let qc = self.node_comp[q_node as usize];
        if qc != UNMIXED {
            self.comp_best_dist[qc as usize]
        } else {
            self.node_bounds[q_node as usize]
        }
    }

    fn tighten_q_bounds(&mut self, q_leaf: NodeId) {
        let mut leaf_max = 0.0_f64;
        for &p in self.tree.point_slice(q_leaf) {
            let cp = self.dsu.find_const(p) as usize;
            leaf_max = leaf_max.max(self.comp_best_dist[cp]);
        }
        if leaf_max >= self.node_bounds[q_leaf as usize] {
            return;
        }
        self.node_bounds[q_leaf as usize] = leaf_max;

        let mut curr = self.tree.parent(q_leaf);
        while curr != NULL_NODE {
            self.children_buf.clear();
            self.tree.children(curr, self.children_buf);
            let mut parent_max = 0.0_f64;
            for &c in self.children_buf.iter() {
                parent_max = parent_max.max(self.current_q_bound(c));
            }
            if parent_max >= self.node_bounds[curr as usize] {
                break;
            }
            self.node_bounds[curr as usize] = parent_max;
            curr = self.tree.parent(curr);
        }
    }

    #[inline]
    fn consider_edge(&mut self, cp: usize, u: PointId, v: PointId, dist: Distance) {
        let cur_d = self.comp_best_dist[cp];
        let (lo, hi) = if u < v { (u, v) } else { (v, u) };
        let better = match dist.total_cmp(&cur_d) {
            std::cmp::Ordering::Less => true,
            std::cmp::Ordering::Equal => {
                let [bu, bv] = self.comp_best_edge[cp];
                (lo, hi) < (bu, bv)
            }
            std::cmp::Ordering::Greater => false,
        };
        if better {
            self.comp_best_dist[cp] = dist;
            self.comp_best_edge[cp] = [lo, hi];
        }
    }
}

impl<T: MetricTree, D: TreeMetric<T>> DualTreeRule for BoruvkaRule<'_, T, D> {
    #[inline]
    fn base_case(&mut self, q_pt: PointId, r_pt: PointId) -> Distance {
        let cp = self.dsu.find_const(q_pt);
        let cr = self.dsu.find_const(r_pt);
        if cp == cr {
            return f64::INFINITY;
        }
        let d = self.metric.point_distance(self.tree, q_pt, r_pt);
        self.consider_edge(cp as usize, q_pt, r_pt, d);
        self.consider_edge(cr as usize, q_pt, r_pt, d);
        d
    }

    fn eval_leaf_pair(&mut self, q_node: NodeId, r_node: NodeId) -> u64 {
        let q_pts = self.tree.point_slice(q_node);
        let r_pts = self.tree.point_slice(r_node);
        let mut count = 0u64;
        for &qp in q_pts {
            let cp = self.dsu.find_const(qp);
            for &rp in r_pts {
                if self.dsu.find_const(rp) == cp {
                    continue;
                }
                self.base_case(qp, rp);
                count += 1;
            }
        }
        self.tighten_q_bounds(q_node);
        count
    }

    #[inline]
    fn score(&mut self, q_node: NodeId, r_node: NodeId) -> Distance {
        let qc = self.node_comp[q_node as usize];
        if qc != UNMIXED && qc == self.node_comp[r_node as usize] {
            return f64::INFINITY;
        }
        let d_min = self.metric.min_node_distance(self.tree, q_node, r_node);
        let bound = self.current_q_bound(q_node);
        if d_min > bound { f64::INFINITY } else { d_min }
    }

    #[inline]
    fn rescore(&mut self, q_node: NodeId, r_node: NodeId, old_score: Distance) -> Distance {
        let qc = self.node_comp[q_node as usize];
        if qc != UNMIXED && qc == self.node_comp[r_node as usize] {
            return f64::INFINITY;
        }
        let bound = self.current_q_bound(q_node);
        if old_score > bound {
            f64::INFINITY
        } else {
            old_score
        }
    }
}
