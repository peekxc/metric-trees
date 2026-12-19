//! Generic Curtin–March–Ram–Gray dual-tree traversal engine and exact spatial algorithms.
//!
//! A dual-tree algorithm is specified orthogonally by a query [`crate::tree::MetricTree`],
//! a reference [`crate::tree::MetricTree`], a [`TraversalOrder`], and a [`DualTreeRule`].

pub mod barnes_hut;
pub mod knn;
pub mod mst;
pub mod radius;
pub mod traverser;

pub use barnes_hut::{
    BarnesHutStats, CauchyKernel, CellSummary, CentroidSummary, GaussianKernel,
    InverseDistanceKernel, InverseSquareKernel, KernelSum, LaplaceKernel, LogarithmicKernel,
    Matern32Kernel, QuadraticSummary, ScalarCauchyKernel, build_summaries, evaluate_barnes_hut,
    evaluate_direct,
};
pub use knn::dual_tree_knn;
pub use mst::{
    MstResult, MutualReachabilityTreeMetric, dual_tree_mst, dual_tree_mst_with_metric,
    dual_tree_mutual_reachability_mst, prim_mst_coords, prim_mst_precomputed,
};
pub use radius::dual_tree_radius;
pub use traverser::traverse_dual;

use crate::types::{Distance, NodeId, PointId, TreeError};

/// Node-pair visit order used by the generic dual-tree traverser.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TraversalOrder {
    /// Depth-first traversal exploring lower-scored child pairs first (lowest memory).
    #[default]
    DepthFirst,
    /// Priority-queue traversal always expanding the globally lowest-scored node pair.
    BestFirst,
    /// Level-synchronous breadth-first traversal (natural for hierarchical metric trees).
    BreadthFirst,
}

impl TraversalOrder {
    /// Parses a canonical traversal-order name (`"dfs"`, `"best_first"`, or `"bfs"`).
    pub fn from_name(name: &str) -> Result<Self, TreeError> {
        match name {
            "dfs" | "depth_first" => Ok(Self::DepthFirst),
            "best_first" | "priority" => Ok(Self::BestFirst),
            "bfs" | "breadth_first" => Ok(Self::BreadthFirst),
            other => Err(TreeError::InvalidParameter(format!(
                "traversal must be 'dfs', 'best_first', or 'bfs', got '{other}'"
            ))),
        }
    }

    /// Returns the canonical string identifier for this traversal order.
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::DepthFirst => "dfs",
            Self::BestFirst => "best_first",
            Self::BreadthFirst => "bfs",
        }
    }
}

/// Configuration controlling dual-tree traversal order, pruning, and approximation tolerance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TraversalConfig {
    /// Order in which node pairs are expanded.
    pub order: TraversalOrder,
    /// Whether subtree pruning rules are active (disable only for soundness verification).
    pub pruning: bool,
    /// Optional relative approximation factor $\epsilon \ge 0$ (`0.0` guarantees exact results).
    pub eps: Distance,
    /// When true and query/reference point sets share indices, ignore `(i, i)` self pairs.
    pub exclude_self: bool,
}

impl Default for TraversalConfig {
    fn default() -> Self {
        Self {
            order: TraversalOrder::DepthFirst,
            pruning: true,
            eps: 0.0,
            exclude_self: false,
        }
    }
}

impl TraversalConfig {
    /// Validates `eps` is finite and non-negative.
    pub fn validate(&self) -> Result<(), TreeError> {
        if !self.eps.is_finite() || self.eps < 0.0 {
            return Err(TreeError::InvalidParameter(format!(
                "eps must be finite and non-negative, got {}",
                self.eps
            )));
        }
        Ok(())
    }
}

/// Diagnostic counters recorded during a dual-tree traversal.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TraversalStats {
    /// Number of pairwise point-to-point distance evaluations performed.
    pub base_cases: u64,
    /// Number of node-pair score evaluations performed.
    pub node_scores: u64,
    /// Number of node pairs pruned without descending further.
    pub prunes: u64,
    /// Number of outer traversal rounds (1 for k-NN / radius; Borůvka rounds for MST).
    pub rounds: u32,
}

impl TraversalStats {
    /// Accumulates another traversal's counters into `self`.
    pub fn accumulate(&mut self, other: Self) {
        self.base_cases += other.base_cases;
        self.node_scores += other.node_scores;
        self.prunes += other.prunes;
        self.rounds += other.rounds;
    }
}

/// Base-case and pruning interface defining a dual-tree algorithm.
pub trait DualTreeRule {
    /// Evaluates the pairwise base case between query point `q_pt` and reference point `r_pt`.
    fn base_case(&mut self, q_pt: PointId, r_pt: PointId) -> Distance;

    /// Evaluates all base cases between leaf nodes `q_node` and `r_node`, returning the
    /// number of point-to-point distance computations performed.
    fn eval_leaf_pair(&mut self, q_node: NodeId, r_node: NodeId) -> u64;

    /// Computes a priority score for node pair `(q_node, r_node)`.
    ///
    /// Returning `f64::INFINITY` instructs the traverser to prune the node pair immediately.
    fn score(&mut self, q_node: NodeId, r_node: NodeId) -> Distance;

    /// Re-checks a previously scored pair `(q_node, r_node)` against any tightened bounds
    /// right before expansion.
    fn rescore(&mut self, q_node: NodeId, r_node: NodeId, old_score: Distance) -> Distance {
        let _ = (q_node, r_node);
        old_score
    }

    /// Optional whole-subtree acceptance shortcut (for example, full ball containment in
    /// radius search or monopole approximation in Barnes-Hut).
    ///
    /// Returning `Some(base_cases)` records `base_cases` evaluations and skips descending
    /// into the children of `(q_node, r_node)`.
    fn try_accept(&mut self, _q_node: NodeId, _r_node: NodeId) -> Option<u64> {
        None
    }
}
