//! Lightweight, read-only structural snapshots for notebook visualization and WASM rendering.

use crate::types::NodeId;

/// Flat structural snapshot of a [`crate::kdtree::KdTree`] suitable for zero-duplication SVG/Canvas rendering.
#[derive(Debug, Clone, PartialEq)]
pub struct KdTreeStructure {
    /// Number of indexed points.
    pub n_points: usize,
    /// Ambient dimensionality.
    pub dim: usize,
    /// Number of nodes in the arena.
    pub n_nodes: usize,
    /// Maximum tree depth (0 for empty or single-root tree).
    pub height: u32,
    /// Left child node ID per node (`NULL_NODE` for leaves).
    pub left: Vec<NodeId>,
    /// Right child node ID per node (`NULL_NODE` for leaves).
    pub right: Vec<NodeId>,
    /// Parent node ID per node (`NULL_NODE` for root).
    pub parent: Vec<NodeId>,
    /// Depth per node (root at depth 0).
    pub depth: Vec<u32>,
    /// Number of points contained in each node's subtree.
    pub counts: Vec<u32>,
    /// Splitting coordinate axis per node (`u32::MAX` for leaves).
    pub split_dim: Vec<u32>,
    /// Splitting threshold value per node (`NaN` for leaves).
    pub split_val: Vec<f64>,
    /// Flat row-major `(n_nodes, dim)` lower bounding-box corners.
    pub aabb_mins: Vec<f64>,
    /// Flat row-major `(n_nodes, dim)` upper bounding-box corners.
    pub aabb_maxs: Vec<f64>,
    /// Flat row-major `(n_points, dim)` coordinates in caller input order.
    pub points: Vec<f64>,
}

/// Flat structural snapshot of a [`crate::covertree::CoverTree`] for SVG/Canvas rendering.
#[derive(Debug, Clone, PartialEq)]
pub struct CoverTreeStructure {
    /// Number of indexed points.
    pub n_points: usize,
    /// Ambient coordinate dimensionality (`0` for precomputed distance spaces).
    pub dim: usize,
    /// Number of logical cover nodes (one per unique metric location).
    pub n_nodes: usize,
    /// Scale base $b > 1$.
    pub base: f64,
    /// Representative caller point ID per logical node.
    pub point_ids: Vec<u32>,
    /// Parent logical node ID per node (`NULL_NODE` for root).
    pub parent: Vec<NodeId>,
    /// Scale level $i$ per logical node.
    pub level: Vec<i32>,
    /// Exact furthest descendant distance (`max_dist`) per logical node.
    pub max_dist: Vec<f64>,
    /// Descendant point count per logical node.
    pub counts: Vec<u32>,
    /// Flat row-major `(n_points, dim)` coordinates in caller order (empty when `dim == 0`).
    pub points: Vec<f64>,
}

/// Flat structural snapshot of a 2D [`crate::quadtree::QuadTree`] for SVG/Canvas rendering.
#[derive(Debug, Clone, PartialEq)]
pub struct QuadTreeStructure {
    /// Number of indexed 2D points.
    pub n_points: usize,
    /// Number of nodes in the arena.
    pub n_nodes: usize,
    /// Maximum depth of the quadtree.
    pub height: u32,
    /// Flat `(n_nodes, 4)` child node IDs (`NULL_NODE` for absent quadrants).
    pub children: Vec<NodeId>,
    /// Parent node ID per node (`NULL_NODE` for root).
    pub parent: Vec<NodeId>,
    /// Depth per node.
    pub depth: Vec<u32>,
    /// Descendant point count per node.
    pub counts: Vec<u32>,
    /// Flat `(n_nodes, 2)` square cell center coordinates.
    pub cell_centers: Vec<f64>,
    /// Square cell side length per node.
    pub cell_sides: Vec<f64>,
    /// Accumulated scalar weight per node.
    pub total_weight: Vec<f64>,
    /// Flat `(n_nodes, 2)` weighted centroid coordinates per node.
    pub centroids: Vec<f64>,
    /// Flat `(n_points, 2)` coordinates in caller input order.
    pub points: Vec<f64>,
    /// Per-point scalar weights in caller input order.
    pub weights: Vec<f64>,
}

/// Flat structural snapshot of a [`crate::segment_tree::SegmentTree`] for visualization.
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentTreeStructure {
    /// Number of elementary leaves (`n` for discrete arrays, `2 * m - 1` for endpoint trees).
    pub n: usize,
    /// Power-of-two padded leaf capacity.
    pub cap: usize,
    /// Canonical operation name (`"sum"`, `"min"`, `"max"`, `"argmin"`, `"argmax"`).
    pub op: String,
    /// Materialized leaf values of length `n`.
    pub values: Vec<f64>,
    /// Materialized aggregate values across the complete `2 * cap` heap (index 0 unused).
    pub tree_values: Vec<f64>,
    /// Sorted unique endpoints for endpoint-partitioned trees (empty for discrete arrays).
    pub endpoints: Vec<f64>,
    /// Flat `(n_active_intervals * 2)` endpoints `[lo, hi, ...]` for registered intervals.
    pub intervals: Vec<f64>,
}

/// Flat structural snapshot of an [`crate::segment_tree::IntervalTree`] for visualization.
#[derive(Debug, Clone, PartialEq)]
pub struct IntervalTreeStructure {
    /// Number of indexed closed intervals.
    pub n_intervals: usize,
    /// Sorted unique endpoints of length `n_endpoints`.
    pub endpoints: Vec<f64>,
    /// Flat `(n_intervals, 2)` interval endpoints `[low, high]` in input order.
    pub intervals: Vec<f64>,
    /// Number of canonical interval entries stored at each segment-tree node.
    pub node_counts: Vec<u32>,
    /// Optional 1D point coordinates attached to this interval index.
    pub points: Vec<f64>,
}

/// Flat structural snapshot of a 1D [`crate::btree::BTree`] for visualization.
#[derive(Debug, Clone, PartialEq)]
pub struct BTreeStructure {
    /// Number of stored `(key, value)` entries.
    pub n_entries: usize,
    /// Number of active nodes reachable from the root.
    pub n_nodes: usize,
    /// Branching order $B = 2t$.
    pub order: usize,
    /// Height of the tree (0 when empty or single leaf).
    pub height: u32,
    /// Parent BFS index per active node (`NULL_NODE` for root).
    pub parent: Vec<NodeId>,
    /// Depth per active node (root at depth 0).
    pub depth: Vec<u32>,
    /// Number of keys stored directly in each active node.
    pub key_counts: Vec<u32>,
    /// Total entries in each active node's subtree.
    pub subtree_sizes: Vec<u32>,
    /// Minimum key stored in each active node (`NaN` if empty).
    pub min_keys: Vec<f64>,
    /// Maximum key stored in each active node (`NaN` if empty).
    pub max_keys: Vec<f64>,
}

/// Flat structural snapshot of a [`crate::greedy_tree::GreedyTree`] for visualization.
#[derive(Debug, Clone, PartialEq)]
pub struct GreedyTreeStructure {
    /// Number of indexed points.
    pub n_points: usize,
    /// Ambient coordinate dimensionality (`0` for precomputed metric spaces).
    pub dim: usize,
    /// Number of nodes in the binary greedy tree arena (`2 * n_points - 1` when non-empty).
    pub n_nodes: usize,
    /// Maximum depth of the tree.
    pub height: u32,
    /// Left child node ID per node (`NULL_NODE` for leaves).
    pub left: Vec<NodeId>,
    /// Right child node ID per node (`NULL_NODE` for leaves).
    pub right: Vec<NodeId>,
    /// Parent node ID per node (`NULL_NODE` for root).
    pub parent: Vec<NodeId>,
    /// Depth per node.
    pub depth: Vec<u32>,
    /// Center caller point ID per node.
    pub centers: Vec<u32>,
    /// Exact covering ball radius per node.
    pub radii: Vec<f64>,
    /// Greedy permutation point ordering of length `n_points`.
    pub permutation: Vec<u32>,
    /// Nearest predecessor point ID per greedy-order position (`u32::MAX` for position 0).
    pub predecessors: Vec<u32>,
    /// Insertion radii along the greedy permutation (`inf` for position 0).
    pub insertion_radii: Vec<f64>,
    /// Flat `(n_points, dim)` coordinates in caller order (empty when `dim == 0`).
    pub points: Vec<f64>,
}

/// Flat structural snapshot of a Callahan–Kosaraju [`crate::split_tree::SplitTree`].
#[derive(Debug, Clone, PartialEq)]
pub struct SplitTreeStructure {
    /// Number of indexed points.
    pub n_points: usize,
    /// Ambient dimensionality.
    pub dim: usize,
    /// Number of nodes in the arena.
    pub n_nodes: usize,
    /// Maximum tree depth (0 for empty or single-root tree).
    pub height: u32,
    /// Left child node ID per node (`NULL_NODE` for leaves).
    pub left: Vec<NodeId>,
    /// Right child node ID per node (`NULL_NODE` for leaves).
    pub right: Vec<NodeId>,
    /// Parent node ID per node (`NULL_NODE` for root).
    pub parent: Vec<NodeId>,
    /// Depth per node (root at depth 0).
    pub depth: Vec<u32>,
    /// Number of points contained in each node's subtree.
    pub counts: Vec<u32>,
    /// Splitting coordinate axis per node (`u32::MAX` for leaves).
    pub split_dim: Vec<u32>,
    /// Splitting midpoint threshold per node (`NaN` for leaves).
    pub split_val: Vec<f64>,
    /// Longest bounding-box side length $L_{\max}(R(u))$ per node.
    pub max_side: Vec<f64>,
    /// Tight enclosing ball radius $\rho_u = \max_{p \in S_u} d(p, c_u)$ per node.
    pub radii: Vec<f64>,
    /// Flat row-major `(n_nodes, dim)` lower bounding-box corners.
    pub aabb_mins: Vec<f64>,
    /// Flat row-major `(n_nodes, dim)` upper bounding-box corners.
    pub aabb_maxs: Vec<f64>,
    /// Flat row-major `(n_points, dim)` coordinates in caller input order.
    pub points: Vec<f64>,
}
