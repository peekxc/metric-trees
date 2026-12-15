//! Core `MetricTree` trait unifying spatial and metric trees for single-tree and dual-tree traversals.

use crate::types::{Distance, NodeId, PointId};

/// Generic spatial/metric tree abstraction following the Curtin–March–Ram–Gray dual-tree model.
///
/// Concrete spatial trees (`KdTree`, `CoverTree`, `QuadTree`) implement this trait once,
/// exposing arena node topology, contiguous permuted point slices, and exact geometric
/// lower/upper distance bounds so dual-tree algorithms (`knn`, `radius_graph`, `emst`) run
/// uniformly across all trees.
pub trait MetricTree {
    /// Returns the root node identifier, or [`crate::types::NULL_NODE`] when the tree is empty.
    fn root(&self) -> NodeId;

    /// Returns the parent node identifier of `node`, or [`crate::types::NULL_NODE`] for the root.
    fn parent(&self, node: NodeId) -> NodeId;

    /// Returns the total number of indexed points.
    fn num_points(&self) -> usize;

    /// Returns the total number of arena nodes in the tree.
    fn num_nodes(&self) -> usize;

    /// Returns the ambient coordinate dimensionality (0 for non-coordinate precomputed spaces).
    fn dim(&self) -> usize;

    /// Returns `true` if `node` has no children.
    fn is_leaf(&self, node: NodeId) -> bool;

    /// Appends the direct child node identifiers of `node` into `out` (in traversal order).
    fn children(&self, node: NodeId, out: &mut Vec<NodeId>);

    /// Returns the contiguous slice of caller point identifiers owned by `node`'s subtree.
    fn point_slice(&self, node: NodeId) -> &[PointId];

    /// Returns the number of points contained in `node`'s subtree.
    #[inline]
    fn num_descendants(&self, node: NodeId) -> usize {
        self.point_slice(node).len()
    }

    /// Returns the cached maximum distance from `node`'s representative center to any descendant point.
    fn furthest_descendant_dist(&self, node: NodeId) -> Distance;

    /// Exact distance between caller point `p` in `self` and caller point `q` in `other`.
    fn point_distance(&self, self_pt: PointId, other: &Self, other_pt: PointId) -> Distance;

    /// Exact lower bound between any point in `self_node` and any point in `other_node`.
    fn min_distance(&self, self_node: NodeId, other: &Self, other_node: NodeId) -> Distance;

    /// Exact upper bound between any point in `self_node` and any point in `other_node`.
    fn max_distance(&self, self_node: NodeId, other: &Self, other_node: NodeId) -> Distance;

    /// Exact lower bound from `node` to an external query point slice.
    fn min_distance_point(&self, node: NodeId, point: &[f64]) -> Distance;
}

/// Pairwise distance kernel over a [`MetricTree`] supplying exact point distances and
/// sound node-to-node lower bounds.
///
/// Decoupling this trait from dual-tree algorithms lets Dual-Tree Borůvka run uniformly
/// over standard tree metrics ([`BaseTreeMetric`]), density-adjusted metrics (such as
/// mutual reachability), or caller-defined weighted metrics without hardcoding any
/// specific distance formula inside the spanning-tree solver.
pub trait TreeMetric<T: MetricTree> {
    /// Returns the exact symmetric distance between caller point IDs `p` and `q` in `tree`.
    fn point_distance(&self, tree: &T, p: PointId, q: PointId) -> Distance;

    /// Returns a sound lower bound on `point_distance(tree, p, q)` for all `p` in `q_node`
    /// and `q` in `r_node`.
    fn min_node_distance(&self, tree: &T, q_node: NodeId, r_node: NodeId) -> Distance;
}

/// Default [`TreeMetric`] delegating directly to the underlying [`MetricTree`]'s native metric.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BaseTreeMetric;

impl<T: MetricTree> TreeMetric<T> for BaseTreeMetric {
    #[inline]
    fn point_distance(&self, tree: &T, p: PointId, q: PointId) -> Distance {
        tree.point_distance(p, tree, q)
    }

    #[inline]
    fn min_node_distance(&self, tree: &T, q_node: NodeId, r_node: NodeId) -> Distance {
        tree.min_distance(q_node, tree, r_node)
    }
}

/// Computes a postorder traversal of all arena nodes in `tree` (independent of arena layout).
pub fn tree_postorder<T: MetricTree>(tree: &T) -> Vec<NodeId> {
    let root = tree.root();
    if root == crate::types::NULL_NODE {
        return Vec::new();
    }
    let mut stack = Vec::with_capacity(tree.num_nodes());
    let mut postorder = Vec::with_capacity(tree.num_nodes());
    let mut children = Vec::with_capacity(8);
    stack.push(root);
    while let Some(u) = stack.pop() {
        postorder.push(u);
        children.clear();
        tree.children(u, &mut children);
        for &c in &children {
            stack.push(c);
        }
    }
    postorder.reverse();
    postorder
}
