//! Exact and $\epsilon$-approximate monochromatic and bichromatic dual-tree $k$-NN.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::dual_tree::{DualTreeRule, TraversalConfig, TraversalStats, traverse_dual};
use crate::tree::MetricTree;
use crate::types::{Distance, KnnResult, NULL_NODE, NodeId, PointId, TreeError};

/// Computes monochromatic or bichromatic $k$-nearest neighbors via dual-tree traversal.
///
/// Works uniformly across any [`MetricTree`] implementation. When `config.exclude_self` is
/// `true`, pairs with identical point IDs `(i, i)` are skipped and the returned neighbor
/// width is clamped to `min(k, r_tree.num_points().saturating_sub(1))`.
pub fn dual_tree_knn<T: MetricTree>(
    q_tree: &T,
    r_tree: &T,
    k: usize,
    config: TraversalConfig,
) -> Result<(KnnResult, TraversalStats), TreeError> {
    config.validate()?;
    if q_tree.dim() != r_tree.dim() {
        return Err(TreeError::DimensionMismatch {
            expected: r_tree.dim(),
            actual: q_tree.dim(),
        });
    }
    let m = q_tree.num_points();
    let n = r_tree.num_points();
    let max_avail = if config.exclude_self {
        n.saturating_sub(1)
    } else {
        n
    };
    let k_eff = k.min(max_avail);
    if m == 0 || k_eff == 0 {
        return Ok((
            KnnResult::empty(m, k_eff),
            TraversalStats {
                rounds: 1,
                ..TraversalStats::default()
            },
        ));
    }

    let mut rule = AllKnnRule::new(q_tree, r_tree, k_eff, config);
    let stats = traverse_dual(q_tree, r_tree, &mut rule, config);
    Ok((rule.finish(), stats))
}

#[derive(Debug, Clone, Copy)]
struct HeapNeighbor {
    dist: Distance,
    id: PointId,
}

impl PartialEq for HeapNeighbor {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits() && self.id == other.id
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
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.id.cmp(&other.id))
    }
}

struct AllKnnRule<'a, T: MetricTree> {
    q_tree: &'a T,
    r_tree: &'a T,
    k: usize,
    eps_factor: Distance,
    exclude_self: bool,
    heaps: Vec<BinaryHeap<HeapNeighbor>>,
    point_bounds: Vec<Distance>,
    node_bounds: Vec<Distance>,
    children_buf: Vec<NodeId>,
}

impl<'a, T: MetricTree> AllKnnRule<'a, T> {
    fn new(q_tree: &'a T, r_tree: &'a T, k: usize, config: TraversalConfig) -> Self {
        let m = q_tree.num_points();
        let heaps = (0..m).map(|_| BinaryHeap::with_capacity(k + 1)).collect();
        Self {
            q_tree,
            r_tree,
            k,
            eps_factor: 1.0 + config.eps,
            exclude_self: config.exclude_self,
            heaps,
            point_bounds: vec![f64::INFINITY; m],
            node_bounds: vec![f64::INFINITY; q_tree.num_nodes()],
            children_buf: Vec::with_capacity(8),
        }
    }

    fn update_query_bounds(&mut self, q_leaf: NodeId) {
        let mut leaf_max = 0.0_f64;
        for &qp in self.q_tree.point_slice(q_leaf) {
            leaf_max = leaf_max.max(self.point_bounds[qp as usize]);
        }
        if leaf_max >= self.node_bounds[q_leaf as usize] {
            return;
        }
        self.node_bounds[q_leaf as usize] = leaf_max;

        let mut curr = self.q_tree.parent(q_leaf);
        while curr != NULL_NODE {
            self.children_buf.clear();
            self.q_tree.children(curr, &mut self.children_buf);
            let mut parent_max = 0.0_f64;
            for &c in &self.children_buf {
                parent_max = parent_max.max(self.node_bounds[c as usize]);
            }
            if parent_max >= self.node_bounds[curr as usize] {
                break;
            }
            self.node_bounds[curr as usize] = parent_max;
            curr = self.q_tree.parent(curr);
        }
    }

    fn finish(self) -> KnnResult {
        let num_queries = self.heaps.len();
        let mut indices = Vec::with_capacity(num_queries * self.k);
        let mut distances = Vec::with_capacity(num_queries * self.k);
        let mut row = Vec::with_capacity(self.k);
        for mut heap in self.heaps {
            row.clear();
            while let Some(item) = heap.pop() {
                row.push(item);
            }
            for item in row.iter().rev() {
                indices.push(item.id);
                distances.push(item.dist);
            }
        }
        KnnResult {
            num_queries,
            k: self.k,
            indices,
            distances,
        }
    }
}

impl<T: MetricTree> DualTreeRule for AllKnnRule<'_, T> {
    #[inline]
    fn base_case(&mut self, q_pt: PointId, r_pt: PointId) -> Distance {
        if self.exclude_self && q_pt == r_pt {
            return f64::INFINITY;
        }
        let d = self.q_tree.point_distance(q_pt, self.r_tree, r_pt);
        let candidate = HeapNeighbor { dist: d, id: r_pt };
        let heap = &mut self.heaps[q_pt as usize];
        if heap.len() < self.k {
            heap.push(candidate);
            if heap.len() == self.k {
                self.point_bounds[q_pt as usize] = heap.peek().map_or(f64::INFINITY, |h| h.dist);
            }
        } else if let Some(&top) = heap.peek()
            && candidate < top
        {
            heap.pop();
            heap.push(candidate);
            self.point_bounds[q_pt as usize] = heap.peek().map_or(f64::INFINITY, |h| h.dist);
        }
        d
    }

    fn eval_leaf_pair(&mut self, q_node: NodeId, r_node: NodeId) -> u64 {
        let q_pts = self.q_tree.point_slice(q_node);
        let r_pts = self.r_tree.point_slice(r_node);
        let mut count = 0u64;
        for &qp in q_pts {
            for &rp in r_pts {
                if self.exclude_self && qp == rp {
                    continue;
                }
                self.base_case(qp, rp);
                count += 1;
            }
        }
        self.update_query_bounds(q_node);
        count
    }

    #[inline]
    fn score(&mut self, q_node: NodeId, r_node: NodeId) -> Distance {
        let d_min = self.q_tree.min_distance(q_node, self.r_tree, r_node);
        let bound = self.node_bounds[q_node as usize];
        if d_min * self.eps_factor > bound {
            f64::INFINITY
        } else {
            d_min
        }
    }

    #[inline]
    fn rescore(&mut self, q_node: NodeId, _r_node: NodeId, old_score: Distance) -> Distance {
        let bound = self.node_bounds[q_node as usize];
        if old_score * self.eps_factor > bound {
            f64::INFINITY
        } else {
            old_score
        }
    }
}
