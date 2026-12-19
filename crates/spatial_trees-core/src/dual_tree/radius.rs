//! Exact monochromatic and bichromatic dual-tree fixed-radius neighbor graph search.

use crate::dual_tree::{DualTreeRule, TraversalConfig, TraversalStats, traverse_dual};
use crate::tree::MetricTree;
use crate::types::{CsrGraph, Distance, NodeId, PointId, TreeError};

/// Computes the closed-ball neighbor graph ($d(q, r) \le \text{radius}$) via dual-tree traversal.
///
/// Returns a canonical CSR graph with rows sorted by ascending `(distance, point_id)`
/// alongside traversal diagnostics.
pub fn dual_tree_radius<T: MetricTree>(
    q_tree: &T,
    r_tree: &T,
    radius: Distance,
    config: TraversalConfig,
) -> Result<(CsrGraph, TraversalStats), TreeError> {
    config.validate()?;
    if q_tree.dim() != r_tree.dim() {
        return Err(TreeError::DimensionMismatch {
            expected: r_tree.dim(),
            actual: q_tree.dim(),
        });
    }
    if radius.is_nan() || radius < 0.0 {
        return Err(TreeError::InvalidParameter(format!(
            "radius must be non-negative and non-NaN, got {radius}"
        )));
    }
    let m = q_tree.num_points();
    if m == 0 || r_tree.num_points() == 0 {
        return Ok((
            CsrGraph::empty(m),
            TraversalStats {
                rounds: 1,
                ..TraversalStats::default()
            },
        ));
    }

    let mut rule = RadiusGraphRule {
        q_tree,
        r_tree,
        radius,
        exclude_self: config.exclude_self,
        buckets: vec![Vec::new(); m],
    };
    let stats = traverse_dual(q_tree, r_tree, &mut rule, config);
    Ok((rule.finish(), stats))
}

struct RadiusGraphRule<'a, T: MetricTree> {
    q_tree: &'a T,
    r_tree: &'a T,
    radius: Distance,
    exclude_self: bool,
    buckets: Vec<Vec<(Distance, PointId)>>,
}

impl<T: MetricTree> RadiusGraphRule<'_, T> {
    fn finish(mut self) -> CsrGraph {
        let m = self.buckets.len();
        let total_nnz: usize = self.buckets.iter().map(Vec::len).sum();
        let mut indptr = Vec::with_capacity(m + 1);
        indptr.push(0);
        let mut indices = Vec::with_capacity(total_nnz);
        let mut data = Vec::with_capacity(total_nnz);
        for row in &mut self.buckets {
            row.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            for &(dist, id) in row.iter() {
                indices.push(id);
                data.push(dist);
            }
            indptr.push(indices.len());
        }
        CsrGraph {
            indptr,
            indices,
            data,
        }
    }
}

impl<T: MetricTree> DualTreeRule for RadiusGraphRule<'_, T> {
    #[inline]
    fn base_case(&mut self, q_pt: PointId, r_pt: PointId) -> Distance {
        if self.exclude_self && q_pt == r_pt {
            return f64::INFINITY;
        }
        let d = self.q_tree.point_distance(q_pt, self.r_tree, r_pt);
        if d <= self.radius {
            self.buckets[q_pt as usize].push((d, r_pt));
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
        count
    }

    #[inline]
    fn score(&mut self, q_node: NodeId, r_node: NodeId) -> Distance {
        let d_min = self.q_tree.min_distance(q_node, self.r_tree, r_node);
        if d_min > self.radius {
            f64::INFINITY
        } else {
            d_min
        }
    }

    fn try_accept(&mut self, q_node: NodeId, r_node: NodeId) -> Option<u64> {
        if self.q_tree.is_leaf(q_node) && self.r_tree.is_leaf(r_node) {
            return None;
        }
        let d_max = self.q_tree.max_distance(q_node, self.r_tree, r_node);
        if d_max > self.radius {
            return None;
        }
        // Every pair across the two subtrees is guaranteed within the closed radius ball.
        let q_pts = self.q_tree.point_slice(q_node);
        let r_pts = self.r_tree.point_slice(r_node);
        let mut count = 0u64;
        for &qp in q_pts {
            let bucket = &mut self.buckets[qp as usize];
            for &rp in r_pts {
                if self.exclude_self && qp == rp {
                    continue;
                }
                let d = self.q_tree.point_distance(qp, self.r_tree, rp);
                bucket.push((d, rp));
                count += 1;
            }
        }
        Some(count)
    }
}
