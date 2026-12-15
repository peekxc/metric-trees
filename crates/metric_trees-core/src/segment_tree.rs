//! Iterative bottom-up segment trees and elementary-interval stabbing indexes.
//!
//! This module provides two complementary 1D structures:
//! - [`MonoidSegmentTree`] / [`SegmentTree`]: iterative flat-array segment trees for
//!   $O(\log n)$ associative range aggregates (`sum`, `min`, `max`, `argmin`, `argmax`)
//!   with point updates and lazy range-add / range-assign propagation.
//! - [`IntervalTree`]: elementary-interval segment tree over sorted endpoints answering
//!   point stabbing queries, interval overlap queries, and 1D point range membership in
//!   $O(\log m + k)$ time.

use crate::inspect::{IntervalTreeStructure, SegmentTreeStructure};
use crate::types::{CsrGraph, TreeError};

/// Associative monoid for [`MonoidSegmentTree`].
pub trait Monoid: Clone {
    /// Identity element $e$ satisfying $e \oplus x = x \oplus e = x$.
    fn identity() -> Self;

    /// Associative binary operation $(a \oplus b) \oplus c = a \oplus (b \oplus c)$.
    fn combine(&self, other: &Self) -> Self;
}

/// Trait for 1D range aggregate trees over half-open index ranges `[start, end)`.
pub trait RangeAggregate<T> {
    /// Number of indexed elements.
    fn len(&self) -> usize;

    /// Returns `true` when the index contains zero elements.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Evaluates the range aggregate over `[start, end)`.
    fn query(&mut self, start: usize, end: usize) -> Result<T, TreeError>;

    /// Replaces the scalar value at `index`.
    fn update_point(&mut self, index: usize, value: f64) -> Result<(), TreeError>;
}

/// Trait for 1D closed-interval indexes supporting stabbing and overlap queries.
pub trait IntervalIndex {
    /// Number of indexed closed intervals.
    fn num_intervals(&self) -> usize;

    /// Returns sorted zero-based interval indices containing `x` ($a_k \le x \le b_k$).
    fn stab(&self, x: f64) -> Vec<u32>;

    /// Returns sorted zero-based interval indices intersecting `[low, high]`.
    fn query_overlap(&self, low: f64, high: f64) -> Result<Vec<u32>, TreeError>;
}

/// Iterative bottom-up $2n$-storage segment tree for any associative [`Monoid`].
///
/// Uses the classic Al.Cash iterative layout (index 0 unused, leaves at `n..2*n`,
/// internal nodes at `1..n`) with zero recursion overhead.
#[derive(Debug, Clone)]
pub struct MonoidSegmentTree<M: Monoid> {
    n: usize,
    tree: Vec<M>,
}

impl<M: Monoid> MonoidSegmentTree<M> {
    /// Builds a segment tree in $O(n)$ time from a slice of leaf elements.
    pub fn build(items: &[M]) -> Self {
        let n = items.len();
        let mut tree = vec![M::identity(); 2 * n];
        if n > 0 {
            tree[n..2 * n].clone_from_slice(items);
            for i in (1..n).rev() {
                tree[i] = tree[i << 1].combine(&tree[(i << 1) | 1]);
            }
        }
        Self { n, tree }
    }

    /// Number of indexed leaf elements.
    pub fn len(&self) -> usize {
        self.n
    }

    /// Returns `true` when the tree is empty.
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Replaces leaf `index` and updates its $O(\log n)$ ancestors.
    pub fn update(&mut self, index: usize, value: M) -> Result<(), TreeError> {
        if index >= self.n {
            return Err(TreeError::InvalidParameter(format!(
                "index {index} out of range for length {}",
                self.n
            )));
        }
        let mut p = index + self.n;
        self.tree[p] = value;
        while p > 1 {
            p >>= 1;
            self.tree[p] = self.tree[p << 1].combine(&self.tree[(p << 1) | 1]);
        }
        Ok(())
    }

    /// Evaluates the monoid fold over `[start, end)` preserving left-to-right order.
    pub fn query(&self, start: usize, end: usize) -> Result<M, TreeError> {
        if start > end || end > self.n {
            return Err(TreeError::InvalidParameter(format!(
                "invalid range [{start}, {end}) for length {}",
                self.n
            )));
        }
        let mut res_left = M::identity();
        let mut res_right = M::identity();
        let mut l = start + self.n;
        let mut r = end + self.n;
        while l < r {
            if (l & 1) == 1 {
                res_left = res_left.combine(&self.tree[l]);
                l += 1;
            }
            if (r & 1) == 1 {
                r -= 1;
                res_right = self.tree[r].combine(&res_right);
            }
            l >>= 1;
            r >>= 1;
        }
        Ok(res_left.combine(&res_right))
    }
}

/// Supported built-in aggregation operations for [`SegmentTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegmentOp {
    /// Range sum ($\sum_{i=l}^{r-1} a_i$).
    Sum,
    /// Range minimum ($\min_{l \le i < r} a_i$).
    Min,
    /// Range maximum ($\max_{l \le i < r} a_i$).
    Max,
    /// Range minimum with smallest achieving index.
    ArgMin,
    /// Range maximum with smallest achieving index.
    ArgMax,
}

impl SegmentOp {
    /// Canonical lowercase operation identifier.
    pub fn name(self) -> &'static str {
        match self {
            Self::Sum => "sum",
            Self::Min => "min",
            Self::Max => "max",
            Self::ArgMin => "argmin",
            Self::ArgMax => "argmax",
        }
    }
}

/// Output of a [`SegmentTree`] range query (scalar value plus optional achieving index).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SegmentValue {
    /// Aggregated scalar value.
    pub value: f64,
    /// Achieving zero-based index for `ArgMin`/`ArgMax` (`None` for scalar-only ops or empty ranges).
    pub index: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct AggNode {
    value: f64,
    index: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum LazyTag {
    None,
    Add(f64),
    Assign(f64),
}

impl LazyTag {
    fn compose(self, incoming: Self) -> Self {
        match incoming {
            Self::None => self,
            Self::Assign(v) => Self::Assign(v),
            Self::Add(d) => match self {
                Self::None => Self::Add(d),
                Self::Add(d0) => Self::Add(d0 + d),
                Self::Assign(v0) => Self::Assign(v0 + d),
            },
        }
    }
}

fn identity_node(op: SegmentOp) -> AggNode {
    match op {
        SegmentOp::Sum => AggNode {
            value: 0.0,
            index: u32::MAX,
        },
        SegmentOp::Min | SegmentOp::ArgMin => AggNode {
            value: f64::INFINITY,
            index: u32::MAX,
        },
        SegmentOp::Max | SegmentOp::ArgMax => AggNode {
            value: f64::NEG_INFINITY,
            index: u32::MAX,
        },
    }
}

fn combine_nodes(op: SegmentOp, a: AggNode, b: AggNode) -> AggNode {
    match op {
        SegmentOp::Sum => AggNode {
            value: a.value + b.value,
            index: u32::MAX,
        },
        SegmentOp::Min => AggNode {
            value: a.value.min(b.value),
            index: u32::MAX,
        },
        SegmentOp::Max => AggNode {
            value: a.value.max(b.value),
            index: u32::MAX,
        },
        SegmentOp::ArgMin => {
            if a.index == u32::MAX {
                b
            } else if b.index == u32::MAX
                || a.value < b.value
                || (a.value == b.value && a.index <= b.index)
            {
                a
            } else {
                b
            }
        }
        SegmentOp::ArgMax => {
            if a.index == u32::MAX {
                b
            } else if b.index == u32::MAX
                || a.value > b.value
                || (a.value == b.value && a.index <= b.index)
            {
                a
            } else {
                b
            }
        }
    }
}

fn apply_tag_to_node(
    op: SegmentOp,
    node: AggNode,
    tag: LazyTag,
    seg_len: usize,
    seg_start: usize,
) -> AggNode {
    match tag {
        LazyTag::None => node,
        LazyTag::Add(d) => match op {
            SegmentOp::Sum => AggNode {
                value: node.value + d * (seg_len as f64),
                index: u32::MAX,
            },
            SegmentOp::Min | SegmentOp::Max | SegmentOp::ArgMin | SegmentOp::ArgMax => {
                if node.value.is_finite() {
                    AggNode {
                        value: node.value + d,
                        index: node.index,
                    }
                } else {
                    node
                }
            }
        },
        LazyTag::Assign(v) => match op {
            SegmentOp::Sum => AggNode {
                value: v * (seg_len as f64),
                index: u32::MAX,
            },
            SegmentOp::Min | SegmentOp::Max => AggNode {
                value: v,
                index: u32::MAX,
            },
            SegmentOp::ArgMin | SegmentOp::ArgMax => AggNode {
                value: v,
                index: seg_start as u32,
            },
        },
    }
}

/// Iterative flat-array segment tree supporting `sum`, `min`, `max`, `argmin`, `argmax`
/// with $O(\log n)$ point updates and lazy `range_add` / `range_assign` updates.
#[derive(Debug, Clone)]
pub struct SegmentTree {
    n: usize,
    cap: usize,
    height: u32,
    op: SegmentOp,
    nodes: Vec<AggNode>,
    lazy: Vec<LazyTag>,
}

impl SegmentTree {
    /// Builds a segment tree in $O(n)$ time from a slice of finite scalar values.
    pub fn build(values: &[f64], op: SegmentOp) -> Result<Self, TreeError> {
        if values.iter().any(|v| !v.is_finite()) {
            return Err(TreeError::NonFiniteValue(
                "values must be finite".to_string(),
            ));
        }
        let n = values.len();
        if n == 0 {
            return Ok(Self {
                n: 0,
                cap: 0,
                height: 0,
                op,
                nodes: Vec::new(),
                lazy: Vec::new(),
            });
        }
        let cap = n.next_power_of_two();
        let height = cap.trailing_zeros();
        let id = identity_node(op);
        let mut nodes = vec![id; 2 * cap];
        for (i, &v) in values.iter().enumerate() {
            nodes[cap + i] = AggNode {
                value: v,
                index: i as u32,
            };
        }
        for i in (1..cap).rev() {
            nodes[i] = combine_nodes(op, nodes[i << 1], nodes[(i << 1) | 1]);
        }
        Ok(Self {
            n,
            cap,
            height,
            op,
            nodes,
            lazy: vec![LazyTag::None; 2 * cap],
        })
    }

    /// Configured aggregation operation.
    pub fn op(&self) -> SegmentOp {
        self.op
    }

    /// Number of indexed elements.
    pub fn len(&self) -> usize {
        self.n
    }

    /// Returns `true` when the tree contains zero elements.
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    fn apply_node(&mut self, idx: usize, tag: LazyTag, seg_len: usize) {
        let seg_start = idx * seg_len - self.cap;
        self.nodes[idx] = apply_tag_to_node(self.op, self.nodes[idx], tag, seg_len, seg_start);
        if idx < self.cap {
            self.lazy[idx] = self.lazy[idx].compose(tag);
        }
    }

    fn push_path(&mut self, leaf_pos: usize) {
        for s in (1..=self.height).rev() {
            let i = leaf_pos >> s;
            if i == 0 {
                continue;
            }
            let tag = self.lazy[i];
            if tag != LazyTag::None {
                let child_len = 1usize << (s - 1);
                self.apply_node(i << 1, tag, child_len);
                self.apply_node((i << 1) | 1, tag, child_len);
                self.lazy[i] = LazyTag::None;
            }
        }
    }

    fn pull_path(&mut self, mut p: usize) {
        while p > 1 {
            p >>= 1;
            if self.lazy[p] == LazyTag::None {
                self.nodes[p] =
                    combine_nodes(self.op, self.nodes[p << 1], self.nodes[(p << 1) | 1]);
            }
        }
    }

    fn validate_range(&self, start: usize, end: usize) -> Result<(), TreeError> {
        if start > end || end > self.n {
            return Err(TreeError::InvalidParameter(format!(
                "invalid range [{start}, {end}) for length {}",
                self.n
            )));
        }
        Ok(())
    }

    fn apply_range(&mut self, start: usize, end: usize, tag: LazyTag) -> Result<(), TreeError> {
        self.validate_range(start, end)?;
        if start == end {
            return Ok(());
        }
        let l0 = start + self.cap;
        let r0 = end + self.cap;
        self.push_path(l0);
        self.push_path(r0 - 1);

        let mut l = l0;
        let mut r = r0;
        let mut seg_len = 1usize;
        while l < r {
            if (l & 1) == 1 {
                self.apply_node(l, tag, seg_len);
                l += 1;
            }
            if (r & 1) == 1 {
                r -= 1;
                self.apply_node(r, tag, seg_len);
            }
            l >>= 1;
            r >>= 1;
            seg_len <<= 1;
        }
        self.pull_path(l0);
        self.pull_path(r0 - 1);
        Ok(())
    }

    /// Adds `delta` to every element in `[start, end)` in $O(\log n)$ time.
    pub fn range_add(&mut self, start: usize, end: usize, delta: f64) -> Result<(), TreeError> {
        if !delta.is_finite() {
            return Err(TreeError::NonFiniteValue(
                "values must be finite".to_string(),
            ));
        }
        self.apply_range(start, end, LazyTag::Add(delta))
    }

    /// Assigns `value` to every element in `[start, end)` in $O(\log n)$ time.
    pub fn range_assign(&mut self, start: usize, end: usize, value: f64) -> Result<(), TreeError> {
        if !value.is_finite() {
            return Err(TreeError::NonFiniteValue(
                "values must be finite".to_string(),
            ));
        }
        self.apply_range(start, end, LazyTag::Assign(value))
    }

    /// Evaluates a batch of `[start, end)` range queries.
    pub fn query_batch(
        &mut self,
        ranges: &[(usize, usize)],
    ) -> Result<Vec<SegmentValue>, TreeError> {
        let mut out = Vec::with_capacity(ranges.len());
        for &(l, r) in ranges {
            out.push(self.query(l, r)?);
        }
        Ok(out)
    }

    /// Materializes all `n` leaf values without mutating pending lazy tags.
    pub fn to_vec(&self) -> Vec<f64> {
        if self.n == 0 {
            return Vec::new();
        }
        let (nodes, _) = self.materialized_heap();
        (0..self.n).map(|i| nodes[self.cap + i].value).collect()
    }

    fn materialized_heap(&self) -> (Vec<AggNode>, Vec<LazyTag>) {
        let mut nodes = self.nodes.clone();
        let mut lazy = self.lazy.clone();
        for i in 1..self.cap {
            let tag = lazy[i];
            if tag != LazyTag::None {
                let level_from_root = (usize::BITS - 1) - i.leading_zeros();
                let child_len = 1usize << (self.height - 1 - level_from_root);
                let left = i << 1;
                let right = left | 1;
                let l_start = left * child_len - self.cap;
                let r_start = right * child_len - self.cap;
                nodes[left] = apply_tag_to_node(self.op, nodes[left], tag, child_len, l_start);
                nodes[right] = apply_tag_to_node(self.op, nodes[right], tag, child_len, r_start);
                if left < self.cap {
                    lazy[left] = lazy[left].compose(tag);
                    lazy[right] = lazy[right].compose(tag);
                }
                lazy[i] = LazyTag::None;
            }
        }
        (nodes, lazy)
    }

    /// Exports a read-only structural snapshot for visualization.
    pub fn structure(&self) -> SegmentTreeStructure {
        if self.n == 0 {
            return SegmentTreeStructure {
                n: 0,
                cap: 0,
                op: self.op.name().to_string(),
                values: Vec::new(),
                tree_values: Vec::new(),
            };
        }
        let (nodes, _) = self.materialized_heap();
        let values = (0..self.n).map(|i| nodes[self.cap + i].value).collect();
        let tree_values = nodes.iter().map(|node| node.value).collect();
        SegmentTreeStructure {
            n: self.n,
            cap: self.cap,
            op: self.op.name().to_string(),
            values,
            tree_values,
        }
    }
}

impl RangeAggregate<SegmentValue> for SegmentTree {
    fn len(&self) -> usize {
        self.n
    }

    fn query(&mut self, start: usize, end: usize) -> Result<SegmentValue, TreeError> {
        self.validate_range(start, end)?;
        let id = identity_node(self.op);
        if start == end {
            return Ok(SegmentValue {
                value: id.value,
                index: None,
            });
        }
        let l0 = start + self.cap;
        let r0 = end + self.cap;
        self.push_path(l0);
        self.push_path(r0 - 1);

        let mut res_left = id;
        let mut res_right = id;
        let mut l = l0;
        let mut r = r0;
        while l < r {
            if (l & 1) == 1 {
                res_left = combine_nodes(self.op, res_left, self.nodes[l]);
                l += 1;
            }
            if (r & 1) == 1 {
                r -= 1;
                res_right = combine_nodes(self.op, self.nodes[r], res_right);
            }
            l >>= 1;
            r >>= 1;
        }
        let res = combine_nodes(self.op, res_left, res_right);
        let idx = match self.op {
            SegmentOp::ArgMin | SegmentOp::ArgMax if res.index != u32::MAX => Some(res.index),
            _ => None,
        };
        Ok(SegmentValue {
            value: res.value,
            index: idx,
        })
    }

    fn update_point(&mut self, index: usize, value: f64) -> Result<(), TreeError> {
        if index >= self.n {
            return Err(TreeError::InvalidParameter(format!(
                "index {index} out of range for length {}",
                self.n
            )));
        }
        if !value.is_finite() {
            return Err(TreeError::NonFiniteValue(
                "values must be finite".to_string(),
            ));
        }
        let p = index + self.cap;
        self.push_path(p);
        self.nodes[p] = AggNode {
            value,
            index: index as u32,
        };
        self.pull_path(p);
        Ok(())
    }
}

/// Centered interval tree (Edelsbrunner 1980) for $O(m)$-space 1D stabbing and overlap queries.
///
/// Unlike a segment tree (which splits intervals across $O(\log m)$ canonical nodes for
/// $O(m \log m)$ total space), each closed interval $[a_k, b_k]$ is stored **exactly once**
/// at the highest node whose split coordinate falls inside $[a_k, b_k]$, using $O(m)$ space
/// while answering stabbing and overlap queries in $O(\log m + k)$ time.
#[derive(Debug, Clone)]
pub struct IntervalTree {
    intervals: Vec<[f64; 2]>,
    endpoints: Vec<f64>,
    nodes: Vec<IntervalNode>,
    /// Sorted `(x, original_point_id)` pairs for $O(\log n + k)$ 1D point membership queries.
    sorted_points: Vec<(f64, u32)>,
    /// Original point coordinates in caller order.
    points: Vec<f64>,
}

#[derive(Debug, Clone)]
struct IntervalNode {
    split: f64,
    subtree_min: f64,
    subtree_max: f64,
    left: usize,
    right: usize,
    /// Center intervals containing `split`, sorted ascending by lower endpoint.
    by_low: Vec<(f64, u32)>,
    /// Same center intervals sorted descending by upper endpoint.
    by_high: Vec<(f64, u32)>,
}

const NO_CHILD: usize = usize::MAX;

#[inline]
fn norm_zero(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

impl IntervalTree {
    /// Builds an $O(m)$-space centered interval tree over closed intervals `[low, high]`
    /// and optional 1D point coordinates.
    pub fn build(intervals: &[[f64; 2]], points: Option<&[f64]>) -> Result<Self, TreeError> {
        let mut norm_intervals = Vec::with_capacity(intervals.len());
        for &[lo, hi] in intervals {
            if !lo.is_finite() || !hi.is_finite() {
                return Err(TreeError::NonFiniteValue(
                    "values must be finite".to_string(),
                ));
            }
            if lo > hi {
                return Err(TreeError::InvalidParameter(format!(
                    "interval lower bound {lo} exceeds upper bound {hi}"
                )));
            }
            norm_intervals.push([norm_zero(lo), norm_zero(hi)]);
        }
        let pts_vec: Vec<f64> = match points {
            Some(p) => {
                if p.iter().any(|v| !v.is_finite()) {
                    return Err(TreeError::NonFiniteValue(
                        "values must be finite".to_string(),
                    ));
                }
                p.iter().map(|&v| norm_zero(v)).collect()
            }
            None => Vec::new(),
        };
        let mut sorted_points: Vec<(f64, u32)> = pts_vec
            .iter()
            .enumerate()
            .map(|(i, &x)| (x, i as u32))
            .collect();
        sorted_points.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        if norm_intervals.is_empty() {
            return Ok(Self {
                intervals: Vec::new(),
                endpoints: Vec::new(),
                nodes: Vec::new(),
                sorted_points,
                points: pts_vec,
            });
        }

        let mut endpoints = Vec::with_capacity(norm_intervals.len() * 2);
        for &[lo, hi] in &norm_intervals {
            endpoints.push(lo);
            endpoints.push(hi);
        }
        endpoints.sort_by(f64::total_cmp);
        endpoints.dedup();

        let ids: Vec<u32> = (0..norm_intervals.len() as u32).collect();
        let mut nodes = Vec::new();
        build_centered_node(&norm_intervals, &ids, &mut nodes);

        Ok(Self {
            intervals: norm_intervals,
            endpoints,
            nodes,
            sorted_points,
            points: pts_vec,
        })
    }

    /// Number of indexed 1D points attached to this tree.
    pub fn num_points(&self) -> usize {
        self.points.len()
    }

    /// Sorted unique endpoints across all indexed intervals.
    pub fn endpoints(&self) -> &[f64] {
        &self.endpoints
    }

    /// Evaluates stabbing queries for a batch of coordinates, returning a CSR graph.
    pub fn stab_batch(&self, xs: &[f64]) -> Result<CsrGraph, TreeError> {
        if xs.iter().any(|x| !x.is_finite()) {
            return Err(TreeError::NonFiniteValue(
                "values must be finite".to_string(),
            ));
        }
        let mut indptr = Vec::with_capacity(xs.len() + 1);
        indptr.push(0);
        let mut indices = Vec::new();
        for &x in xs {
            indices.extend(self.stab(x));
            indptr.push(indices.len());
        }
        let data = vec![0.0; indices.len()];
        Ok(CsrGraph {
            indptr,
            indices,
            data,
        })
    }

    /// Returns sorted original indices of attached 1D points falling inside `[low, high]`.
    pub fn query_points(&self, low: f64, high: f64) -> Result<Vec<u32>, TreeError> {
        if !low.is_finite() || !high.is_finite() {
            return Err(TreeError::NonFiniteValue(
                "values must be finite".to_string(),
            ));
        }
        if low > high {
            return Err(TreeError::InvalidParameter(format!(
                "query lower bound {low} exceeds upper bound {high}"
            )));
        }
        let lo = norm_zero(low);
        let hi = norm_zero(high);
        let start = self.sorted_points.partition_point(|&(x, _)| x < lo);
        let end = self.sorted_points.partition_point(|&(x, _)| x <= hi);
        let mut out: Vec<u32> = self.sorted_points[start..end]
            .iter()
            .map(|&(_, id)| id)
            .collect();
        out.sort_unstable();
        Ok(out)
    }

    /// Returns sorted original point indices belonging to indexed interval `interval_id`.
    pub fn interval_points(&self, interval_id: usize) -> Result<Vec<u32>, TreeError> {
        if interval_id >= self.intervals.len() {
            return Err(TreeError::InvalidParameter(format!(
                "interval_id {interval_id} out of range for {} intervals",
                self.intervals.len()
            )));
        }
        let [lo, hi] = self.intervals[interval_id];
        self.query_points(lo, hi)
    }

    /// Exports a read-only structural snapshot for visualization.
    pub fn structure(&self) -> IntervalTreeStructure {
        let mut flat_intervals = Vec::with_capacity(self.intervals.len() * 2);
        for &[lo, hi] in &self.intervals {
            flat_intervals.push(lo);
            flat_intervals.push(hi);
        }
        let node_counts = self.nodes.iter().map(|n| n.by_low.len() as u32).collect();
        IntervalTreeStructure {
            n_intervals: self.intervals.len(),
            endpoints: self.endpoints.clone(),
            intervals: flat_intervals,
            node_counts,
            points: self.points.clone(),
        }
    }

    fn overlap_dfs(&self, nid: usize, low: f64, high: f64, hits: &mut Vec<u32>) {
        if nid == NO_CHILD {
            return;
        }
        let node = &self.nodes[nid];
        if high < node.subtree_min || low > node.subtree_max {
            return;
        }
        if high < node.split {
            for &(a, id) in &node.by_low {
                if a > high {
                    break;
                }
                hits.push(id);
            }
            self.overlap_dfs(node.left, low, high, hits);
        } else if low > node.split {
            for &(b, id) in &node.by_high {
                if b < low {
                    break;
                }
                hits.push(id);
            }
            self.overlap_dfs(node.right, low, high, hits);
        } else {
            for &(_, id) in &node.by_low {
                hits.push(id);
            }
            self.overlap_dfs(node.left, low, high, hits);
            self.overlap_dfs(node.right, low, high, hits);
        }
    }
}

fn build_centered_node(
    intervals: &[[f64; 2]],
    ids: &[u32],
    nodes: &mut Vec<IntervalNode>,
) -> usize {
    if ids.is_empty() {
        return NO_CHILD;
    }
    let mut coords = Vec::with_capacity(ids.len() * 2);
    let mut sub_min = f64::INFINITY;
    let mut sub_max = f64::NEG_INFINITY;
    for &id in ids {
        let [lo, hi] = intervals[id as usize];
        coords.push(lo);
        coords.push(hi);
        sub_min = sub_min.min(lo);
        sub_max = sub_max.max(hi);
    }
    let mid_idx = coords.len() / 2;
    let (_, split_ref, _) = coords.select_nth_unstable_by(mid_idx, f64::total_cmp);
    let split = *split_ref;

    let mut left_ids = Vec::new();
    let mut right_ids = Vec::new();
    let mut by_low = Vec::new();
    let mut by_high = Vec::new();
    for &id in ids {
        let [lo, hi] = intervals[id as usize];
        if hi < split {
            left_ids.push(id);
        } else if lo > split {
            right_ids.push(id);
        } else {
            by_low.push((lo, id));
            by_high.push((hi, id));
        }
    }
    by_low.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    by_high.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let nid = nodes.len();
    nodes.push(IntervalNode {
        split,
        subtree_min: sub_min,
        subtree_max: sub_max,
        left: NO_CHILD,
        right: NO_CHILD,
        by_low,
        by_high,
    });
    let left = build_centered_node(intervals, &left_ids, nodes);
    let right = build_centered_node(intervals, &right_ids, nodes);
    nodes[nid].left = left;
    nodes[nid].right = right;
    nid
}

impl IntervalIndex for IntervalTree {
    fn num_intervals(&self) -> usize {
        self.intervals.len()
    }

    fn stab(&self, x: f64) -> Vec<u32> {
        if self.nodes.is_empty() || !x.is_finite() {
            return Vec::new();
        }
        let x = norm_zero(x);
        let mut hits = Vec::new();
        let mut cur = 0usize;
        while cur != NO_CHILD {
            let node = &self.nodes[cur];
            if x < node.subtree_min || x > node.subtree_max {
                break;
            }
            if x < node.split {
                for &(a, id) in &node.by_low {
                    if a > x {
                        break;
                    }
                    hits.push(id);
                }
                cur = node.left;
            } else if x > node.split {
                for &(b, id) in &node.by_high {
                    if b < x {
                        break;
                    }
                    hits.push(id);
                }
                cur = node.right;
            } else {
                for &(_, id) in &node.by_low {
                    hits.push(id);
                }
                break;
            }
        }
        hits.sort_unstable();
        hits
    }

    fn query_overlap(&self, low: f64, high: f64) -> Result<Vec<u32>, TreeError> {
        if !low.is_finite() || !high.is_finite() {
            return Err(TreeError::NonFiniteValue(
                "values must be finite".to_string(),
            ));
        }
        if low > high {
            return Err(TreeError::InvalidParameter(format!(
                "query lower bound {low} exceeds upper bound {high}"
            )));
        }
        let mut hits = Vec::new();
        if !self.nodes.is_empty() {
            self.overlap_dfs(0, norm_zero(low), norm_zero(high), &mut hits);
        }
        hits.sort_unstable();
        Ok(hits)
    }
}
