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
use crate::types::TreeError;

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

/// Interval boundary openness convention for endpoint-partitioned [`SegmentTree`] operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntervalBoundary {
    /// Closed interval $[a, b]$.
    Closed,
    /// Left-closed, right-open interval $[a, b)$.
    LeftClosed,
    /// Left-open, right-closed interval $(a, b]$.
    RightClosed,
    /// Open interval $(a, b)$.
    Open,
}

impl IntervalBoundary {
    /// Parses canonical boundary specification (`"both"`, `"left"`, `"right"`, `"neither"`).
    pub fn from_name(name: &str) -> Result<Self, TreeError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "both" | "closed" | "[]" => Ok(Self::Closed),
            "left" | "left_closed" | "[)" => Ok(Self::LeftClosed),
            "right" | "right_closed" | "(]" => Ok(Self::RightClosed),
            "neither" | "open" | "()" => Ok(Self::Open),
            other => Err(TreeError::InvalidParameter(format!(
                "closed must be 'both', 'left', 'right', or 'neither', got {other:?}"
            ))),
        }
    }

    /// Canonical lowercase identifier.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Closed => "both",
            Self::LeftClosed => "left",
            Self::RightClosed => "right",
            Self::Open => "neither",
        }
    }
}

/// Output of a [`SegmentTree`] range query (scalar value plus optional achieving index).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SegmentValue {
    /// Aggregated scalar value.
    pub value: f64,
    /// Achieving zero-based leaf index for `ArgMin`/`ArgMax` (`None` for scalar-only ops or empty ranges).
    pub index: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct AggNode {
    /// Width-weighted integral $\sum w_i a_i$ (equals unweighted sum when every $w_i = 1$).
    sum: f64,
    /// Minimum scalar value over active leaves (`+inf` when empty).
    min_val: f64,
    /// Smallest leaf index attaining `min_val` (`u32::MAX` when empty).
    min_idx: u32,
    /// Sum of geometric widths of leaves attaining `min_val`.
    min_width: f64,
    /// Maximum scalar value over active leaves (`-inf` when empty).
    max_val: f64,
    /// Smallest leaf index attaining `max_val` (`u32::MAX` when empty).
    max_idx: u32,
    /// Total geometric width of all active leaves in this node's span.
    total_width: f64,
    /// First active leaf index in this node's span (`u32::MAX` for padded dummy nodes).
    first_idx: u32,
}

impl AggNode {
    const EMPTY: Self = Self {
        sum: 0.0,
        min_val: f64::INFINITY,
        min_idx: u32::MAX,
        min_width: 0.0,
        max_val: f64::NEG_INFINITY,
        max_idx: u32::MAX,
        total_width: 0.0,
        first_idx: u32::MAX,
    };

    #[inline]
    fn leaf(index: usize, value: f64, width: f64) -> Self {
        Self {
            sum: value * width,
            min_val: value,
            min_idx: index as u32,
            min_width: width,
            max_val: value,
            max_idx: index as u32,
            total_width: width,
            first_idx: index as u32,
        }
    }

    #[inline]
    fn is_empty(self) -> bool {
        self.first_idx == u32::MAX
    }

    #[inline]
    fn combine(a: Self, b: Self) -> Self {
        if a.is_empty() {
            return b;
        }
        if b.is_empty() {
            return a;
        }
        let (min_val, min_idx, min_width) = if a.min_val < b.min_val {
            (a.min_val, a.min_idx, a.min_width)
        } else if b.min_val < a.min_val {
            (b.min_val, b.min_idx, b.min_width)
        } else {
            (
                a.min_val,
                a.min_idx.min(b.min_idx),
                a.min_width + b.min_width,
            )
        };
        let (max_val, max_idx) =
            if a.max_val > b.max_val || (a.max_val == b.max_val && a.max_idx <= b.max_idx) {
                (a.max_val, a.max_idx)
            } else {
                (b.max_val, b.max_idx)
            };
        Self {
            sum: a.sum + b.sum,
            min_val,
            min_idx,
            min_width,
            max_val,
            max_idx,
            total_width: a.total_width + b.total_width,
            first_idx: a.first_idx,
        }
    }

    #[inline]
    fn apply(self, tag: LazyTag) -> Self {
        if self.is_empty() {
            return self;
        }
        match tag {
            LazyTag::None => self,
            LazyTag::Add(d) => Self {
                sum: self.sum + d * self.total_width,
                min_val: self.min_val + d,
                min_idx: self.min_idx,
                min_width: self.min_width,
                max_val: self.max_val + d,
                max_idx: self.max_idx,
                total_width: self.total_width,
                first_idx: self.first_idx,
            },
            LazyTag::Assign(v) => Self {
                sum: v * self.total_width,
                min_val: v,
                min_idx: self.first_idx,
                min_width: self.total_width,
                max_val: v,
                max_idx: self.first_idx,
                total_width: self.total_width,
                first_idx: self.first_idx,
            },
        }
    }

    #[inline]
    fn extract(self, op: SegmentOp) -> SegmentValue {
        if self.is_empty() {
            let value = match op {
                SegmentOp::Sum => 0.0,
                SegmentOp::Min | SegmentOp::ArgMin => f64::INFINITY,
                SegmentOp::Max | SegmentOp::ArgMax => f64::NEG_INFINITY,
            };
            return SegmentValue { value, index: None };
        }
        match op {
            SegmentOp::Sum => SegmentValue {
                value: self.sum,
                index: None,
            },
            SegmentOp::Min => SegmentValue {
                value: self.min_val,
                index: None,
            },
            SegmentOp::Max => SegmentValue {
                value: self.max_val,
                index: None,
            },
            SegmentOp::ArgMin => SegmentValue {
                value: self.min_val,
                index: Some(self.min_idx),
            },
            SegmentOp::ArgMax => SegmentValue {
                value: self.max_val,
                index: Some(self.max_idx),
            },
        }
    }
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

#[derive(Debug, Clone, Copy, PartialEq)]
struct WindowLeaves {
    full_l: usize,
    full_r: usize,
    left_partial: Option<(usize, f64)>,
    right_partial: Option<(usize, f64)>,
}

impl WindowLeaves {
    const EMPTY: Self = Self {
        full_l: 0,
        full_r: 0,
        left_partial: None,
        right_partial: None,
    };
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct StoredInterval {
    lo: f64,
    hi: f64,
    boundary: IntervalBoundary,
    weight: f64,
    leaf_l: usize,
    leaf_r: usize,
    active: bool,
}

/// Optional Bentley canonical interval registry and exact cover/component tracker.
///
/// Allocated lazily only when intervals are registered via `from_intervals` or
/// `insert_interval`, keeping pure scalar/array segment trees strictly $O(N)$ space.
#[derive(Debug, Clone, Default)]
struct IntervalRegistry {
    intervals: Vec<StoredInterval>,
    active_count: usize,
    canonical: Vec<Vec<u32>>,
    cover_count: Vec<u32>,
    comp_count: Vec<u32>,
    left_cov: Vec<bool>,
    right_cov: Vec<bool>,
}

impl IntervalRegistry {
    fn ensure_allocated(&mut self, heap_len: usize) {
        if self.canonical.len() != heap_len {
            self.canonical = vec![Vec::new(); heap_len];
            self.cover_count = vec![0u32; heap_len];
            self.comp_count = vec![0u32; heap_len];
            self.left_cov = vec![false; heap_len];
            self.right_cov = vec![false; heap_len];
        }
    }

    #[inline]
    fn refresh_node(&mut self, idx: usize, cap: usize) {
        if self.cover_count[idx] > 0 {
            self.comp_count[idx] = 1;
            self.left_cov[idx] = true;
            self.right_cov[idx] = true;
        } else if idx >= cap {
            self.comp_count[idx] = 0;
            self.left_cov[idx] = false;
            self.right_cov[idx] = false;
        } else {
            let l = idx << 1;
            let r = l | 1;
            let merge = u32::from(self.right_cov[l] && self.left_cov[r]);
            self.comp_count[idx] = self.comp_count[l] + self.comp_count[r] - merge;
            self.left_cov[idx] = self.left_cov[l];
            self.right_cov[idx] = self.right_cov[r];
        }
    }

    fn pull_cover(&mut self, mut p: usize, cap: usize) {
        self.refresh_node(p, cap);
        while p > 1 {
            p >>= 1;
            self.refresh_node(p, cap);
        }
    }
}

/// Unified flat-array segment tree combining D. T. Lee's $2m - 1$ elementary-interval
/// geometric skeleton with Al.Cash's iterative power-of-two lazy range engine.
///
/// Supports both:
/// - **Discrete array mode** (`build(values, op)`): $n$ unit cells $[i, i+1)$ of width $1$,
///   $O(\log n)$ range queries (`sum`, `min`, `max`, `argmin`, `argmax`), point updates,
///   lazy `range_add`/`range_assign`, and $O(\log n)$ tree-descent search (`find_first_ge`,
///   `prefix_lower_bound`).
/// - **Elementary-interval mode** (`from_endpoints` / `from_intervals`): $m$ sorted unique
///   endpoints induce $2m - 1$ alternating closed singletons $[e_i, e_i]$ (width $0$) and
///   open gaps $(e_i, e_{i+1})$ (width $e_{i+1} - e_i$), supporting exact closed/half-open/
///   open/point `insert_interval` & `delete_interval`, zero-duplicate canonical `stab(x)`,
///   $O(\log m)$ `stab_count(x)`/`value_at(x)`, exact `measure()`, `n_components()`,
///   `max_depth()`, and coordinate-addressed lazy range updates and integrals.
#[derive(Debug, Clone)]
pub struct SegmentTree {
    n: usize,
    cap: usize,
    height: u32,
    op: SegmentOp,
    /// Sorted unique endpoints for endpoint-partitioned trees (empty for discrete arrays).
    endpoints: Vec<f64>,
    widths: Vec<f64>,
    nodes: Vec<AggNode>,
    lazy: Vec<LazyTag>,
    registry: Option<IntervalRegistry>,
}

impl SegmentTree {
    fn from_leaves(values: &[f64], widths: Vec<f64>, endpoints: Vec<f64>, op: SegmentOp) -> Self {
        let n = values.len();
        if n == 0 {
            return Self {
                n: 0,
                cap: 0,
                height: 0,
                op,
                endpoints,
                widths: Vec::new(),
                nodes: Vec::new(),
                lazy: Vec::new(),
                registry: None,
            };
        }
        let cap = n.next_power_of_two();
        let height = cap.trailing_zeros();
        let mut nodes = vec![AggNode::EMPTY; 2 * cap];
        for i in 0..n {
            nodes[cap + i] = AggNode::leaf(i, values[i], widths[i]);
        }
        for i in (1..cap).rev() {
            nodes[i] = AggNode::combine(nodes[i << 1], nodes[(i << 1) | 1]);
        }
        Self {
            n,
            cap,
            height,
            op,
            endpoints,
            widths,
            nodes,
            lazy: vec![LazyTag::None; 2 * cap],
            registry: None,
        }
    }

    /// Builds a discrete unit-grid segment tree in $O(n)$ time from finite scalar values.
    pub fn build(values: &[f64], op: SegmentOp) -> Result<Self, TreeError> {
        if values.iter().any(|v| !v.is_finite()) {
            return Err(TreeError::NonFiniteValue(
                "values must be finite".to_string(),
            ));
        }
        let widths = vec![1.0_f64; values.len()];
        Ok(Self::from_leaves(values, widths, Vec::new(), op))
    }

    /// Builds an elementary-interval segment tree over a finite set of endpoint coordinates.
    ///
    /// Sorts and deduplicates `endpoints` into $e_0 < \dots < e_{m-1}$ and partitions
    /// $[e_0, e_{m-1}]$ into $2m - 1$ alternating closed singletons $[e_i, e_i]$ (width $0$)
    /// and open gaps $(e_i, e_{i+1})$ (width $e_{i+1} - e_i$), all initialized to `0.0`.
    pub fn from_endpoints(endpoints: &[f64], op: SegmentOp) -> Result<Self, TreeError> {
        if endpoints.iter().any(|v| !v.is_finite()) {
            return Err(TreeError::NonFiniteValue(
                "endpoints must be finite".to_string(),
            ));
        }
        let mut eps: Vec<f64> = endpoints.iter().map(|&v| norm_zero(v)).collect();
        eps.sort_by(f64::total_cmp);
        eps.dedup();
        if eps.is_empty() {
            return Ok(Self::from_leaves(&[], Vec::new(), Vec::new(), op));
        }
        let n = 2 * eps.len() - 1;
        let mut widths = vec![0.0_f64; n];
        for i in 0..eps.len() - 1 {
            widths[2 * i + 1] = eps[i + 1] - eps[i];
        }
        let zeros = vec![0.0_f64; n];
        Ok(Self::from_leaves(&zeros, widths, eps, op))
    }

    /// Builds an elementary-interval segment tree from geometric intervals `[lo, hi]`.
    ///
    /// Extracts sorted unique endpoints, constructs the $2m - 1$ elementary-interval
    /// skeleton, registers every interval into its $O(\log m)$ canonical nodes, and
    /// accumulates per-interval weights (default `1.0`) into the scalar depth field.
    pub fn from_intervals(
        intervals: &[[f64; 2]],
        boundary: IntervalBoundary,
        weights: Option<&[f64]>,
        op: SegmentOp,
    ) -> Result<Self, TreeError> {
        if let Some(w) = weights {
            if w.len() != intervals.len() {
                return Err(TreeError::InvalidParameter(format!(
                    "weights length {} does not match intervals length {}",
                    w.len(),
                    intervals.len()
                )));
            }
            if w.iter().any(|v| !v.is_finite()) {
                return Err(TreeError::NonFiniteValue(
                    "weights must be finite".to_string(),
                ));
            }
        }
        let mut eps = Vec::with_capacity(intervals.len() * 2);
        for &[lo, hi] in intervals {
            if !lo.is_finite() || !hi.is_finite() {
                return Err(TreeError::NonFiniteValue(
                    "interval endpoints must be finite".to_string(),
                ));
            }
            if lo > hi {
                return Err(TreeError::InvalidParameter(format!(
                    "interval lower bound {lo} exceeds upper bound {hi}"
                )));
            }
            eps.push(norm_zero(lo));
            eps.push(norm_zero(hi));
        }
        let mut tree = Self::from_endpoints(&eps, op)?;
        for (idx, &[lo, hi]) in intervals.iter().enumerate() {
            let w = weights.map_or(1.0, |ws| ws[idx]);
            tree.insert_interval(lo, hi, boundary, w)?;
        }
        Ok(tree)
    }

    /// Configured default aggregation operation for [`RangeAggregate::query`].
    pub fn op(&self) -> SegmentOp {
        self.op
    }

    /// Number of elementary leaves (`n` for discrete arrays, `2m - 1` for endpoint trees).
    pub fn len(&self) -> usize {
        self.n
    }

    /// Returns `true` when the tree contains zero elementary leaves.
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Returns `true` when constructed over real endpoint coordinates.
    pub fn has_endpoints(&self) -> bool {
        !self.endpoints.is_empty()
    }

    /// Sorted unique real endpoints (empty for discrete unit-grid trees).
    pub fn endpoints(&self) -> &[f64] {
        &self.endpoints
    }

    /// Number of currently active registered geometric intervals.
    pub fn num_intervals(&self) -> usize {
        self.registry.as_ref().map_or(0, |r| r.active_count)
    }

    /// Power-of-two internal leaf capacity (`0` when empty).
    pub fn capacity(&self) -> usize {
        self.cap
    }

    /// Representative coordinate of elementary leaf `index` (endpoint `e_i` for singletons,
    /// midpoint `(e_i + e_{i+1}) / 2` for open gaps, or `index as f64` for discrete arrays).
    #[must_use]
    pub fn leaf_coordinate(&self, index: usize) -> Option<f64> {
        if index >= self.n {
            return None;
        }
        if self.endpoints.is_empty() {
            return Some(index as f64);
        }
        if index.is_multiple_of(2) {
            Some(self.endpoints[index / 2])
        } else {
            let i = index / 2;
            Some(0.5 * (self.endpoints[i] + self.endpoints[i + 1]))
        }
    }

    /// Maps a finite coordinate `x` to its containing elementary leaf index, or `None` if outside.
    pub fn coord_to_leaf(&self, x: f64) -> Option<usize> {
        if self.endpoints.is_empty() || !x.is_finite() {
            return None;
        }
        let x = norm_zero(x);
        if x < self.endpoints[0] || x > *self.endpoints.last()? {
            return None;
        }
        match self.endpoints.binary_search_by(|e| e.total_cmp(&x)) {
            Ok(i) => Some(2 * i),
            Err(i) => Some(2 * i - 1),
        }
    }

    fn exact_interval_leaves(
        &self,
        lo: f64,
        hi: f64,
        boundary: IntervalBoundary,
    ) -> Result<(usize, usize), TreeError> {
        if self.endpoints.is_empty() {
            return Err(TreeError::InvalidParameter(
                "coordinate interval operations require a tree built with from_endpoints or from_intervals".to_string(),
            ));
        }
        if !lo.is_finite() || !hi.is_finite() {
            return Err(TreeError::NonFiniteValue(
                "interval endpoints must be finite".to_string(),
            ));
        }
        let lo = norm_zero(lo);
        let hi = norm_zero(hi);
        if lo > hi {
            return Err(TreeError::InvalidParameter(format!(
                "interval lower bound {lo} exceeds upper bound {hi}"
            )));
        }
        let i = self
            .endpoints
            .binary_search_by(|e| e.total_cmp(&lo))
            .map_err(|_| {
                TreeError::InvalidParameter(format!(
                    "lower endpoint {lo} is not in the tree's endpoint universe"
                ))
            })?;
        let j = self
            .endpoints
            .binary_search_by(|e| e.total_cmp(&hi))
            .map_err(|_| {
                TreeError::InvalidParameter(format!(
                    "upper endpoint {hi} is not in the tree's endpoint universe"
                ))
            })?;
        let (l, r) = match boundary {
            IntervalBoundary::Closed => (2 * i, 2 * j + 1),
            IntervalBoundary::LeftClosed => (2 * i, 2 * j),
            IntervalBoundary::RightClosed => (2 * i + 1, 2 * j + 1),
            IntervalBoundary::Open => (2 * i + 1, 2 * j),
        };
        if l >= r { Ok((0, 0)) } else { Ok((l, r)) }
    }

    /// Maps an arbitrary coordinate window `(lo, hi, boundary)` onto the elementary leaves
    /// intersecting it (with optional clipped left/right partial gap widths for exact integrals).
    fn arbitrary_window_leaves(
        &self,
        lo: f64,
        hi: f64,
        boundary: IntervalBoundary,
    ) -> Result<WindowLeaves, TreeError> {
        if self.endpoints.is_empty() {
            return Err(TreeError::InvalidParameter(
                "coordinate queries require a tree built with from_endpoints or from_intervals"
                    .to_string(),
            ));
        }
        if !lo.is_finite() || !hi.is_finite() {
            return Err(TreeError::NonFiniteValue(
                "query bounds must be finite".to_string(),
            ));
        }
        let lo = norm_zero(lo);
        let hi = norm_zero(hi);
        if lo > hi {
            return Err(TreeError::InvalidParameter(format!(
                "query lower bound {lo} exceeds upper bound {hi}"
            )));
        }
        if lo == hi && boundary != IntervalBoundary::Closed {
            return Ok(WindowLeaves::EMPTY);
        }
        let e_min = self.endpoints[0];
        let e_max = self.endpoints[self.endpoints.len() - 1];
        if hi < e_min || lo > e_max {
            return Ok(WindowLeaves::EMPTY);
        }
        if hi == e_min
            && matches!(
                boundary,
                IntervalBoundary::LeftClosed | IntervalBoundary::Open
            )
        {
            return Ok(WindowLeaves::EMPTY);
        }
        if lo == e_max
            && matches!(
                boundary,
                IntervalBoundary::RightClosed | IntervalBoundary::Open
            )
        {
            return Ok(WindowLeaves::EMPTY);
        }

        // Handle strictly-inside-one-open-gap case directly.
        let lo_pos = self.endpoints.binary_search_by(|e| e.total_cmp(&lo));
        let hi_pos = self.endpoints.binary_search_by(|e| e.total_cmp(&hi));
        if let (Err(il), Err(ih)) = (lo_pos, hi_pos)
            && il == ih
            && il > 0
            && il < self.endpoints.len()
        {
            let gap_leaf = 2 * il - 1;
            return Ok(WindowLeaves {
                full_l: 0,
                full_r: 0,
                left_partial: Some((gap_leaf, hi - lo)),
                right_partial: None,
            });
        }

        let (full_l, left_partial) = match lo_pos {
            Ok(i) => {
                let start = match boundary {
                    IntervalBoundary::Closed | IntervalBoundary::LeftClosed => 2 * i,
                    IntervalBoundary::RightClosed | IntervalBoundary::Open => 2 * i + 1,
                };
                (start.min(self.n), None)
            }
            Err(i) => {
                if i == 0 {
                    (0, None)
                } else {
                    let gap_leaf = 2 * i - 1;
                    let w = self.endpoints[i] - lo;
                    (2 * i, Some((gap_leaf, w)))
                }
            }
        };

        let (full_r, right_partial) = match hi_pos {
            Ok(j) => {
                let end = match boundary {
                    IntervalBoundary::Closed | IntervalBoundary::RightClosed => 2 * j + 1,
                    IntervalBoundary::LeftClosed | IntervalBoundary::Open => 2 * j,
                };
                (end.min(self.n), None)
            }
            Err(j) => {
                if j >= self.endpoints.len() {
                    (self.n, None)
                } else {
                    let gap_leaf = 2 * j - 1;
                    let w = hi - self.endpoints[j - 1];
                    (2 * j - 1, Some((gap_leaf, w)))
                }
            }
        };

        let (fl, fr) = if full_l < full_r {
            (full_l, full_r)
        } else {
            (0, 0)
        };
        Ok(WindowLeaves {
            full_l: fl,
            full_r: fr,
            left_partial,
            right_partial,
        })
    }

    fn apply_node(&mut self, idx: usize, tag: LazyTag) {
        self.nodes[idx] = self.nodes[idx].apply(tag);
        if idx < self.cap {
            self.lazy[idx] = self.lazy[idx].compose(tag);
        }
    }

    fn push_node(&mut self, i: usize) {
        let tag = self.lazy[i];
        if tag != LazyTag::None {
            self.apply_node(i << 1, tag);
            self.apply_node((i << 1) | 1, tag);
            self.lazy[i] = LazyTag::None;
        }
    }

    fn push_path(&mut self, leaf_pos: usize) {
        for s in (1..=self.height).rev() {
            let i = leaf_pos >> s;
            if i != 0 {
                self.push_node(i);
            }
        }
    }

    fn pull_path(&mut self, mut p: usize) {
        while p > 1 {
            p >>= 1;
            if self.lazy[p] == LazyTag::None {
                self.nodes[p] = AggNode::combine(self.nodes[p << 1], self.nodes[(p << 1) | 1]);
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
        while l < r {
            if (l & 1) == 1 {
                self.apply_node(l, tag);
                l += 1;
            }
            if (r & 1) == 1 {
                r -= 1;
                self.apply_node(r, tag);
            }
            l >>= 1;
            r >>= 1;
        }
        self.pull_path(l0);
        self.pull_path(r0 - 1);
        Ok(())
    }

    fn query_agg(&mut self, start: usize, end: usize) -> Result<AggNode, TreeError> {
        self.validate_range(start, end)?;
        if start == end {
            return Ok(AggNode::EMPTY);
        }
        let l0 = start + self.cap;
        let r0 = end + self.cap;
        self.push_path(l0);
        self.push_path(r0 - 1);

        let mut res_left = AggNode::EMPTY;
        let mut res_right = AggNode::EMPTY;
        let mut l = l0;
        let mut r = r0;
        while l < r {
            if (l & 1) == 1 {
                res_left = AggNode::combine(res_left, self.nodes[l]);
                l += 1;
            }
            if (r & 1) == 1 {
                r -= 1;
                res_right = AggNode::combine(self.nodes[r], res_right);
            }
            l >>= 1;
            r >>= 1;
        }
        Ok(AggNode::combine(res_left, res_right))
    }

    fn leaf_value(&mut self, leaf_idx: usize) -> f64 {
        let p = leaf_idx + self.cap;
        self.push_path(p);
        self.nodes[p].min_val
    }

    /// Adds `delta` to every elementary leaf in `[start, end)` in $O(\log N)$ time.
    pub fn range_add(&mut self, start: usize, end: usize, delta: f64) -> Result<(), TreeError> {
        if !delta.is_finite() {
            return Err(TreeError::NonFiniteValue(
                "values must be finite".to_string(),
            ));
        }
        self.apply_range(start, end, LazyTag::Add(delta))
    }

    /// Assigns `value` to every elementary leaf in `[start, end)` in $O(\log N)$ time.
    pub fn range_assign(&mut self, start: usize, end: usize, value: f64) -> Result<(), TreeError> {
        if !value.is_finite() {
            return Err(TreeError::NonFiniteValue(
                "values must be finite".to_string(),
            ));
        }
        self.apply_range(start, end, LazyTag::Assign(value))
    }

    /// Adds `delta` across the endpoint-aligned coordinate interval `(lo, hi, boundary)`.
    pub fn range_add_coord(
        &mut self,
        lo: f64,
        hi: f64,
        delta: f64,
        boundary: IntervalBoundary,
    ) -> Result<(), TreeError> {
        if !delta.is_finite() {
            return Err(TreeError::NonFiniteValue(
                "values must be finite".to_string(),
            ));
        }
        let (l, r) = self.exact_interval_leaves(lo, hi, boundary)?;
        self.apply_range(l, r, LazyTag::Add(delta))
    }

    /// Assigns `value` across the endpoint-aligned coordinate interval `(lo, hi, boundary)`.
    pub fn range_assign_coord(
        &mut self,
        lo: f64,
        hi: f64,
        value: f64,
        boundary: IntervalBoundary,
    ) -> Result<(), TreeError> {
        if !value.is_finite() {
            return Err(TreeError::NonFiniteValue(
                "values must be finite".to_string(),
            ));
        }
        let (l, r) = self.exact_interval_leaves(lo, hi, boundary)?;
        self.apply_range(l, r, LazyTag::Assign(value))
    }

    /// Evaluates the configured range aggregate over an arbitrary coordinate window.
    ///
    /// For `SegmentOp::Sum`, computes the exact piecewise-constant integral $\int_{lo}^{hi} f(x)\,dx$
    /// including exact clipping when `lo` or `hi` lies inside an open elementary gap.
    pub fn query_coord(
        &mut self,
        lo: f64,
        hi: f64,
        boundary: IntervalBoundary,
    ) -> Result<SegmentValue, TreeError> {
        let win = self.arbitrary_window_leaves(lo, hi, boundary)?;
        Ok(self.eval_window_agg(win)?.extract(self.op))
    }

    fn eval_window_agg(&mut self, win: WindowLeaves) -> Result<AggNode, TreeError> {
        let mut agg = AggNode::EMPTY;
        if let Some((leaf, w)) = win.left_partial {
            let v = self.leaf_value(leaf);
            agg = AggNode::combine(agg, AggNode::leaf(leaf, v, w));
        }
        if win.full_l < win.full_r {
            let mid = self.query_agg(win.full_l, win.full_r)?;
            agg = AggNode::combine(agg, mid);
        }
        if let Some((leaf, w)) = win.right_partial {
            let v = self.leaf_value(leaf);
            agg = AggNode::combine(agg, AggNode::leaf(leaf, v, w));
        }
        Ok(agg)
    }

    /// Semi-dynamically inserts an endpoint-aligned interval `(lo, hi, boundary)` with `weight`.
    ///
    /// Registers the returned zero-based interval ID into the $O(\log m)$ canonical nodes
    /// $\mathcal{C}(I)$, adds `weight` to the scalar field, and updates Bentley's cover/component
    /// invariants in $O(\log m)$ time.
    pub fn insert_interval(
        &mut self,
        lo: f64,
        hi: f64,
        boundary: IntervalBoundary,
        weight: f64,
    ) -> Result<u32, TreeError> {
        if !weight.is_finite() {
            return Err(TreeError::NonFiniteValue(
                "weight must be finite".to_string(),
            ));
        }
        let (leaf_l, leaf_r) = self.exact_interval_leaves(lo, hi, boundary)?;
        let heap_len = 2 * self.cap;
        let reg = self.registry.get_or_insert_with(IntervalRegistry::default);
        reg.ensure_allocated(heap_len);

        let id = reg.intervals.len() as u32;
        reg.intervals.push(StoredInterval {
            lo: norm_zero(lo),
            hi: norm_zero(hi),
            boundary,
            weight,
            leaf_l,
            leaf_r,
            active: true,
        });
        reg.active_count += 1;

        if leaf_l < leaf_r {
            let cap = self.cap;
            let mut l = leaf_l + cap;
            let mut r = leaf_r + cap;
            while l < r {
                if (l & 1) == 1 {
                    reg.canonical[l].push(id);
                    reg.cover_count[l] += 1;
                    reg.pull_cover(l, cap);
                    l += 1;
                }
                if (r & 1) == 1 {
                    r -= 1;
                    reg.canonical[r].push(id);
                    reg.cover_count[r] += 1;
                    reg.pull_cover(r, cap);
                }
                l >>= 1;
                r >>= 1;
            }
            if weight != 0.0 {
                self.apply_range(leaf_l, leaf_r, LazyTag::Add(weight))?;
            }
        }
        Ok(id)
    }

    /// Semi-dynamically deletes a previously inserted interval by its `interval_id`.
    ///
    /// Returns `true` if the interval was active and removed, or `false` if already deleted.
    pub fn delete_interval(&mut self, interval_id: u32) -> Result<bool, TreeError> {
        let idx = interval_id as usize;
        let Some(reg) = self.registry.as_mut() else {
            return Err(TreeError::InvalidParameter(format!(
                "interval_id {interval_id} out of range (no intervals registered)"
            )));
        };
        if idx >= reg.intervals.len() {
            return Err(TreeError::InvalidParameter(format!(
                "interval_id {interval_id} out of range for {} intervals",
                reg.intervals.len()
            )));
        }
        let item = reg.intervals[idx];
        if !item.active {
            return Ok(false);
        }
        reg.intervals[idx].active = false;
        reg.active_count -= 1;

        if item.leaf_l < item.leaf_r {
            let cap = self.cap;
            let mut l = item.leaf_l + cap;
            let mut r = item.leaf_r + cap;
            while l < r {
                if (l & 1) == 1 {
                    if let Some(pos) = reg.canonical[l].iter().position(|&v| v == interval_id) {
                        reg.canonical[l].swap_remove(pos);
                    }
                    reg.cover_count[l] -= 1;
                    reg.pull_cover(l, cap);
                    l += 1;
                }
                if (r & 1) == 1 {
                    r -= 1;
                    if let Some(pos) = reg.canonical[r].iter().position(|&v| v == interval_id) {
                        reg.canonical[r].swap_remove(pos);
                    }
                    reg.cover_count[r] -= 1;
                    reg.pull_cover(r, cap);
                }
                l >>= 1;
                r >>= 1;
            }
            if item.weight != 0.0 {
                self.apply_range(item.leaf_l, item.leaf_r, LazyTag::Add(-item.weight))?;
            }
        }
        Ok(true)
    }

    /// Returns all active registered interval IDs containing coordinate `x` in $O(\log m + k)$ time.
    ///
    /// Walks the root-to-leaf path $\mathcal{P}(x)$ in the canonical segment tree; every
    /// matching interval appears at most once (zero duplicates).
    pub fn stab(&self, x: f64) -> Result<Vec<u32>, TreeError> {
        if !x.is_finite() {
            return Err(TreeError::NonFiniteValue(
                "probe coordinate must be finite".to_string(),
            ));
        }
        let Some(reg) = self.registry.as_ref() else {
            return Ok(Vec::new());
        };
        let Some(leaf) = self.coord_to_leaf(x) else {
            return Ok(Vec::new());
        };
        let mut hits = Vec::new();
        let mut p = leaf + self.cap;
        while p >= 1 {
            hits.extend_from_slice(&reg.canonical[p]);
            p >>= 1;
        }
        hits.sort_unstable();
        Ok(hits)
    }

    /// Evaluates the scalar value (or weighted stabbing multiplicity) at coordinate `x` in $O(\log m)$ time.
    pub fn value_at(&mut self, x: f64) -> Result<f64, TreeError> {
        if !x.is_finite() {
            return Err(TreeError::NonFiniteValue(
                "probe coordinate must be finite".to_string(),
            ));
        }
        let Some(leaf) = self.coord_to_leaf(x) else {
            return Ok(0.0);
        };
        Ok(self.leaf_value(leaf))
    }

    /// Returns the stabbing cover count / multiplicity at coordinate `x` in $O(\log m)$ time.
    ///
    /// Uses Bentley's exact integer cover counters when intervals are registered; otherwise
    /// returns the non-negative scalar value at `x` (`0.0` outside the endpoint domain).
    pub fn stab_count(&mut self, x: f64) -> Result<f64, TreeError> {
        if !x.is_finite() {
            return Err(TreeError::NonFiniteValue(
                "probe coordinate must be finite".to_string(),
            ));
        }
        let Some(leaf) = self.coord_to_leaf(x) else {
            return Ok(0.0);
        };
        if let Some(reg) = self.registry.as_ref() {
            let mut total = 0u64;
            let mut p = leaf + self.cap;
            while p >= 1 {
                total += u64::from(reg.cover_count[p]);
                p >>= 1;
            }
            return Ok(total as f64);
        }
        Ok(self.leaf_value(leaf))
    }

    /// Computes the exact Lebesgue measure (total covered length where value $> 0$).
    ///
    /// Runs in **$O(1)$** time when `range` is `None` (full domain) and **$O(\log N)$** time
    /// for any sub-window `Some((lo, hi))`, including exact clipping inside open gaps.
    pub fn measure(&mut self, range: Option<(f64, f64)>) -> Result<f64, TreeError> {
        if self.n == 0 {
            return Ok(0.0);
        }
        let agg = match range {
            None => self.nodes[1],
            Some((lo, hi)) => {
                let win = self.arbitrary_window_leaves(lo, hi, IntervalBoundary::Closed)?;
                self.eval_window_agg(win)?
            }
        };
        if agg.is_empty() {
            return Ok(0.0);
        }
        if agg.min_val < -1e-12 {
            return Err(TreeError::InvalidParameter(format!(
                "measure requires non-negative values, found minimum {}",
                agg.min_val
            )));
        }
        if agg.min_val <= 1e-12 {
            Ok((agg.total_width - agg.min_width).max(0.0))
        } else {
            Ok(agg.total_width)
        }
    }

    /// Returns the number of maximal disjoint connected components in the active interval union
    /// in **$O(1)$** time (when intervals are registered) or $O(N)$ over the scalar support $\{x : a(x) > 0\}$.
    pub fn n_components(&self) -> usize {
        if self.n == 0 {
            return 0;
        }
        if let Some(reg) = self.registry.as_ref() {
            return reg.comp_count[1] as usize;
        }
        let vals = self.to_vec();
        let mut count = 0usize;
        let mut in_comp = false;
        for v in vals {
            if v > 0.0 {
                if !in_comp {
                    count += 1;
                    in_comp = true;
                }
            } else {
                in_comp = false;
            }
        }
        count
    }

    /// Returns `(max_value, representative_coord)` achieving maximum depth over the domain
    /// or over an arbitrary coordinate sub-window `Some((lo, hi))`.
    pub fn max_depth(
        &mut self,
        range: Option<(f64, f64)>,
    ) -> Result<(f64, Option<f64>), TreeError> {
        if self.n == 0 {
            return Ok((f64::NEG_INFINITY, None));
        }
        let agg = match range {
            None => self.nodes[1],
            Some((lo, hi)) => {
                let win = self.arbitrary_window_leaves(lo, hi, IntervalBoundary::Closed)?;
                self.eval_window_agg(win)?
            }
        };
        if agg.is_empty() {
            return Ok((f64::NEG_INFINITY, None));
        }
        let coord = self.leaf_coordinate(agg.max_idx as usize);
        Ok((agg.max_val, coord))
    }

    /// Finds the smallest leaf index $i \in [\text{start}, \text{end})$ with `value[i] >= threshold`
    /// in **$O(\log N)$** time via top-down tree descent.
    pub fn find_first_ge(
        &mut self,
        start: usize,
        end: usize,
        threshold: f64,
    ) -> Result<Option<usize>, TreeError> {
        self.validate_range(start, end)?;
        if threshold.is_nan() {
            return Err(TreeError::NonFiniteValue(
                "threshold must not be NaN".to_string(),
            ));
        }
        if start == end || self.n == 0 {
            return Ok(None);
        }
        Ok(self.descend_first_ge(1, 0, self.cap, start, end, threshold))
    }

    fn descend_first_ge(
        &mut self,
        node: usize,
        nl: usize,
        nr: usize,
        ql: usize,
        qr: usize,
        threshold: f64,
    ) -> Option<usize> {
        if nr <= ql
            || nl >= qr
            || self.nodes[node].is_empty()
            || self.nodes[node].max_val < threshold
        {
            return None;
        }
        if node >= self.cap {
            let idx = node - self.cap;
            return (idx < self.n).then_some(idx);
        }
        self.push_node(node);
        let mid = (nl + nr) >> 1;
        if let Some(found) = self.descend_first_ge(node << 1, nl, mid, ql, qr, threshold) {
            return Some(found);
        }
        self.descend_first_ge((node << 1) | 1, mid, nr, ql, qr, threshold)
    }

    /// Finds the smallest leaf index $i \in [0, N)$ whose weighted prefix sum
    /// $\sum_{j=0}^{i} w_j a_j \ge \text{target}$ in **$O(\log N)$** time.
    ///
    /// Requires all leaf values to be non-negative.
    pub fn prefix_lower_bound(&mut self, target: f64) -> Result<Option<usize>, TreeError> {
        if !target.is_finite() {
            return Err(TreeError::NonFiniteValue(
                "target must be finite".to_string(),
            ));
        }
        if self.n == 0 {
            return Ok(None);
        }
        if self.nodes[1].min_val < 0.0 {
            return Err(TreeError::InvalidParameter(format!(
                "prefix_lower_bound requires non-negative values, found minimum {}",
                self.nodes[1].min_val
            )));
        }
        if target <= 0.0 {
            return Ok(Some(0));
        }
        if self.nodes[1].sum < target {
            return Ok(None);
        }
        let mut node = 1usize;
        let mut rem = target;
        while node < self.cap {
            self.push_node(node);
            let left = node << 1;
            if self.nodes[left].sum >= rem {
                node = left;
            } else {
                rem -= self.nodes[left].sum;
                node = left | 1;
            }
        }
        let idx = node - self.cap;
        Ok((idx < self.n).then_some(idx))
    }

    /// Materializes all `n` leaf scalar values without mutating pending lazy tags.
    pub fn to_vec(&self) -> Vec<f64> {
        if self.n == 0 {
            return Vec::new();
        }
        let nodes = self.materialized_heap();
        (0..self.n).map(|i| nodes[self.cap + i].min_val).collect()
    }

    fn materialized_heap(&self) -> Vec<AggNode> {
        let mut nodes = self.nodes.clone();
        let mut lazy = self.lazy.clone();
        for i in 1..self.cap {
            let tag = lazy[i];
            if tag != LazyTag::None {
                let left = i << 1;
                let right = left | 1;
                nodes[left] = nodes[left].apply(tag);
                nodes[right] = nodes[right].apply(tag);
                if left < self.cap {
                    lazy[left] = lazy[left].compose(tag);
                    lazy[right] = lazy[right].compose(tag);
                }
                lazy[i] = LazyTag::None;
            }
        }
        nodes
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
                endpoints: self.endpoints.clone(),
                intervals: Vec::new(),
            };
        }
        let nodes = self.materialized_heap();
        let values = (0..self.n).map(|i| nodes[self.cap + i].min_val).collect();
        let tree_values = nodes
            .iter()
            .map(|node| node.extract(self.op).value)
            .collect();
        let mut intervals = Vec::new();
        if let Some(reg) = self.registry.as_ref() {
            for iv in &reg.intervals {
                if iv.active {
                    intervals.push(iv.lo);
                    intervals.push(iv.hi);
                }
            }
        }
        SegmentTreeStructure {
            n: self.n,
            cap: self.cap,
            op: self.op.name().to_string(),
            values,
            tree_values,
            endpoints: self.endpoints.clone(),
            intervals,
        }
    }
}

impl RangeAggregate<SegmentValue> for SegmentTree {
    fn len(&self) -> usize {
        self.n
    }

    fn query(&mut self, start: usize, end: usize) -> Result<SegmentValue, TreeError> {
        let agg = self.query_agg(start, end)?;
        Ok(agg.extract(self.op))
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
        self.nodes[p] = AggNode::leaf(index, value, self.widths[index]);
        self.pull_path(p);
        Ok(())
    }
}

/// Computes the exact area of the union of axis-aligned 2D rectangles `[x0, y0, x1, y1]`
/// in $O(n \log n)$ time and $O(n)$ space using a 1D elementary-interval [`SegmentTree`]
/// sweep line (Bentley 1977 / Klee's measure problem).
pub fn union_area_2d(rectangles: &[[f64; 4]]) -> Result<f64, TreeError> {
    let mut ys = Vec::with_capacity(rectangles.len() * 2);
    let mut events: Vec<(f64, i8, f64, f64)> = Vec::with_capacity(rectangles.len() * 2);
    for &[x0, y0, x1, y1] in rectangles {
        if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
            return Err(TreeError::NonFiniteValue(
                "rectangle coordinates must be finite".to_string(),
            ));
        }
        if x0 > x1 || y0 > y1 {
            return Err(TreeError::InvalidParameter(format!(
                "invalid rectangle [{x0}, {y0}, {x1}, {y1}]"
            )));
        }
        if x0 == x1 || y0 == y1 {
            continue;
        }
        ys.push(y0);
        ys.push(y1);
        events.push((norm_zero(x0), 1, norm_zero(y0), norm_zero(y1)));
        events.push((norm_zero(x1), -1, norm_zero(y0), norm_zero(y1)));
    }
    if events.is_empty() {
        return Ok(0.0);
    }
    events.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
    let mut seg = SegmentTree::from_endpoints(&ys, SegmentOp::Sum)?;
    let mut area = 0.0_f64;
    let mut prev_x = events[0].0;
    let mut i = 0usize;
    while i < events.len() {
        let x = events[i].0;
        let dx = x - prev_x;
        if dx > 0.0 {
            area += dx * seg.measure(None)?;
        }
        while i < events.len() && events[i].0 == x {
            let (_, delta, y0, y1) = events[i];
            seg.range_add_coord(y0, y1, f64::from(delta), IntervalBoundary::LeftClosed)?;
            i += 1;
        }
        prev_x = x;
    }
    Ok(area)
}

/// Computes the exact perimeter of the union of axis-aligned 2D rectangles `[x0, y0, x1, y1]`
/// in $O(n \log n)$ time and $O(n)$ space using a 1D elementary-interval [`SegmentTree`]
/// sweep line (Bentley 1977 / Lee Ch. 18).
///
/// At each sweep coordinate $x$, opening (`+1`) events are processed before closing (`-1`)
/// events so the vertical boundary equals $|M(S_\cup) - M(S_-)| + |M(S_+) - M(S_\cup)| = M(S_- \triangle S_+)$
/// without double-counting shared vertical edges.
pub fn union_perimeter_2d(rectangles: &[[f64; 4]]) -> Result<f64, TreeError> {
    let mut ys = Vec::with_capacity(rectangles.len() * 2);
    let mut events: Vec<(f64, i8, usize, f64, f64)> = Vec::with_capacity(rectangles.len() * 2);
    for (idx, &[x0, y0, x1, y1]) in rectangles.iter().enumerate() {
        if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
            return Err(TreeError::NonFiniteValue(
                "rectangle coordinates must be finite".to_string(),
            ));
        }
        if x0 > x1 || y0 > y1 {
            return Err(TreeError::InvalidParameter(format!(
                "invalid rectangle [{x0}, {y0}, {x1}, {y1}]"
            )));
        }
        if x0 == x1 || y0 == y1 {
            continue;
        }
        ys.push(y0);
        ys.push(y1);
        events.push((norm_zero(x0), 1, idx, norm_zero(y0), norm_zero(y1)));
        events.push((norm_zero(x1), -1, idx, norm_zero(y0), norm_zero(y1)));
    }
    if events.is_empty() {
        return Ok(0.0);
    }
    // Sort by ascending x, with +1 (open) events strictly before -1 (close) events at equal x.
    events.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
    let mut seg = SegmentTree::from_endpoints(&ys, SegmentOp::Sum)?;
    let mut active_ids = vec![u32::MAX; rectangles.len()];
    let mut perimeter = 0.0_f64;
    let mut prev_x = events[0].0;
    let mut prev_measure = 0.0_f64;
    let mut i = 0usize;
    while i < events.len() {
        let x = events[i].0;
        let dx = x - prev_x;
        if dx > 0.0 {
            perimeter += 2.0 * dx * (seg.n_components() as f64);
        }
        // Apply all +1 events at x first, measuring M(S_cup) - M(S_-).
        while i < events.len() && events[i].0 == x && events[i].1 > 0 {
            let (_, _, rect_idx, y0, y1) = events[i];
            let id = seg.insert_interval(y0, y1, IntervalBoundary::LeftClosed, 1.0)?;
            active_ids[rect_idx] = id;
            i += 1;
        }
        let mid_measure = seg.measure(None)?;
        perimeter += (mid_measure - prev_measure).abs();
        // Apply all -1 events at x next, measuring M(S_cup) - M(S_+).
        while i < events.len() && events[i].0 == x && events[i].1 < 0 {
            let (_, _, rect_idx, _, _) = events[i];
            let id = active_ids[rect_idx];
            if id != u32::MAX {
                seg.delete_interval(id)?;
                active_ids[rect_idx] = u32::MAX;
            }
            i += 1;
        }
        let next_measure = seg.measure(None)?;
        perimeter += (next_measure - mid_measure).abs();
        prev_measure = next_measure;
        prev_x = x;
    }
    Ok(perimeter)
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

    /// Number of centered split nodes in the interval tree.
    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Maximum depth of the centered interval tree (`0` when empty or a single node).
    pub fn height(&self) -> u32 {
        if self.nodes.len() <= 1 {
            return 0;
        }
        let mut max_d = 0u32;
        let mut stack = vec![(0usize, 0u32)];
        while let Some((nid, depth)) = stack.pop() {
            max_d = max_d.max(depth);
            let node = &self.nodes[nid];
            if node.left != NO_CHILD {
                stack.push((node.left, depth + 1));
            }
            if node.right != NO_CHILD {
                stack.push((node.right, depth + 1));
            }
        }
        max_d
    }

    /// Returns `(min_endpoint, max_endpoint)` over all indexed intervals, or `None` when empty.
    pub fn bounds(&self) -> Option<(f64, f64)> {
        let first = *self.endpoints.first()?;
        let last = *self.endpoints.last()?;
        Some((first, last))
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
