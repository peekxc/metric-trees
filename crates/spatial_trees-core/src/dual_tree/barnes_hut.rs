//! Generic hierarchical Barnes-Hut kernel summation over 2D [`QuadTree`] partitions.
//!
//! Decouples the spatial traversal and opening criterion ($s / d < \theta$) from both the
//! per-cell moment summary ([`CellSummary`]) and the pairwise interaction kernel
//! ([`KernelSum`]), supporting zeroth-order centroid summaries ([`CentroidSummary`]),
//! second-order central-moment summaries ([`QuadraticSummary`]), and arbitrary user-defined
//! geometric or statistical expansions.

use crate::quadtree::QuadTree;
use crate::tree::{MetricTree, tree_postorder};
use crate::types::{NULL_NODE, NodeId, PointId, TreeError};

/// Associative geometric summary accumulated bottom-up over every cell of a [`QuadTree`].
pub trait CellSummary: Clone + Send + Sync {
    /// Per-source value type (for example, scalar weight `f64` or vector coefficient `[f64; 2]`).
    type Value: Copy + Send + Sync;

    /// Returns the empty-cell identity summary.
    fn zero() -> Self;

    /// Constructs a leaf summary from a single point at `pos` with source value `value`.
    fn from_point(pos: [f64; 2], value: Self::Value) -> Self;

    /// Combines two child cell summaries into their parent summary.
    fn merge(&self, other: &Self) -> Self;

    /// Returns the representative expansion center `[x, y]` used by the opening criterion.
    fn center(&self) -> [f64; 2];

    /// Returns `true` when this cell summary carries zero weight/contribution.
    fn is_empty(&self) -> bool;
}

/// Pairwise near-field and cell-level far-field kernel evaluated via Barnes-Hut.
pub trait KernelSum<S: CellSummary>: Send + Sync {
    /// Per-target accumulated output type (for example, `[f64; 2]` vector or `f64` scalar).
    type Output: Copy + Default + Send + Sync;

    /// Exact point-to-point evaluation from source `(src_pos, value)` at `target`.
    fn direct(&self, target: [f64; 2], src_pos: [f64; 2], value: S::Value) -> Self::Output;

    /// Far-field cell approximation evaluated from `summary` at `target`.
    fn far_field(&self, target: [f64; 2], summary: &S) -> Self::Output;

    /// Accumulates `delta` into `acc`.
    fn accumulate(&self, acc: &mut Self::Output, delta: Self::Output);
}

/// Diagnostic counters emitted by [`evaluate_barnes_hut`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BarnesHutStats {
    /// Total exact point-to-point direct kernel evaluations performed.
    pub direct_evals: u64,
    /// Total far-field cell approximations accepted via $s / d < \theta$.
    pub far_field_evals: u64,
}

/// Zeroth-order cell summary storing total scalar weight and weighted centroid.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CentroidSummary {
    /// Accumulated scalar weight $W = \sum_i w_i$.
    pub weight: f64,
    /// Weighted centroid $c = W^{-1} \sum_i w_i x_i$.
    pub centroid: [f64; 2],
}

impl CellSummary for CentroidSummary {
    type Value = f64;

    #[inline]
    fn zero() -> Self {
        Self {
            weight: 0.0,
            centroid: [0.0, 0.0],
        }
    }

    #[inline]
    fn from_point(pos: [f64; 2], value: f64) -> Self {
        Self {
            weight: value,
            centroid: pos,
        }
    }

    #[inline]
    fn merge(&self, other: &Self) -> Self {
        let total = self.weight + other.weight;
        if total == 0.0 {
            return Self::zero();
        }
        Self {
            weight: total,
            centroid: [
                (self.weight * self.centroid[0] + other.weight * other.centroid[0]) / total,
                (self.weight * self.centroid[1] + other.weight * other.centroid[1]) / total,
            ],
        }
    }

    #[inline]
    fn center(&self) -> [f64; 2] {
        self.centroid
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.weight == 0.0
    }
}

/// Second-order cell summary storing weight, weighted centroid, and central second moments.
///
/// Child summaries merge exactly via the parallel-axis / Huygens–Steiner identity,
/// reducing second-order Taylor truncation error from $O((s / d)^2)$ to $O((s / d)^3)$
/// at equal opening angle $\theta$.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct QuadraticSummary {
    /// Accumulated scalar weight $W = \sum_i w_i$.
    pub weight: f64,
    /// Weighted centroid $c = W^{-1} \sum_i w_i x_i$.
    pub centroid: [f64; 2],
    /// Central second moment $M_{xx} = \sum_i w_i (x_i - c_x)^2$.
    pub m_xx: f64,
    /// Central cross moment $M_{xy} = \sum_i w_i (x_i - c_x)(y_i - c_y)$.
    pub m_xy: f64,
    /// Central second moment $M_{yy} = \sum_i w_i (y_i - c_y)^2$.
    pub m_yy: f64,
}

impl CellSummary for QuadraticSummary {
    type Value = f64;

    #[inline]
    fn zero() -> Self {
        Self::default()
    }

    #[inline]
    fn from_point(pos: [f64; 2], value: f64) -> Self {
        Self {
            weight: value,
            centroid: pos,
            m_xx: 0.0,
            m_xy: 0.0,
            m_yy: 0.0,
        }
    }

    #[inline]
    fn merge(&self, other: &Self) -> Self {
        let total = self.weight + other.weight;
        if total == 0.0 {
            return Self::zero();
        }
        let cx = (self.weight * self.centroid[0] + other.weight * other.centroid[0]) / total;
        let cy = (self.weight * self.centroid[1] + other.weight * other.centroid[1]) / total;
        let (dx1, dy1) = (self.centroid[0] - cx, self.centroid[1] - cy);
        let (dx2, dy2) = (other.centroid[0] - cx, other.centroid[1] - cy);
        Self {
            weight: total,
            centroid: [cx, cy],
            m_xx: self.m_xx + self.weight * dx1 * dx1 + other.m_xx + other.weight * dx2 * dx2,
            m_xy: self.m_xy + self.weight * dx1 * dy1 + other.m_xy + other.weight * dx2 * dy2,
            m_yy: self.m_yy + self.weight * dy1 * dy1 + other.m_yy + other.weight * dy2 * dy2,
        }
    }

    #[inline]
    fn center(&self) -> [f64; 2] {
        self.centroid
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.weight == 0.0
    }
}

/// Softened inverse-square vector kernel $K(t, s) = (t - s) / (\|t - s\|^2 + \epsilon^2)^{3/2}$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InverseSquareKernel {
    /// Squared softening parameter $\epsilon^2 \ge 0$.
    pub eps_sq: f64,
}

impl InverseSquareKernel {
    /// Creates an inverse-square vector kernel with softening length `eps`.
    #[must_use]
    pub fn new(eps: f64) -> Self {
        Self { eps_sq: eps * eps }
    }

    #[inline]
    fn eval_point(&self, target: [f64; 2], src: [f64; 2], weight: f64) -> [f64; 2] {
        let rx = target[0] - src[0];
        let ry = target[1] - src[1];
        let r2 = rx * rx + ry * ry + self.eps_sq;
        if r2 == 0.0 {
            return [0.0, 0.0];
        }
        let inv_r3 = weight / (r2 * r2.sqrt());
        [rx * inv_r3, ry * inv_r3]
    }
}

impl KernelSum<CentroidSummary> for InverseSquareKernel {
    type Output = [f64; 2];

    #[inline]
    fn direct(&self, target: [f64; 2], src_pos: [f64; 2], value: f64) -> [f64; 2] {
        self.eval_point(target, src_pos, value)
    }

    #[inline]
    fn far_field(&self, target: [f64; 2], s: &CentroidSummary) -> [f64; 2] {
        self.eval_point(target, s.centroid, s.weight)
    }

    #[inline]
    fn accumulate(&self, acc: &mut [f64; 2], delta: [f64; 2]) {
        acc[0] += delta[0];
        acc[1] += delta[1];
    }
}

impl KernelSum<QuadraticSummary> for InverseSquareKernel {
    type Output = [f64; 2];

    #[inline]
    fn direct(&self, target: [f64; 2], src_pos: [f64; 2], value: f64) -> [f64; 2] {
        self.eval_point(target, src_pos, value)
    }

    #[inline]
    fn far_field(&self, target: [f64; 2], s: &QuadraticSummary) -> [f64; 2] {
        let rx = target[0] - s.centroid[0];
        let ry = target[1] - s.centroid[1];
        let r2 = rx * rx + ry * ry + self.eps_sq;
        if r2 == 0.0 {
            return [0.0, 0.0];
        }
        let inv_r = r2.sqrt().recip();
        let inv_r2 = r2.recip();
        let inv_r3 = inv_r * inv_r2;
        let inv_r5 = inv_r3 * inv_r2;
        let inv_r7 = inv_r5 * inv_r2;

        let tr = s.m_xx + s.m_yy;
        let mr_x = s.m_xx * rx + s.m_xy * ry;
        let mr_y = s.m_xy * rx + s.m_yy * ry;
        let rmr = rx * mr_x + ry * mr_y;

        let fx = s.weight * rx * inv_r3 - 1.5 * (2.0 * mr_x + tr * rx) * inv_r5
            + 7.5 * rmr * rx * inv_r7;
        let fy = s.weight * ry * inv_r3 - 1.5 * (2.0 * mr_y + tr * ry) * inv_r5
            + 7.5 * rmr * ry * inv_r7;
        [fx, fy]
    }

    #[inline]
    fn accumulate(&self, acc: &mut [f64; 2], delta: [f64; 2]) {
        acc[0] += delta[0];
        acc[1] += delta[1];
    }
}

/// Softened 2D inverse-distance vector kernel $K(t, s) = (t - s) / (\|t - s\|^2 + \epsilon^2)$
/// (used in force-directed graph layouts such as Fruchterman–Reingold).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InverseDistanceKernel {
    /// Squared softening parameter $\epsilon^2 \ge 0$.
    pub eps_sq: f64,
}

impl InverseDistanceKernel {
    /// Creates an inverse-distance vector kernel with softening length `eps`.
    #[must_use]
    pub fn new(eps: f64) -> Self {
        Self { eps_sq: eps * eps }
    }

    #[inline]
    fn eval_point(&self, target: [f64; 2], src: [f64; 2], weight: f64) -> [f64; 2] {
        let rx = target[0] - src[0];
        let ry = target[1] - src[1];
        let r2 = rx * rx + ry * ry + self.eps_sq;
        if r2 == 0.0 {
            return [0.0, 0.0];
        }
        let coeff = weight / r2;
        [rx * coeff, ry * coeff]
    }
}

impl KernelSum<CentroidSummary> for InverseDistanceKernel {
    type Output = [f64; 2];

    #[inline]
    fn direct(&self, target: [f64; 2], src_pos: [f64; 2], value: f64) -> [f64; 2] {
        self.eval_point(target, src_pos, value)
    }

    #[inline]
    fn far_field(&self, target: [f64; 2], s: &CentroidSummary) -> [f64; 2] {
        self.eval_point(target, s.centroid, s.weight)
    }

    #[inline]
    fn accumulate(&self, acc: &mut [f64; 2], delta: [f64; 2]) {
        acc[0] += delta[0];
        acc[1] += delta[1];
    }
}

impl KernelSum<QuadraticSummary> for InverseDistanceKernel {
    type Output = [f64; 2];

    #[inline]
    fn direct(&self, target: [f64; 2], src_pos: [f64; 2], value: f64) -> [f64; 2] {
        self.eval_point(target, src_pos, value)
    }

    #[inline]
    fn far_field(&self, target: [f64; 2], s: &QuadraticSummary) -> [f64; 2] {
        let rx = target[0] - s.centroid[0];
        let ry = target[1] - s.centroid[1];
        let r2 = rx * rx + ry * ry + self.eps_sq;
        if r2 == 0.0 {
            return [0.0, 0.0];
        }
        let inv_r2 = r2.recip();
        let inv_r4 = inv_r2 * inv_r2;
        let inv_r6 = inv_r4 * inv_r2;

        let tr = s.m_xx + s.m_yy;
        let mr_x = s.m_xx * rx + s.m_xy * ry;
        let mr_y = s.m_xy * rx + s.m_yy * ry;
        let rmr = rx * mr_x + ry * mr_y;

        let fx = s.weight * rx * inv_r2 - (2.0 * mr_x + tr * rx) * inv_r4 + 4.0 * rmr * rx * inv_r6;
        let fy = s.weight * ry * inv_r2 - (2.0 * mr_y + tr * ry) * inv_r4 + 4.0 * rmr * ry * inv_r6;
        [fx, fy]
    }

    #[inline]
    fn accumulate(&self, acc: &mut [f64; 2], delta: [f64; 2]) {
        acc[0] += delta[0];
        acc[1] += delta[1];
    }
}

/// Student-$t$ / Cauchy vector kernel $K(t, s) = (t - s) / (1 + \|t - s\|^2 / \sigma^2)^2$
/// used by Barnes-Hut t-SNE embeddings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CauchyKernel {
    /// Inverse squared scale $1 / \sigma^2$.
    pub inv_scale_sq: f64,
}

impl CauchyKernel {
    /// Creates a Cauchy vector kernel with positive scale `bandwidth`.
    #[must_use]
    pub fn new(bandwidth: f64) -> Self {
        Self {
            inv_scale_sq: 1.0 / (bandwidth * bandwidth),
        }
    }

    #[inline]
    fn eval_point(&self, target: [f64; 2], src: [f64; 2], weight: f64) -> [f64; 2] {
        let rx = target[0] - src[0];
        let ry = target[1] - src[1];
        let denom = 1.0 + (rx * rx + ry * ry) * self.inv_scale_sq;
        let coeff = weight / (denom * denom);
        [rx * coeff, ry * coeff]
    }
}

impl KernelSum<CentroidSummary> for CauchyKernel {
    type Output = [f64; 2];

    #[inline]
    fn direct(&self, target: [f64; 2], src_pos: [f64; 2], value: f64) -> [f64; 2] {
        self.eval_point(target, src_pos, value)
    }

    #[inline]
    fn far_field(&self, target: [f64; 2], s: &CentroidSummary) -> [f64; 2] {
        self.eval_point(target, s.centroid, s.weight)
    }

    #[inline]
    fn accumulate(&self, acc: &mut [f64; 2], delta: [f64; 2]) {
        acc[0] += delta[0];
        acc[1] += delta[1];
    }
}

impl KernelSum<QuadraticSummary> for CauchyKernel {
    type Output = [f64; 2];

    #[inline]
    fn direct(&self, target: [f64; 2], src_pos: [f64; 2], value: f64) -> [f64; 2] {
        self.eval_point(target, src_pos, value)
    }

    #[inline]
    fn far_field(&self, target: [f64; 2], s: &QuadraticSummary) -> [f64; 2] {
        let rx = target[0] - s.centroid[0];
        let ry = target[1] - s.centroid[1];
        let a = self.inv_scale_sq;
        let denom = 1.0 + (rx * rx + ry * ry) * a;
        let inv_d2 = (denom * denom).recip();
        let inv_d3 = inv_d2 / denom;
        let inv_d4 = inv_d2 * inv_d2;

        let tr = s.m_xx + s.m_yy;
        let mr_x = s.m_xx * rx + s.m_xy * ry;
        let mr_y = s.m_xy * rx + s.m_yy * ry;
        let rmr = rx * mr_x + ry * mr_y;

        let fx = s.weight * rx * inv_d2 - 2.0 * a * (2.0 * mr_x + tr * rx) * inv_d3
            + 12.0 * a * a * rmr * rx * inv_d4;
        let fy = s.weight * ry * inv_d2 - 2.0 * a * (2.0 * mr_y + tr * ry) * inv_d3
            + 12.0 * a * a * rmr * ry * inv_d4;
        [fx, fy]
    }

    #[inline]
    fn accumulate(&self, acc: &mut [f64; 2], delta: [f64; 2]) {
        acc[0] += delta[0];
        acc[1] += delta[1];
    }
}

/// Scalar Gaussian kernel $K(t, s) = \exp(-\|t - s\|^2 / (2 h^2))$ for fast 2D density sums.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussianKernel {
    inv_h2: f64,
    half_inv_h2: f64,
}

impl GaussianKernel {
    /// Creates a Gaussian kernel with positive bandwidth $h > 0$.
    #[must_use]
    pub fn new(bandwidth: f64) -> Self {
        let inv_h2 = 1.0 / (bandwidth * bandwidth);
        Self {
            inv_h2,
            half_inv_h2: 0.5 * inv_h2,
        }
    }

    #[inline]
    fn eval_point(&self, target: [f64; 2], src: [f64; 2], weight: f64) -> f64 {
        let rx = target[0] - src[0];
        let ry = target[1] - src[1];
        weight * (-(rx * rx + ry * ry) * self.half_inv_h2).exp()
    }
}

impl KernelSum<CentroidSummary> for GaussianKernel {
    type Output = f64;

    #[inline]
    fn direct(&self, target: [f64; 2], src_pos: [f64; 2], value: f64) -> f64 {
        self.eval_point(target, src_pos, value)
    }

    #[inline]
    fn far_field(&self, target: [f64; 2], s: &CentroidSummary) -> f64 {
        self.eval_point(target, s.centroid, s.weight)
    }

    #[inline]
    fn accumulate(&self, acc: &mut f64, delta: f64) {
        *acc += delta;
    }
}

impl KernelSum<QuadraticSummary> for GaussianKernel {
    type Output = f64;

    #[inline]
    fn direct(&self, target: [f64; 2], src_pos: [f64; 2], value: f64) -> f64 {
        self.eval_point(target, src_pos, value)
    }

    #[inline]
    fn far_field(&self, target: [f64; 2], s: &QuadraticSummary) -> f64 {
        let rx = target[0] - s.centroid[0];
        let ry = target[1] - s.centroid[1];
        let g = (-(rx * rx + ry * ry) * self.half_inv_h2).exp();
        let tr = s.m_xx + s.m_yy;
        let rmr = s.m_xx * rx * rx + 2.0 * s.m_xy * rx * ry + s.m_yy * ry * ry;
        g * (s.weight + 0.5 * (rmr * self.inv_h2 * self.inv_h2 - tr * self.inv_h2))
    }

    #[inline]
    fn accumulate(&self, acc: &mut f64, delta: f64) {
        *acc += delta;
    }
}

/// Softened 2D logarithmic kernel $K(t, s) = -\frac{1}{2} \ln(\|t - s\|^2 + \epsilon^2)$
/// (fundamental solution of the 2D Laplacian).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogarithmicKernel {
    /// Squared softening parameter $\epsilon^2 \ge 0$.
    pub eps_sq: f64,
}

impl LogarithmicKernel {
    /// Creates a 2D logarithmic kernel with softening length `eps`.
    #[must_use]
    pub fn new(eps: f64) -> Self {
        Self { eps_sq: eps * eps }
    }

    #[inline]
    fn eval_point(&self, target: [f64; 2], src: [f64; 2], weight: f64) -> f64 {
        let rx = target[0] - src[0];
        let ry = target[1] - src[1];
        let r2 = rx * rx + ry * ry + self.eps_sq;
        if r2 <= 0.0 {
            return 0.0;
        }
        -0.5 * weight * r2.ln()
    }
}

impl KernelSum<CentroidSummary> for LogarithmicKernel {
    type Output = f64;

    #[inline]
    fn direct(&self, target: [f64; 2], src_pos: [f64; 2], value: f64) -> f64 {
        self.eval_point(target, src_pos, value)
    }

    #[inline]
    fn far_field(&self, target: [f64; 2], s: &CentroidSummary) -> f64 {
        self.eval_point(target, s.centroid, s.weight)
    }

    #[inline]
    fn accumulate(&self, acc: &mut f64, delta: f64) {
        *acc += delta;
    }
}

impl KernelSum<QuadraticSummary> for LogarithmicKernel {
    type Output = f64;

    #[inline]
    fn direct(&self, target: [f64; 2], src_pos: [f64; 2], value: f64) -> f64 {
        self.eval_point(target, src_pos, value)
    }

    #[inline]
    fn far_field(&self, target: [f64; 2], s: &QuadraticSummary) -> f64 {
        let rx = target[0] - s.centroid[0];
        let ry = target[1] - s.centroid[1];
        let r2 = rx * rx + ry * ry + self.eps_sq;
        if r2 <= 0.0 {
            return 0.0;
        }
        let inv_r2 = r2.recip();
        let tr = s.m_xx + s.m_yy;
        let rmr = s.m_xx * rx * rx + 2.0 * s.m_xy * rx * ry + s.m_yy * ry * ry;
        -0.5 * s.weight * r2.ln() - 0.5 * tr * inv_r2 + rmr * inv_r2 * inv_r2
    }

    #[inline]
    fn accumulate(&self, acc: &mut f64, delta: f64) {
        *acc += delta;
    }
}

/// Scalar Laplace (exponential) kernel $K(t, s) = \exp(-\|t - s\|_2 / h)$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LaplaceKernel {
    inv_h: f64,
}

impl LaplaceKernel {
    /// Creates a Laplace kernel with positive bandwidth $h > 0$.
    #[must_use]
    pub fn new(bandwidth: f64) -> Self {
        Self {
            inv_h: bandwidth.recip(),
        }
    }

    #[inline]
    fn eval_point(&self, target: [f64; 2], src: [f64; 2], weight: f64) -> f64 {
        let rx = target[0] - src[0];
        let ry = target[1] - src[1];
        weight * (-(rx * rx + ry * ry).sqrt() * self.inv_h).exp()
    }
}

impl KernelSum<CentroidSummary> for LaplaceKernel {
    type Output = f64;

    #[inline]
    fn direct(&self, target: [f64; 2], src_pos: [f64; 2], value: f64) -> f64 {
        self.eval_point(target, src_pos, value)
    }

    #[inline]
    fn far_field(&self, target: [f64; 2], s: &CentroidSummary) -> f64 {
        self.eval_point(target, s.centroid, s.weight)
    }

    #[inline]
    fn accumulate(&self, acc: &mut f64, delta: f64) {
        *acc += delta;
    }
}

impl KernelSum<QuadraticSummary> for LaplaceKernel {
    type Output = f64;

    #[inline]
    fn direct(&self, target: [f64; 2], src_pos: [f64; 2], value: f64) -> f64 {
        self.eval_point(target, src_pos, value)
    }

    #[inline]
    fn far_field(&self, target: [f64; 2], s: &QuadraticSummary) -> f64 {
        let rx = target[0] - s.centroid[0];
        let ry = target[1] - s.centroid[1];
        let r2 = rx * rx + ry * ry;
        if r2 <= 0.0 {
            return s.weight;
        }
        let r = r2.sqrt();
        let inv_r = r.recip();
        let inv_r3 = inv_r / r2;
        let g = (-r * self.inv_h).exp();
        let tr = s.m_xx + s.m_yy;
        let rmr = s.m_xx * rx * rx + 2.0 * s.m_xy * rx * ry + s.m_yy * ry * ry;
        let linear = -0.5 * self.inv_h * inv_r * tr;
        let quad = 0.5 * self.inv_h * (1.0 + r * self.inv_h) * inv_r3 * rmr;
        g * (s.weight + linear + quad)
    }

    #[inline]
    fn accumulate(&self, acc: &mut f64, delta: f64) {
        *acc += delta;
    }
}

/// Scalar Cauchy (rational quadratic / Lorentzian) kernel
/// $K(t, s) = 1 / (1 + \|t - s\|_2^2 / h^2)$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScalarCauchyKernel {
    inv_h2: f64,
}

impl ScalarCauchyKernel {
    /// Creates a scalar Cauchy kernel with positive bandwidth $h > 0$.
    #[must_use]
    pub fn new(bandwidth: f64) -> Self {
        Self {
            inv_h2: (bandwidth * bandwidth).recip(),
        }
    }

    #[inline]
    fn eval_point(&self, target: [f64; 2], src: [f64; 2], weight: f64) -> f64 {
        let rx = target[0] - src[0];
        let ry = target[1] - src[1];
        weight / (1.0 + (rx * rx + ry * ry) * self.inv_h2)
    }
}

impl KernelSum<CentroidSummary> for ScalarCauchyKernel {
    type Output = f64;

    #[inline]
    fn direct(&self, target: [f64; 2], src_pos: [f64; 2], value: f64) -> f64 {
        self.eval_point(target, src_pos, value)
    }

    #[inline]
    fn far_field(&self, target: [f64; 2], s: &CentroidSummary) -> f64 {
        self.eval_point(target, s.centroid, s.weight)
    }

    #[inline]
    fn accumulate(&self, acc: &mut f64, delta: f64) {
        *acc += delta;
    }
}

impl KernelSum<QuadraticSummary> for ScalarCauchyKernel {
    type Output = f64;

    #[inline]
    fn direct(&self, target: [f64; 2], src_pos: [f64; 2], value: f64) -> f64 {
        self.eval_point(target, src_pos, value)
    }

    #[inline]
    fn far_field(&self, target: [f64; 2], s: &QuadraticSummary) -> f64 {
        let rx = target[0] - s.centroid[0];
        let ry = target[1] - s.centroid[1];
        let a = self.inv_h2;
        let inv_d = (1.0 + (rx * rx + ry * ry) * a).recip();
        let inv_d2 = inv_d * inv_d;
        let inv_d3 = inv_d2 * inv_d;
        let tr = s.m_xx + s.m_yy;
        let rmr = s.m_xx * rx * rx + 2.0 * s.m_xy * rx * ry + s.m_yy * ry * ry;
        s.weight * inv_d - a * tr * inv_d2 + 4.0 * a * a * rmr * inv_d3
    }

    #[inline]
    fn accumulate(&self, acc: &mut f64, delta: f64) {
        *acc += delta;
    }
}

/// Scalar Matérn-3/2 kernel
/// $K(t, s) = (1 + \sqrt{3}\|t - s\|_2 / h)\exp(-\sqrt{3}\|t - s\|_2 / h)$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Matern32Kernel {
    c: f64,
    c2_half: f64,
    c3_half: f64,
}

impl Matern32Kernel {
    /// Creates a Matérn-3/2 kernel with positive length scale $h > 0$.
    #[must_use]
    pub fn new(bandwidth: f64) -> Self {
        let c = 3.0_f64.sqrt() / bandwidth;
        Self {
            c,
            c2_half: 0.5 * c * c,
            c3_half: 0.5 * c * c * c,
        }
    }

    #[inline]
    fn eval_point(&self, target: [f64; 2], src: [f64; 2], weight: f64) -> f64 {
        let rx = target[0] - src[0];
        let ry = target[1] - src[1];
        let s = self.c * (rx * rx + ry * ry).sqrt();
        weight * (1.0 + s) * (-s).exp()
    }
}

impl KernelSum<CentroidSummary> for Matern32Kernel {
    type Output = f64;

    #[inline]
    fn direct(&self, target: [f64; 2], src_pos: [f64; 2], value: f64) -> f64 {
        self.eval_point(target, src_pos, value)
    }

    #[inline]
    fn far_field(&self, target: [f64; 2], s: &CentroidSummary) -> f64 {
        self.eval_point(target, s.centroid, s.weight)
    }

    #[inline]
    fn accumulate(&self, acc: &mut f64, delta: f64) {
        *acc += delta;
    }
}

impl KernelSum<QuadraticSummary> for Matern32Kernel {
    type Output = f64;

    #[inline]
    fn direct(&self, target: [f64; 2], src_pos: [f64; 2], value: f64) -> f64 {
        self.eval_point(target, src_pos, value)
    }

    #[inline]
    fn far_field(&self, target: [f64; 2], s: &QuadraticSummary) -> f64 {
        let rx = target[0] - s.centroid[0];
        let ry = target[1] - s.centroid[1];
        let r2 = rx * rx + ry * ry;
        if r2 <= 0.0 {
            return s.weight;
        }
        let r = r2.sqrt();
        let sc = self.c * r;
        let g = (-sc).exp();
        let tr = s.m_xx + s.m_yy;
        let rmr = s.m_xx * rx * rx + 2.0 * s.m_xy * rx * ry + s.m_yy * ry * ry;
        g * (s.weight * (1.0 + sc) - self.c2_half * tr + self.c3_half * (rmr / r))
    }

    #[inline]
    fn accumulate(&self, acc: &mut f64, delta: f64) {
        *acc += delta;
    }
}

/// Accumulates generic [`CellSummary`] instances bottom-up for every node of `tree`.
///
/// `values` is indexed in **caller input order** (length `tree.num_points()`).
pub fn build_summaries<S: CellSummary>(
    tree: &QuadTree,
    values: &[S::Value],
) -> Result<Vec<S>, TreeError> {
    if values.len() != tree.num_points() {
        return Err(TreeError::InvalidParameter(format!(
            "values length {} does not match n_points {}",
            values.len(),
            tree.num_points()
        )));
    }
    let n_nodes = tree.num_nodes();
    let mut summaries = vec![S::zero(); n_nodes];
    if n_nodes == 0 {
        return Ok(summaries);
    }

    let nodes = tree.nodes();
    let coords = tree.tree_coords();
    let order = tree.order();
    let postorder = tree_postorder(tree);

    for &uid in &postorder {
        let node = nodes[uid as usize];
        if node.is_leaf() {
            let mut acc = S::zero();
            for pos in node.points_begin as usize..node.points_end as usize {
                let pt_s = S::from_point(coords[pos], values[order[pos] as usize]);
                acc = acc.merge(&pt_s);
            }
            summaries[uid as usize] = acc;
        } else {
            let mut acc = S::zero();
            for &cid in &node.children {
                if cid != NULL_NODE {
                    acc = acc.merge(&summaries[cid as usize]);
                }
            }
            summaries[uid as usize] = acc;
        }
    }
    Ok(summaries)
}

/// Evaluates a hierarchical kernel sum over `tree` using any [`CellSummary`] `S` and [`KernelSum`] `K`.
///
/// When `theta == 0.0`, the opening criterion is never satisfied and the result equals exact
/// $O(m n)$ direct summation. When `self_ids` is `Some(ids)`, target `i` skips self-evaluation
/// with caller point ID `ids[i]`.
pub fn evaluate_barnes_hut<S, K>(
    tree: &QuadTree,
    values: &[S::Value],
    targets: &[[f64; 2]],
    kernel: &K,
    theta: f64,
    self_ids: Option<&[PointId]>,
) -> Result<(Vec<K::Output>, BarnesHutStats), TreeError>
where
    S: CellSummary,
    K: KernelSum<S>,
{
    if !theta.is_finite() || theta < 0.0 {
        return Err(TreeError::InvalidParameter(format!(
            "theta must be finite and non-negative, got {theta}"
        )));
    }
    if let Some(ids) = self_ids
        && ids.len() != targets.len()
    {
        return Err(TreeError::InvalidParameter(format!(
            "self_ids length {} does not match targets length {}",
            ids.len(),
            targets.len()
        )));
    }
    if tree.num_points() == 0 || targets.is_empty() {
        return Ok((
            vec![K::Output::default(); targets.len()],
            BarnesHutStats::default(),
        ));
    }

    let summaries = build_summaries::<S>(tree, values)?;
    let nodes = tree.nodes();
    let coords = tree.tree_coords();
    let order = tree.order();
    let theta_sq = theta * theta;

    let mut outputs = vec![K::Output::default(); targets.len()];
    let mut stats = BarnesHutStats::default();
    let mut stack: Vec<NodeId> = Vec::with_capacity(64);

    for (ti, &target) in targets.iter().enumerate() {
        let skip_id = self_ids.map(|ids| ids[ti]);
        let mut acc = K::Output::default();
        stack.clear();
        stack.push(0);

        while let Some(nid) = stack.pop() {
            let node = nodes[nid as usize];
            let summary = &summaries[nid as usize];
            if summary.is_empty() {
                continue;
            }
            let count = node.points_end - node.points_begin;
            let contains_self = skip_id.is_some_and(|sid| {
                let pos = tree.inv_order()[sid as usize];
                pos >= node.points_begin && pos < node.points_end
            });

            if !contains_self && count > 1 && theta > 0.0 {
                let c = summary.center();
                let dx = target[0] - c[0];
                let dy = target[1] - c[1];
                let d2 = dx * dx + dy * dy;
                // Opening criterion: cell_side / dist < theta  <=>  cell_side^2 < theta^2 * d2.
                if d2 > 0.0 && (node.cell_side * node.cell_side) < theta_sq * d2 {
                    kernel.accumulate(&mut acc, kernel.far_field(target, summary));
                    stats.far_field_evals += 1;
                    continue;
                }
            }

            if node.is_leaf() {
                for pos in node.points_begin as usize..node.points_end as usize {
                    let pid = order[pos];
                    if skip_id == Some(pid) {
                        continue;
                    }
                    let delta = kernel.direct(target, coords[pos], values[pid as usize]);
                    kernel.accumulate(&mut acc, delta);
                    stats.direct_evals += 1;
                }
            } else {
                for &cid in &node.children {
                    if cid != NULL_NODE {
                        stack.push(cid);
                    }
                }
            }
        }
        outputs[ti] = acc;
    }

    Ok((outputs, stats))
}

/// Exact $O(m n)$ direct kernel summation reference for validating [`evaluate_barnes_hut`].
pub fn evaluate_direct<S, K>(
    tree: &QuadTree,
    values: &[S::Value],
    targets: &[[f64; 2]],
    kernel: &K,
    self_ids: Option<&[PointId]>,
) -> Result<Vec<K::Output>, TreeError>
where
    S: CellSummary,
    K: KernelSum<S>,
{
    let (out, _) = evaluate_barnes_hut::<S, K>(tree, values, targets, kernel, 0.0, self_ids)?;
    Ok(out)
}
