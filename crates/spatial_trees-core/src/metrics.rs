//! Exact metric traits, built-in $L_p$ / angular / precomputed metrics, and mutual-reachability wrappers.

use crate::bounds::{
    AabbView, interval_max_gap, interval_min_gap, point_interval_max_gap, point_interval_min_gap,
};
use crate::types::{Distance, PointId, TreeError, ensure_all_finite};

/// Exact metric on $\mathbb{R}^d$ with optional monotone raw-distance fast paths and AABB bounds.
///
/// For $L_p$ metrics where a monotone proxy (such as squared Euclidean distance) avoids
/// repeated roots inside inner search loops, `raw_distance`, `finalize_distance`, and
/// `raw_from_distance` form an order-preserving pair on $[0, \infty)$.
pub trait Metric: Clone + Send + Sync {
    /// Returns the exact metric distance $d(a, b) \ge 0$ between coordinate slices.
    fn distance(&self, a: &[f64], b: &[f64]) -> Distance;

    /// Returns a non-negative monotone proxy for $d(a, b)$ used in inner loops.
    #[inline]
    fn raw_distance(&self, a: &[f64], b: &[f64]) -> Distance {
        self.distance(a, b)
    }

    /// Converts a raw proxy distance back into the true metric distance.
    #[inline]
    fn finalize_distance(&self, raw: Distance) -> Distance {
        raw
    }

    /// Converts a true metric distance threshold into its raw proxy equivalent.
    #[inline]
    fn raw_from_distance(&self, dist: Distance) -> Distance {
        dist
    }

    /// Returns `true` when axis-aligned hyper-rectangle bounds are exact for this metric.
    #[inline]
    fn supports_aabb(&self) -> bool {
        false
    }

    /// Lower bound (in raw units) from `point` to any point contained in `aabb`.
    #[inline]
    fn min_raw_point_aabb(&self, _point: &[f64], _aabb: AabbView<'_>) -> Distance {
        0.0
    }

    /// Upper bound (in raw units) from `point` to any point contained in `aabb`.
    #[inline]
    fn max_raw_point_aabb(&self, _point: &[f64], _aabb: AabbView<'_>) -> Distance {
        f64::INFINITY
    }

    /// Lower bound (in raw units) between any point in `a` and any point in `b`.
    #[inline]
    fn min_raw_aabb_aabb(&self, _a: AabbView<'_>, _b: AabbView<'_>) -> Distance {
        0.0
    }

    /// Upper bound (in raw units) between any point in `a` and any point in `b`.
    #[inline]
    fn max_raw_aabb_aabb(&self, _a: AabbView<'_>, _b: AabbView<'_>) -> Distance {
        f64::INFINITY
    }

    /// Finalized exact lower bound from `point` to `aabb`.
    #[inline]
    fn min_dist_point_aabb(&self, point: &[f64], aabb: AabbView<'_>) -> Distance {
        self.finalize_distance(self.min_raw_point_aabb(point, aabb))
    }

    /// Finalized exact upper bound from `point` to `aabb`.
    #[inline]
    fn max_dist_point_aabb(&self, point: &[f64], aabb: AabbView<'_>) -> Distance {
        self.finalize_distance(self.max_raw_point_aabb(point, aabb))
    }

    /// Finalized exact lower bound between `a` and `b`.
    #[inline]
    fn min_dist_aabb_aabb(&self, a: AabbView<'_>, b: AabbView<'_>) -> Distance {
        self.finalize_distance(self.min_raw_aabb_aabb(a, b))
    }

    /// Finalized exact upper bound between `a` and `b`.
    #[inline]
    fn max_dist_aabb_aabb(&self, a: AabbView<'_>, b: AabbView<'_>) -> Distance {
        self.finalize_distance(self.max_raw_aabb_aabb(a, b))
    }

    /// Returns a canonical human-readable identifier for this metric.
    fn name(&self) -> String;
}

/// Standard Euclidean ($L_2$) metric with squared-distance inner-loop fast path.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Euclidean;

impl Metric for Euclidean {
    #[inline]
    fn distance(&self, a: &[f64], b: &[f64]) -> Distance {
        self.raw_distance(a, b).sqrt()
    }

    #[inline]
    fn raw_distance(&self, a: &[f64], b: &[f64]) -> Distance {
        debug_assert_eq!(a.len(), b.len());
        a.iter().zip(b.iter()).fold(0.0_f64, |acc, (&x, &y)| {
            let d = x - y;
            acc + d * d
        })
    }

    #[inline]
    fn finalize_distance(&self, raw: Distance) -> Distance {
        raw.max(0.0).sqrt()
    }

    #[inline]
    fn raw_from_distance(&self, dist: Distance) -> Distance {
        if dist.is_infinite() {
            f64::INFINITY
        } else {
            dist * dist
        }
    }

    #[inline]
    fn supports_aabb(&self) -> bool {
        true
    }

    #[inline]
    fn min_raw_point_aabb(&self, point: &[f64], aabb: AabbView<'_>) -> Distance {
        point.iter().zip(aabb.min.iter()).zip(aabb.max.iter()).fold(
            0.0_f64,
            |acc, ((&x, &lo), &hi)| {
                let g = point_interval_min_gap(x, lo, hi);
                acc + g * g
            },
        )
    }

    #[inline]
    fn max_raw_point_aabb(&self, point: &[f64], aabb: AabbView<'_>) -> Distance {
        point.iter().zip(aabb.min.iter()).zip(aabb.max.iter()).fold(
            0.0_f64,
            |acc, ((&x, &lo), &hi)| {
                let g = point_interval_max_gap(x, lo, hi);
                acc + g * g
            },
        )
    }

    #[inline]
    fn min_raw_aabb_aabb(&self, a: AabbView<'_>, b: AabbView<'_>) -> Distance {
        a.min
            .iter()
            .zip(a.max.iter())
            .zip(b.min.iter().zip(b.max.iter()))
            .fold(0.0_f64, |acc, ((&a_lo, &a_hi), (&b_lo, &b_hi))| {
                let g = interval_min_gap(a_lo, a_hi, b_lo, b_hi);
                acc + g * g
            })
    }

    #[inline]
    fn max_raw_aabb_aabb(&self, a: AabbView<'_>, b: AabbView<'_>) -> Distance {
        a.min
            .iter()
            .zip(a.max.iter())
            .zip(b.min.iter().zip(b.max.iter()))
            .fold(0.0_f64, |acc, ((&a_lo, &a_hi), (&b_lo, &b_hi))| {
                let g = interval_max_gap(a_lo, a_hi, b_lo, b_hi);
                acc + g * g
            })
    }

    fn name(&self) -> String {
        "euclidean".to_string()
    }
}

/// Manhattan / taxicab ($L_1$) metric.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Manhattan;

impl Metric for Manhattan {
    #[inline]
    fn distance(&self, a: &[f64], b: &[f64]) -> Distance {
        debug_assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .fold(0.0_f64, |acc, (&x, &y)| acc + (x - y).abs())
    }

    #[inline]
    fn supports_aabb(&self) -> bool {
        true
    }

    #[inline]
    fn min_raw_point_aabb(&self, point: &[f64], aabb: AabbView<'_>) -> Distance {
        point
            .iter()
            .zip(aabb.min.iter())
            .zip(aabb.max.iter())
            .fold(0.0_f64, |acc, ((&x, &lo), &hi)| {
                acc + point_interval_min_gap(x, lo, hi)
            })
    }

    #[inline]
    fn max_raw_point_aabb(&self, point: &[f64], aabb: AabbView<'_>) -> Distance {
        point
            .iter()
            .zip(aabb.min.iter())
            .zip(aabb.max.iter())
            .fold(0.0_f64, |acc, ((&x, &lo), &hi)| {
                acc + point_interval_max_gap(x, lo, hi)
            })
    }

    #[inline]
    fn min_raw_aabb_aabb(&self, a: AabbView<'_>, b: AabbView<'_>) -> Distance {
        a.min
            .iter()
            .zip(a.max.iter())
            .zip(b.min.iter().zip(b.max.iter()))
            .fold(0.0_f64, |acc, ((&a_lo, &a_hi), (&b_lo, &b_hi))| {
                acc + interval_min_gap(a_lo, a_hi, b_lo, b_hi)
            })
    }

    #[inline]
    fn max_raw_aabb_aabb(&self, a: AabbView<'_>, b: AabbView<'_>) -> Distance {
        a.min
            .iter()
            .zip(a.max.iter())
            .zip(b.min.iter().zip(b.max.iter()))
            .fold(0.0_f64, |acc, ((&a_lo, &a_hi), (&b_lo, &b_hi))| {
                acc + interval_max_gap(a_lo, a_hi, b_lo, b_hi)
            })
    }

    fn name(&self) -> String {
        "manhattan".to_string()
    }
}

/// Chebyshev / maximum-coordinate ($L_\infty$) metric.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Chebyshev;

impl Metric for Chebyshev {
    #[inline]
    fn distance(&self, a: &[f64], b: &[f64]) -> Distance {
        debug_assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .fold(0.0_f64, |acc, (&x, &y)| acc.max((x - y).abs()))
    }

    #[inline]
    fn supports_aabb(&self) -> bool {
        true
    }

    #[inline]
    fn min_raw_point_aabb(&self, point: &[f64], aabb: AabbView<'_>) -> Distance {
        point
            .iter()
            .zip(aabb.min.iter())
            .zip(aabb.max.iter())
            .fold(0.0_f64, |acc, ((&x, &lo), &hi)| {
                acc.max(point_interval_min_gap(x, lo, hi))
            })
    }

    #[inline]
    fn max_raw_point_aabb(&self, point: &[f64], aabb: AabbView<'_>) -> Distance {
        point
            .iter()
            .zip(aabb.min.iter())
            .zip(aabb.max.iter())
            .fold(0.0_f64, |acc, ((&x, &lo), &hi)| {
                acc.max(point_interval_max_gap(x, lo, hi))
            })
    }

    #[inline]
    fn min_raw_aabb_aabb(&self, a: AabbView<'_>, b: AabbView<'_>) -> Distance {
        a.min
            .iter()
            .zip(a.max.iter())
            .zip(b.min.iter().zip(b.max.iter()))
            .fold(0.0_f64, |acc, ((&a_lo, &a_hi), (&b_lo, &b_hi))| {
                acc.max(interval_min_gap(a_lo, a_hi, b_lo, b_hi))
            })
    }

    #[inline]
    fn max_raw_aabb_aabb(&self, a: AabbView<'_>, b: AabbView<'_>) -> Distance {
        a.min
            .iter()
            .zip(a.max.iter())
            .zip(b.min.iter().zip(b.max.iter()))
            .fold(0.0_f64, |acc, ((&a_lo, &a_hi), (&b_lo, &b_hi))| {
                acc.max(interval_max_gap(a_lo, a_hi, b_lo, b_hi))
            })
    }

    fn name(&self) -> String {
        "chebyshev".to_string()
    }
}

/// General Minkowski ($L_p$) metric for finite $p \ge 1$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Minkowski {
    p: f64,
    inv_p: f64,
}

impl Minkowski {
    /// Constructs an $L_p$ metric after verifying that `p` is finite and `p >= 1.0`.
    pub fn new(p: f64) -> Result<Self, TreeError> {
        if !p.is_finite() || p < 1.0 {
            return Err(TreeError::InvalidParameter(format!(
                "Minkowski order p must be finite and >= 1.0, got {p}"
            )));
        }
        Ok(Self { p, inv_p: 1.0 / p })
    }

    /// Returns the Minkowski exponent $p$.
    #[inline]
    #[must_use]
    pub fn p(&self) -> f64 {
        self.p
    }
}

impl Metric for Minkowski {
    #[inline]
    fn distance(&self, a: &[f64], b: &[f64]) -> Distance {
        self.finalize_distance(self.raw_distance(a, b))
    }

    #[inline]
    fn raw_distance(&self, a: &[f64], b: &[f64]) -> Distance {
        debug_assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .fold(0.0_f64, |acc, (&x, &y)| acc + (x - y).abs().powf(self.p))
    }

    #[inline]
    fn finalize_distance(&self, raw: Distance) -> Distance {
        raw.max(0.0).powf(self.inv_p)
    }

    #[inline]
    fn raw_from_distance(&self, dist: Distance) -> Distance {
        if dist.is_infinite() {
            f64::INFINITY
        } else {
            dist.powf(self.p)
        }
    }

    #[inline]
    fn supports_aabb(&self) -> bool {
        true
    }

    #[inline]
    fn min_raw_point_aabb(&self, point: &[f64], aabb: AabbView<'_>) -> Distance {
        point
            .iter()
            .zip(aabb.min.iter())
            .zip(aabb.max.iter())
            .fold(0.0_f64, |acc, ((&x, &lo), &hi)| {
                acc + point_interval_min_gap(x, lo, hi).powf(self.p)
            })
    }

    #[inline]
    fn max_raw_point_aabb(&self, point: &[f64], aabb: AabbView<'_>) -> Distance {
        point
            .iter()
            .zip(aabb.min.iter())
            .zip(aabb.max.iter())
            .fold(0.0_f64, |acc, ((&x, &lo), &hi)| {
                acc + point_interval_max_gap(x, lo, hi).powf(self.p)
            })
    }

    #[inline]
    fn min_raw_aabb_aabb(&self, a: AabbView<'_>, b: AabbView<'_>) -> Distance {
        a.min
            .iter()
            .zip(a.max.iter())
            .zip(b.min.iter().zip(b.max.iter()))
            .fold(0.0_f64, |acc, ((&a_lo, &a_hi), (&b_lo, &b_hi))| {
                acc + interval_min_gap(a_lo, a_hi, b_lo, b_hi).powf(self.p)
            })
    }

    #[inline]
    fn max_raw_aabb_aabb(&self, a: AabbView<'_>, b: AabbView<'_>) -> Distance {
        a.min
            .iter()
            .zip(a.max.iter())
            .zip(b.min.iter().zip(b.max.iter()))
            .fold(0.0_f64, |acc, ((&a_lo, &a_hi), (&b_lo, &b_hi))| {
                acc + interval_max_gap(a_lo, a_hi, b_lo, b_hi).powf(self.p)
            })
    }

    fn name(&self) -> String {
        format!("minkowski({})", self.p)
    }
}

/// Enum-dispatched coordinate-separable $L_p$ metric used by AABB-based spatial trees.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LpMetric {
    /// Euclidean ($L_2$) metric.
    Euclidean,
    /// Manhattan ($L_1$) metric.
    Manhattan,
    /// Chebyshev ($L_\infty$) metric.
    Chebyshev,
    /// General Minkowski ($L_p$) metric with $p \ge 1$.
    Minkowski(Minkowski),
}

impl LpMetric {
    /// Constructs an [`LpMetric`] from a canonical string name and optional Minkowski order `p`.
    pub fn from_spec(name: &str, p: Option<f64>) -> Result<Self, TreeError> {
        match name {
            "euclidean" | "l2" => Ok(Self::Euclidean),
            "manhattan" | "cityblock" | "l1" => Ok(Self::Manhattan),
            "chebyshev" | "linf" | "max" => Ok(Self::Chebyshev),
            "minkowski" | "lp" => {
                let order = p.unwrap_or(2.0);
                if order == f64::INFINITY {
                    Ok(Self::Chebyshev)
                } else if (order - 1.0).abs() == 0.0 {
                    Ok(Self::Manhattan)
                } else if (order - 2.0).abs() == 0.0 {
                    Ok(Self::Euclidean)
                } else {
                    Ok(Self::Minkowski(Minkowski::new(order)?))
                }
            }
            other => Err(TreeError::UnsupportedMetric(format!(
                "KdTree requires an Lp metric ('euclidean', 'manhattan', 'chebyshev', 'minkowski'), got '{other}'"
            ))),
        }
    }
}

impl Metric for LpMetric {
    #[inline]
    fn distance(&self, a: &[f64], b: &[f64]) -> Distance {
        match self {
            Self::Euclidean => Euclidean.distance(a, b),
            Self::Manhattan => Manhattan.distance(a, b),
            Self::Chebyshev => Chebyshev.distance(a, b),
            Self::Minkowski(m) => m.distance(a, b),
        }
    }

    #[inline]
    fn raw_distance(&self, a: &[f64], b: &[f64]) -> Distance {
        match self {
            Self::Euclidean => Euclidean.raw_distance(a, b),
            Self::Manhattan => Manhattan.raw_distance(a, b),
            Self::Chebyshev => Chebyshev.raw_distance(a, b),
            Self::Minkowski(m) => m.raw_distance(a, b),
        }
    }

    #[inline]
    fn finalize_distance(&self, raw: Distance) -> Distance {
        match self {
            Self::Euclidean => Euclidean.finalize_distance(raw),
            Self::Manhattan => Manhattan.finalize_distance(raw),
            Self::Chebyshev => Chebyshev.finalize_distance(raw),
            Self::Minkowski(m) => m.finalize_distance(raw),
        }
    }

    #[inline]
    fn raw_from_distance(&self, dist: Distance) -> Distance {
        match self {
            Self::Euclidean => Euclidean.raw_from_distance(dist),
            Self::Manhattan => Manhattan.raw_from_distance(dist),
            Self::Chebyshev => Chebyshev.raw_from_distance(dist),
            Self::Minkowski(m) => m.raw_from_distance(dist),
        }
    }

    #[inline]
    fn supports_aabb(&self) -> bool {
        true
    }

    #[inline]
    fn min_raw_point_aabb(&self, point: &[f64], aabb: AabbView<'_>) -> Distance {
        match self {
            Self::Euclidean => Euclidean.min_raw_point_aabb(point, aabb),
            Self::Manhattan => Manhattan.min_raw_point_aabb(point, aabb),
            Self::Chebyshev => Chebyshev.min_raw_point_aabb(point, aabb),
            Self::Minkowski(m) => m.min_raw_point_aabb(point, aabb),
        }
    }

    #[inline]
    fn max_raw_point_aabb(&self, point: &[f64], aabb: AabbView<'_>) -> Distance {
        match self {
            Self::Euclidean => Euclidean.max_raw_point_aabb(point, aabb),
            Self::Manhattan => Manhattan.max_raw_point_aabb(point, aabb),
            Self::Chebyshev => Chebyshev.max_raw_point_aabb(point, aabb),
            Self::Minkowski(m) => m.max_raw_point_aabb(point, aabb),
        }
    }

    #[inline]
    fn min_raw_aabb_aabb(&self, a: AabbView<'_>, b: AabbView<'_>) -> Distance {
        match self {
            Self::Euclidean => Euclidean.min_raw_aabb_aabb(a, b),
            Self::Manhattan => Manhattan.min_raw_aabb_aabb(a, b),
            Self::Chebyshev => Chebyshev.min_raw_aabb_aabb(a, b),
            Self::Minkowski(m) => m.min_raw_aabb_aabb(a, b),
        }
    }

    #[inline]
    fn max_raw_aabb_aabb(&self, a: AabbView<'_>, b: AabbView<'_>) -> Distance {
        match self {
            Self::Euclidean => Euclidean.max_raw_aabb_aabb(a, b),
            Self::Manhattan => Manhattan.max_raw_aabb_aabb(a, b),
            Self::Chebyshev => Chebyshev.max_raw_aabb_aabb(a, b),
            Self::Minkowski(m) => m.max_raw_aabb_aabb(a, b),
        }
    }

    fn name(&self) -> String {
        match self {
            Self::Euclidean => Euclidean.name(),
            Self::Manhattan => Manhattan.name(),
            Self::Chebyshev => Chebyshev.name(),
            Self::Minkowski(m) => m.name(),
        }
    }
}

/// Angular (cosine) metric $d_\angle(x, y) = \arccos(\langle \hat{x}, \hat{y} \rangle) \in [0, \pi]$.
///
/// Unlike raw cosine dissimilarity $1 - \cos(x, y)$, angular distance satisfies the triangle
/// inequality on non-zero vectors and is therefore directly usable by metric-space trees
/// such as `CoverTree`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Angular;

impl Metric for Angular {
    #[inline]
    fn distance(&self, a: &[f64], b: &[f64]) -> Distance {
        debug_assert_eq!(a.len(), b.len());
        let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        let denom = (na * nb).sqrt();
        if denom == 0.0 {
            if na == 0.0 && nb == 0.0 {
                return 0.0;
            }
            return std::f64::consts::FRAC_PI_2;
        }
        (dot / denom).clamp(-1.0, 1.0).acos()
    }

    fn name(&self) -> String {
        "cosine".to_string()
    }
}

/// Normalized Hamming metric $d_{\text{H}}(x, y) = \frac{1}{d}\sum_{j=0}^{d-1} \mathbf{1}[x_j \ne y_j] \in [0, 1]$.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Hamming;

impl Metric for Hamming {
    #[inline]
    fn distance(&self, a: &[f64], b: &[f64]) -> Distance {
        debug_assert_eq!(a.len(), b.len());
        if a.is_empty() {
            return 0.0;
        }
        let mismatches = a.iter().zip(b.iter()).filter(|&(&x, &y)| x != y).count();
        mismatches as f64 / a.len() as f64
    }

    fn name(&self) -> String {
        "hamming".to_string()
    }
}

/// Canberra metric $d_{\text{Can}}(x, y) = \sum_{j=0}^{d-1} \frac{|x_j - y_j|}{|x_j| + |y_j|}$ (with $0/0 = 0$).
///
/// Satisfies the triangle inequality on all of $\mathbb{R}^d$ and weights relative
/// differences near zero more heavily than $L_1$.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Canberra;

impl Metric for Canberra {
    #[inline]
    fn distance(&self, a: &[f64], b: &[f64]) -> Distance {
        debug_assert_eq!(a.len(), b.len());
        a.iter().zip(b.iter()).fold(0.0_f64, |acc, (&x, &y)| {
            let denom = x.abs() + y.abs();
            if denom == 0.0 {
                acc
            } else {
                acc + (x - y).abs() / denom
            }
        })
    }

    fn name(&self) -> String {
        "canberra".to_string()
    }
}

/// Great-circle (haversine) geodesic metric on the unit sphere $S^2$ in radians.
///
/// Expects 2D coordinates `(latitude, longitude)` in radians and returns angular geodesic
/// distance in $[0, \pi]$.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Haversine;

impl Metric for Haversine {
    #[inline]
    fn distance(&self, a: &[f64], b: &[f64]) -> Distance {
        debug_assert_eq!(a.len(), 2);
        debug_assert_eq!(b.len(), 2);
        let dlat = 0.5 * (b[0] - a[0]);
        let dlon = 0.5 * (b[1] - a[1]);
        let slat = dlat.sin();
        let slon = dlon.sin();
        let h = slat * slat + a[0].cos() * b[0].cos() * slon * slon;
        2.0 * h.clamp(0.0, 1.0).sqrt().asin()
    }

    fn name(&self) -> String {
        "haversine".to_string()
    }
}

/// Weighted Jaccard (Ruzicka) metric on non-negative vectors $\mathbb{R}_{\ge 0}^d$.
///
/// Computed as $\frac{\sum_j |x_j - y_j|}{\sum_j \max(x_j, y_j)} \in [0, 1]$ (with $0/0 = 0$),
/// which generalizes standard binary set Jaccard distance and satisfies the triangle
/// inequality across $\mathbb{R}_{\ge 0}^d$.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Jaccard;

impl Metric for Jaccard {
    #[inline]
    fn distance(&self, a: &[f64], b: &[f64]) -> Distance {
        debug_assert_eq!(a.len(), b.len());
        let (mut diff, mut denom) = (0.0_f64, 0.0_f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            diff += (x - y).abs();
            denom += x.max(y);
        }
        if denom == 0.0 {
            0.0
        } else {
            (diff / denom).clamp(0.0, 1.0)
        }
    }

    fn name(&self) -> String {
        "jaccard".to_string()
    }
}

/// Jensen–Shannon metric $\sqrt{\mathrm{JSD}(\hat{p}, \hat{q})} \in [0, \sqrt{\ln 2}]$ on non-negative histograms.
///
/// Input vectors are normalized to probability distributions internally (natural logarithm,
/// matching `scipy.spatial.distance.jensenshannon`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct JensenShannon;

impl Metric for JensenShannon {
    #[inline]
    fn distance(&self, a: &[f64], b: &[f64]) -> Distance {
        debug_assert_eq!(a.len(), b.len());
        let sa: f64 = a.iter().sum();
        let sb: f64 = b.iter().sum();
        if sa == 0.0 && sb == 0.0 {
            return 0.0;
        }
        if sa == 0.0 || sb == 0.0 {
            return std::f64::consts::LN_2.sqrt();
        }
        let inv_a = 1.0 / sa;
        let inv_b = 1.0 / sb;
        let mut jsd = 0.0_f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let p = x * inv_a;
            let q = y * inv_b;
            let m = 0.5 * (p + q);
            if p > 0.0 {
                jsd += p * (p / m).ln();
            }
            if q > 0.0 {
                jsd += q * (q / m).ln();
            }
        }
        (0.5 * jsd).max(0.0).sqrt()
    }

    fn name(&self) -> String {
        "jensen_shannon".to_string()
    }
}

/// Hellinger metric $d_{\text{Hel}}(p, q) = \frac{1}{\sqrt{2}} \|\sqrt{\hat{p}} - \sqrt{\hat{q}}\|_2 \in [0, 1]$.
///
/// Normalizes non-negative inputs to probability vectors internally and forms an exact
/// Hilbertian metric on the probability simplex.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Hellinger;

impl Metric for Hellinger {
    #[inline]
    fn distance(&self, a: &[f64], b: &[f64]) -> Distance {
        debug_assert_eq!(a.len(), b.len());
        let sa: f64 = a.iter().sum();
        let sb: f64 = b.iter().sum();
        if sa == 0.0 && sb == 0.0 {
            return 0.0;
        }
        if sa == 0.0 || sb == 0.0 {
            return 1.0;
        }
        let inv_a = 1.0 / sa;
        let inv_b = 1.0 / sb;
        let mut acc = 0.0_f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = (x * inv_a).sqrt() - (y * inv_b).sqrt();
            acc += d * d;
        }
        (0.5 * acc).max(0.0).sqrt().min(1.0)
    }

    fn name(&self) -> String {
        "hellinger".to_string()
    }
}

/// Unified runtime metric enum for metric-space trees (`CoverTree`, `GreedyTree`) and Prim MST.
#[derive(Debug, Clone, PartialEq)]
pub enum GeneralMetric {
    /// Euclidean ($L_2$) metric.
    Euclidean,
    /// Manhattan ($L_1$) metric.
    Manhattan,
    /// Chebyshev ($L_\infty$) metric.
    Chebyshev,
    /// Minkowski ($L_p$) metric with $p \ge 1$.
    Minkowski(Minkowski),
    /// Angular (cosine) metric $d_\angle(x, y) = \arccos(\langle \hat{x}, \hat{y}\rangle)$.
    Cosine,
    /// Normalized Hamming metric on discrete vectors.
    Hamming,
    /// Canberra metric on $\mathbb{R}^d$.
    Canberra,
    /// Haversine geodesic metric on 2D `(lat, lon)` coordinates in radians.
    Haversine,
    /// Weighted Jaccard (Ruzicka) metric on $\mathbb{R}_{\ge 0}^d$.
    Jaccard,
    /// Jensen–Shannon metric ($\sqrt{\mathrm{JSD}}$) on non-negative distributions.
    JensenShannon,
    /// Hellinger metric on non-negative distributions.
    Hellinger,
    /// Arbitrary finite metric space supplied as a symmetric distance matrix.
    Precomputed(Precomputed),
}

impl GeneralMetric {
    /// Parses a coordinate-space metric name and optional Minkowski exponent `p`.
    pub fn from_spec(name: &str, p: Option<f64>) -> Result<Self, TreeError> {
        match name {
            "euclidean" | "l2" => Ok(Self::Euclidean),
            "manhattan" | "cityblock" | "l1" => Ok(Self::Manhattan),
            "chebyshev" | "linf" | "max" => Ok(Self::Chebyshev),
            "cosine" | "angular" => Ok(Self::Cosine),
            "hamming" => Ok(Self::Hamming),
            "canberra" => Ok(Self::Canberra),
            "haversine" => Ok(Self::Haversine),
            "jaccard" | "ruzicka" => Ok(Self::Jaccard),
            "jensen_shannon" | "jsd" => Ok(Self::JensenShannon),
            "hellinger" => Ok(Self::Hellinger),
            "minkowski" | "lp" => {
                let order = p.unwrap_or(2.0);
                if order == f64::INFINITY {
                    Ok(Self::Chebyshev)
                } else if (order - 1.0).abs() == 0.0 {
                    Ok(Self::Manhattan)
                } else if (order - 2.0).abs() == 0.0 {
                    Ok(Self::Euclidean)
                } else {
                    Ok(Self::Minkowski(Minkowski::new(order)?))
                }
            }
            other => Err(TreeError::UnsupportedMetric(format!(
                "unsupported metric '{other}'"
            ))),
        }
    }

    /// Validates domain preconditions (e.g., 2D for haversine, non-negative for statistical metrics).
    pub fn validate_points(&self, coords: &[f64], dim: usize) -> Result<(), TreeError> {
        match self {
            Self::Haversine if dim != 2 => Err(TreeError::InvalidParameter(format!(
                "haversine metric requires 2D (latitude, longitude) coordinates in radians, got dim={dim}"
            ))),
            Self::Jaccard | Self::JensenShannon | Self::Hellinger
                if coords.iter().any(|&v| v < 0.0) =>
            {
                Err(TreeError::InvalidParameter(format!(
                    "{} metric requires non-negative coordinates",
                    self.name()
                )))
            }
            _ => Ok(()),
        }
    }

    /// Returns the canonical human-readable name of this metric.
    #[must_use]
    pub fn name(&self) -> String {
        match self {
            Self::Euclidean => Euclidean.name(),
            Self::Manhattan => Manhattan.name(),
            Self::Chebyshev => Chebyshev.name(),
            Self::Minkowski(m) => m.name(),
            Self::Cosine => Angular.name(),
            Self::Hamming => Hamming.name(),
            Self::Canberra => Canberra.name(),
            Self::Haversine => Haversine.name(),
            Self::Jaccard => Jaccard.name(),
            Self::JensenShannon => JensenShannon.name(),
            Self::Hellinger => Hellinger.name(),
            Self::Precomputed(_) => "precomputed".to_string(),
        }
    }

    /// Evaluates the coordinate distance between two slices of equal dimension.
    #[inline]
    #[must_use]
    pub fn coord_distance(&self, a: &[f64], b: &[f64]) -> Distance {
        match self {
            Self::Euclidean => Euclidean.distance(a, b),
            Self::Manhattan => Manhattan.distance(a, b),
            Self::Chebyshev => Chebyshev.distance(a, b),
            Self::Minkowski(m) => m.distance(a, b),
            Self::Cosine => Angular.distance(a, b),
            Self::Hamming => Hamming.distance(a, b),
            Self::Canberra => Canberra.distance(a, b),
            Self::Haversine => Haversine.distance(a, b),
            Self::Jaccard => Jaccard.distance(a, b),
            Self::JensenShannon => JensenShannon.distance(a, b),
            Self::Hellinger => Hellinger.distance(a, b),
            Self::Precomputed(_) => 0.0,
        }
    }
}

impl Metric for GeneralMetric {
    #[inline]
    fn distance(&self, a: &[f64], b: &[f64]) -> Distance {
        self.coord_distance(a, b)
    }

    fn name(&self) -> String {
        GeneralMetric::name(self)
    }
}

/// Arbitrary finite metric space defined by a precomputed symmetric distance matrix.
///
/// Stores the strict upper triangle in condensed row-major form so memory scales as
/// $\binom{n}{2}$ while lookups execute in $O(1)$ time.
#[derive(Debug, Clone, PartialEq)]
pub struct Precomputed {
    n: usize,
    condensed: Vec<Distance>,
}

impl Precomputed {
    /// Creates a precomputed metric from a condensed upper-triangle distance vector of length $\binom{n}{2}$.
    pub fn from_condensed(n: usize, condensed: Vec<Distance>) -> Result<Self, TreeError> {
        let expected = n.saturating_mul(n.saturating_sub(1)) / 2;
        if condensed.len() != expected {
            return Err(TreeError::InvalidParameter(format!(
                "condensed distance vector length must be {expected} for n={n}, got {}",
                condensed.len()
            )));
        }
        ensure_all_finite(&condensed, "precomputed distances")?;
        if condensed.iter().any(|&d| d < 0.0) {
            return Err(TreeError::InvalidParameter(
                "precomputed distances must be non-negative".to_string(),
            ));
        }
        Ok(Self { n, condensed })
    }

    /// Creates a precomputed metric from a row-major square $n \times n$ symmetric distance matrix.
    pub fn from_square(n: usize, matrix: &[Distance]) -> Result<Self, TreeError> {
        if matrix.len() != n * n {
            return Err(TreeError::InvalidParameter(format!(
                "square distance matrix must have length {}, got {}",
                n * n,
                matrix.len()
            )));
        }
        ensure_all_finite(matrix, "precomputed distance matrix")?;
        let mut condensed = Vec::with_capacity(n.saturating_mul(n.saturating_sub(1)) / 2);
        for i in 0..n {
            for j in (i + 1)..n {
                let dij = matrix[i * n + j];
                if dij < 0.0 {
                    return Err(TreeError::InvalidParameter(
                        "precomputed distances must be non-negative".to_string(),
                    ));
                }
                condensed.push(dij);
            }
        }
        Ok(Self { n, condensed })
    }

    /// Returns the number of points in the finite metric space.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.n
    }

    /// Returns `true` when the finite metric space is empty.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Returns $d(i, j)$ in $O(1)$ time for point indices `i, j < n`.
    #[inline]
    #[must_use]
    pub fn distance_ids(&self, i: PointId, j: PointId) -> Distance {
        let (a, b) = (i as usize, j as usize);
        if a == b {
            return 0.0;
        }
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        let idx = lo * self.n - (lo * (lo + 1)) / 2 + (hi - lo - 1);
        self.condensed[idx]
    }
}

/// Mutual-reachability distance wrapper $d_{\text{mreach}, k}(x, y) = \max\{\text{core}(x), \text{core}(y), d(x, y)\}$.
#[derive(Debug, Clone, PartialEq)]
pub struct MutualReachability<M> {
    inner: M,
    core_distances: Vec<Distance>,
}

impl<M> MutualReachability<M> {
    /// Wraps `inner` with validated non-negative finite per-point core distances.
    pub fn new(inner: M, core_distances: Vec<Distance>) -> Result<Self, TreeError> {
        ensure_all_finite(&core_distances, "core distances")?;
        if core_distances.iter().any(|&c| c < 0.0) {
            return Err(TreeError::InvalidParameter(
                "core distances must be non-negative".to_string(),
            ));
        }
        Ok(Self {
            inner,
            core_distances,
        })
    }

    /// Returns a reference to the underlying base metric.
    #[inline]
    #[must_use]
    pub fn inner(&self) -> &M {
        &self.inner
    }

    /// Returns the slice of per-point core distances.
    #[inline]
    #[must_use]
    pub fn core_distances(&self) -> &[Distance] {
        &self.core_distances
    }

    /// Evaluates the mutual-reachability distance between point IDs `i` and `j` given base distance `base_dist`.
    #[inline]
    #[must_use]
    pub fn combine(&self, i: PointId, j: PointId, base_dist: Distance) -> Distance {
        if i == j {
            return 0.0;
        }
        self.core_distances[i as usize]
            .max(self.core_distances[j as usize])
            .max(base_dist)
    }
}
