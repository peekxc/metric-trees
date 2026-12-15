//! Axis-aligned hyper-rectangle (`Aabb`) and metric ball (`Ball`) geometric bounds.

use crate::types::Distance;

/// Tight axis-aligned hyper-rectangle stored as borrowed coordinate slices.
///
/// Storing node bounding boxes inside flat arena buffers avoids per-node heap
/// allocations while allowing zero-cost views into each node's minimum and
/// maximum coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AabbView<'a> {
    /// Minimum coordinate per axis.
    pub min: &'a [f64],
    /// Maximum coordinate per axis.
    pub max: &'a [f64],
}

impl<'a> AabbView<'a> {
    /// Creates a borrowed view over equal-length `min` and `max` slices.
    #[inline]
    #[must_use]
    pub fn new(min: &'a [f64], max: &'a [f64]) -> Self {
        debug_assert_eq!(min.len(), max.len());
        Self { min, max }
    }

    /// Returns the ambient dimensionality of this bounding box.
    #[inline]
    #[must_use]
    pub fn dim(&self) -> usize {
        self.min.len()
    }

    /// Returns `true` if `point` lies within the closed hyper-rectangle.
    #[inline]
    #[must_use]
    pub fn contains(&self, point: &[f64]) -> bool {
        debug_assert_eq!(point.len(), self.min.len());
        self.min
            .iter()
            .zip(self.max.iter())
            .zip(point.iter())
            .all(|((&lo, &hi), &p)| p >= lo && p <= hi)
    }

    /// Writes the geometric midpoint of this bounding box into `out`.
    #[inline]
    pub fn write_center(&self, out: &mut [f64]) {
        debug_assert_eq!(out.len(), self.min.len());
        for ((dst, &lo), &hi) in out.iter_mut().zip(self.min.iter()).zip(self.max.iter()) {
            *dst = 0.5 * (lo + hi);
        }
    }

    /// Returns the length of the longest side of this bounding box.
    #[inline]
    #[must_use]
    pub fn max_side(&self) -> f64 {
        self.min
            .iter()
            .zip(self.max.iter())
            .fold(0.0_f64, |acc, (&lo, &hi)| acc.max(hi - lo))
    }
}

/// Owned axis-aligned hyper-rectangle for standalone bounds arithmetic.
#[derive(Debug, Clone, PartialEq)]
pub struct Aabb {
    /// Minimum coordinate per axis.
    pub min: Vec<f64>,
    /// Maximum coordinate per axis.
    pub max: Vec<f64>,
}

impl Aabb {
    /// Creates an empty (inverted) bounding box of dimensionality `dim`.
    #[must_use]
    pub fn empty(dim: usize) -> Self {
        Self {
            min: vec![f64::INFINITY; dim],
            max: vec![f64::NEG_INFINITY; dim],
        }
    }

    /// Creates a bounding box from explicit lower and upper coordinate vectors.
    #[must_use]
    pub fn new(min: Vec<f64>, max: Vec<f64>) -> Self {
        debug_assert_eq!(min.len(), max.len());
        Self { min, max }
    }

    /// Borrows this bounding box as an [`AabbView`].
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> AabbView<'_> {
        AabbView::new(&self.min, &self.max)
    }

    /// Expands this bounding box in place to enclose `point`.
    #[inline]
    pub fn include_point(&mut self, point: &[f64]) {
        debug_assert_eq!(point.len(), self.min.len());
        for ((lo, hi), &x) in self
            .min
            .iter_mut()
            .zip(self.max.iter_mut())
            .zip(point.iter())
        {
            *lo = lo.min(x);
            *hi = hi.max(x);
        }
    }

    /// Returns the union (smallest enclosing box) of `self` and `other`.
    #[must_use]
    pub fn union(&self, other: &Self) -> Self {
        debug_assert_eq!(self.min.len(), other.min.len());
        let min = self
            .min
            .iter()
            .zip(other.min.iter())
            .map(|(&a, &b)| a.min(b))
            .collect();
        let max = self
            .max
            .iter()
            .zip(other.max.iter())
            .map(|(&a, &b)| a.max(b))
            .collect();
        Self { min, max }
    }
}

impl std::ops::BitOr for &Aabb {
    type Output = Aabb;

    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

/// Closed metric ball defined by a center coordinate vector and non-negative radius.
#[derive(Debug, Clone, PartialEq)]
pub struct Ball {
    /// Center coordinates of the ball.
    pub center: Vec<f64>,
    /// Radius enclosing all points within the ball.
    pub radius: Distance,
}

impl Ball {
    /// Creates a closed metric ball with the given center and radius.
    #[must_use]
    pub fn new(center: Vec<f64>, radius: Distance) -> Self {
        debug_assert!(radius >= 0.0);
        Self { center, radius }
    }

    /// Triangle-inequality lower bound on the distance from any point in this ball
    /// to a point at distance `center_dist` from the ball's center.
    #[inline]
    #[must_use]
    pub fn min_dist_from_center_dist(&self, center_dist: Distance) -> Distance {
        (center_dist - self.radius).max(0.0)
    }

    /// Triangle-inequality upper bound on the distance from any point in this ball
    /// to a point at distance `center_dist` from the ball's center.
    #[inline]
    #[must_use]
    pub fn max_dist_from_center_dist(&self, center_dist: Distance) -> Distance {
        center_dist + self.radius
    }

    /// Triangle-inequality lower bound between two balls whose centers are `center_dist` apart.
    #[inline]
    #[must_use]
    pub fn min_dist_ball(r_a: Distance, r_b: Distance, center_dist: Distance) -> Distance {
        (center_dist - r_a - r_b).max(0.0)
    }

    /// Triangle-inequality upper bound between two balls whose centers are `center_dist` apart.
    #[inline]
    #[must_use]
    pub fn max_dist_ball(r_a: Distance, r_b: Distance, center_dist: Distance) -> Distance {
        center_dist + r_a + r_b
    }
}

/// Computes the exact 1D distance gap between coordinate `x` and interval `[lo, hi]`.
#[inline]
#[must_use]
pub(crate) fn point_interval_min_gap(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo {
        lo - x
    } else if x > hi {
        x - hi
    } else {
        0.0
    }
}

/// Computes the maximum 1D distance from coordinate `x` to any point in `[lo, hi]`.
#[inline]
#[must_use]
pub(crate) fn point_interval_max_gap(x: f64, lo: f64, hi: f64) -> f64 {
    (x - lo).abs().max((x - hi).abs())
}

/// Computes the minimum 1D gap between intervals `[a_lo, a_hi]` and `[b_lo, b_hi]`.
#[inline]
#[must_use]
pub(crate) fn interval_min_gap(a_lo: f64, a_hi: f64, b_lo: f64, b_hi: f64) -> f64 {
    if a_hi < b_lo {
        b_lo - a_hi
    } else if b_hi < a_lo {
        a_lo - b_hi
    } else {
        0.0
    }
}

/// Computes the maximum 1D span between any point in `[a_lo, a_hi]` and any point in `[b_lo, b_hi]`.
#[inline]
#[must_use]
pub(crate) fn interval_max_gap(a_lo: f64, a_hi: f64, b_lo: f64, b_hi: f64) -> f64 {
    (a_hi - b_lo).abs().max((b_hi - a_lo).abs())
}
