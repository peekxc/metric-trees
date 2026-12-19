//! Fundamental index aliases, result containers, and error types for `spatial_trees-core`.

use std::fmt;

/// Compact 0-based identifier referencing a point in the caller's input order.
pub type PointId = u32;

/// Compact 0-based identifier referencing a node in a contiguous tree arena.
pub type NodeId = u32;

/// Sentinel node identifier denoting an absent child or parent link.
pub const NULL_NODE: NodeId = u32::MAX;

/// Canonical scalar distance type used across all metrics and tree queries.
pub type Distance = f64;

/// Compressed Sparse Row (CSR) representation of a variable-degree neighbor graph.
///
/// For query point `i` in `0..num_rows`, its neighbor point identifiers occupy
/// `indices[indptr[i]..indptr[i + 1]]` with corresponding distances in
/// `data[indptr[i]..indptr[i + 1]]`.
#[derive(Debug, Clone, PartialEq)]
pub struct CsrGraph {
    /// Row pointer offsets of length `num_rows + 1`.
    pub indptr: Vec<usize>,
    /// Neighbor point identifiers in caller index order.
    pub indices: Vec<PointId>,
    /// Distances corresponding one-to-one with `indices`.
    pub data: Vec<Distance>,
}

impl CsrGraph {
    /// Creates an empty CSR graph with `num_rows` empty rows.
    #[must_use]
    pub fn empty(num_rows: usize) -> Self {
        Self {
            indptr: vec![0; num_rows + 1],
            indices: Vec::new(),
            data: Vec::new(),
        }
    }

    /// Returns the number of query rows encoded in the CSR graph.
    #[must_use]
    pub fn num_rows(&self) -> usize {
        self.indptr.len().saturating_sub(1)
    }

    /// Returns the total number of stored directed neighbor entries.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.indices.len()
    }
}

/// Dense fixed-$k$ nearest-neighbor query output in row-major `(num_queries, k)` layout.
#[derive(Debug, Clone, PartialEq)]
pub struct KnnResult {
    /// Number of query points.
    pub num_queries: usize,
    /// Number of neighbors returned per query point (clamped to `min(k, n_ref)`).
    pub k: usize,
    /// Flat row-major neighbor identifiers of length `num_queries * k`.
    pub indices: Vec<PointId>,
    /// Flat row-major neighbor distances of length `num_queries * k`.
    pub distances: Vec<Distance>,
}

impl KnnResult {
    /// Creates an empty $k$-NN result with the specified query count and neighbor count.
    #[must_use]
    pub fn empty(num_queries: usize, k: usize) -> Self {
        Self {
            num_queries,
            k,
            indices: Vec::new(),
            distances: Vec::new(),
        }
    }
}

/// Errors raised when constructing trees or validating query parameters.
#[derive(Debug, Clone, PartialEq)]
pub enum TreeError {
    /// Invalid numeric or structural parameter supplied by the caller.
    InvalidParameter(String),
    /// Dimensionality mismatch between reference points and query points or bounds.
    DimensionMismatch { expected: usize, actual: usize },
    /// Point count exceeds the `u32` arena index capacity.
    CapacityExceeded { count: usize },
    /// Metric is incompatible with the requested tree structure.
    UnsupportedMetric(String),
    /// Non-finite (`NaN` or infinite) coordinate or distance encountered.
    NonFiniteValue(String),
    /// Structural invariant violated during verification.
    InvariantViolation(String),
}

impl fmt::Display for TreeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter(msg) => write!(f, "invalid parameter: {msg}"),
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "dimension mismatch: expected {expected}, got {actual}")
            }
            Self::CapacityExceeded { count } => {
                write!(f, "point count {count} exceeds u32 index capacity")
            }
            Self::UnsupportedMetric(msg) => write!(f, "unsupported metric: {msg}"),
            Self::NonFiniteValue(msg) => write!(f, "non-finite value: {msg}"),
            Self::InvariantViolation(msg) => write!(f, "invariant violation: {msg}"),
        }
    }
}

impl std::error::Error for TreeError {}

/// Validates that every value in `slice` is finite (`!is_nan && !is_infinite`).
pub(crate) fn ensure_all_finite(slice: &[f64], label: &str) -> Result<(), TreeError> {
    if slice.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(TreeError::NonFiniteValue(format!(
            "{label} contains NaN or infinite values"
        )))
    }
}

/// Validates that `count` fits strictly below [`NULL_NODE`] so every index is representable.
pub(crate) fn ensure_u32_capacity(count: usize) -> Result<(), TreeError> {
    if count < NULL_NODE as usize {
        Ok(())
    } else {
        Err(TreeError::CapacityExceeded { count })
    }
}
