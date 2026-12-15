//! PyO3 bindings for [`metric_trees_core::CoverTree`].

use metric_trees_core::{CoverMetric, CoverTree, MetricTree, PointId, Precomputed};
use ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::kdtree::to_py_err;

type KnnArrays<'py> = (Bound<'py, PyArray2<i64>>, Bound<'py, PyArray2<f64>>);
type CsrArrays<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
);
type CoverMetaTuple = (usize, usize, usize, f64);
type CoverArrayTuple<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray2<f64>>,
);
type CoverStructureTuple<'py> = (CoverMetaTuple, CoverArrayTuple<'py>);

fn node_ids_to_i64(ids: &[u32]) -> Vec<i64> {
    ids.iter()
        .map(|&id| {
            if id == metric_trees_core::NULL_NODE {
                -1
            } else {
                i64::from(id)
            }
        })
        .collect()
}

/// Compiled Rust Simplified Nearest-Ancestor Cover Tree exposed as `metric_trees._core._CoverTree`.
#[pyclass(name = "_CoverTree", module = "metric_trees._core")]
pub struct PyCoverTree {
    pub(crate) inner: CoverTree,
}

#[pymethods]
impl PyCoverTree {
    #[new]
    #[pyo3(signature = (points, metric="euclidean", p=None, base=1.3))]
    fn new(
        py: Python<'_>,
        points: PyReadonlyArray2<'_, f64>,
        metric: &str,
        p: Option<f64>,
        base: f64,
    ) -> PyResult<Self> {
        let cm = CoverMetric::from_spec(metric, p).map_err(to_py_err)?;
        let view = points.as_array();
        let inner = py
            .allow_threads(|| CoverTree::build(view, cm, base))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (matrix, base=1.3))]
    fn from_square(py: Python<'_>, matrix: PyReadonlyArray2<'_, f64>, base: f64) -> PyResult<Self> {
        let view = matrix.as_array();
        let (n, m) = view.dim();
        if n != m {
            return Err(PyValueError::new_err(format!(
                "precomputed distance matrix must be square, got ({n}, {m})"
            )));
        }
        let flat: Vec<f64> = view.iter().copied().collect();
        let inner = py
            .allow_threads(|| {
                let pre = Precomputed::from_square(n, &flat)?;
                CoverTree::from_precomputed(pre, base)
            })
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (n_points, condensed, base=1.3))]
    fn from_condensed(
        py: Python<'_>,
        n_points: usize,
        condensed: PyReadonlyArray1<'_, f64>,
        base: f64,
    ) -> PyResult<Self> {
        let vals: Vec<f64> = condensed.as_slice()?.to_vec();
        let inner = py
            .allow_threads(|| {
                let pre = Precomputed::from_condensed(n_points, vals)?;
                CoverTree::from_precomputed(pre, base)
            })
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn n_points(&self) -> usize {
        self.inner.num_points()
    }

    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[getter]
    fn n_nodes(&self) -> usize {
        self.inner.num_logical_nodes()
    }

    #[getter]
    fn n_arena_nodes(&self) -> usize {
        self.inner.num_nodes()
    }

    #[getter]
    fn base(&self) -> f64 {
        self.inner.base()
    }

    #[getter]
    fn metric(&self) -> String {
        self.inner.metric().name()
    }

    fn insert(&mut self, py: Python<'_>, point: PyReadonlyArray1<'_, f64>) -> PyResult<i64> {
        let slice = point.as_slice()?;
        let pid = py
            .allow_threads(|| self.inner.insert(slice))
            .map_err(to_py_err)?;
        Ok(i64::from(pid))
    }

    fn remove(&mut self, py: Python<'_>, point_id: usize) -> PyResult<()> {
        if point_id >= self.inner.num_points() {
            return Err(PyValueError::new_err(format!(
                "point index {point_id} out of range for n_points={}",
                self.inner.num_points()
            )));
        }
        py.allow_threads(|| self.inner.remove(point_id as PointId))
            .map_err(to_py_err)
    }

    fn compact(&mut self, py: Python<'_>) {
        py.allow_threads(|| self.inner.compact());
    }

    fn verify_invariants(&self, py: Python<'_>) -> PyResult<()> {
        py.allow_threads(|| self.inner.verify_invariants())
            .map_err(to_py_err)
    }

    fn query_knn<'py>(
        &self,
        py: Python<'py>,
        queries: PyReadonlyArray2<'py, f64>,
        k: usize,
    ) -> PyResult<KnnArrays<'py>> {
        let view = queries.as_array();
        let res = py
            .allow_threads(|| self.inner.query_knn(view, k))
            .map_err(to_py_err)?;
        let idx_i64: Vec<i64> = res.indices.into_iter().map(i64::from).collect();
        let idx_arr = Array2::from_shape_vec((res.num_queries, res.k), idx_i64)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let dist_arr = Array2::from_shape_vec((res.num_queries, res.k), res.distances)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((idx_arr.into_pyarray(py), dist_arr.into_pyarray(py)))
    }

    fn query_radius<'py>(
        &self,
        py: Python<'py>,
        queries: PyReadonlyArray2<'py, f64>,
        radius: f64,
    ) -> PyResult<CsrArrays<'py>> {
        let view = queries.as_array();
        let csr = py
            .allow_threads(|| self.inner.query_radius(view, radius))
            .map_err(to_py_err)?;
        let indptr: Vec<i64> = csr.indptr.into_iter().map(|v| v as i64).collect();
        let indices: Vec<i64> = csr.indices.into_iter().map(i64::from).collect();
        Ok((
            PyArray1::from_vec(py, indptr),
            PyArray1::from_vec(py, indices),
            PyArray1::from_vec(py, csr.data),
        ))
    }

    fn structure<'py>(&self, py: Python<'py>) -> PyResult<CoverStructureTuple<'py>> {
        let s = py.allow_threads(|| self.inner.structure());
        let point_ids = PyArray1::from_vec(py, s.point_ids.iter().map(|&p| i64::from(p)).collect());
        let parent = PyArray1::from_vec(py, node_ids_to_i64(&s.parent));
        let level = PyArray1::from_vec(py, s.level.iter().map(|&l| i64::from(l)).collect());
        let max_dist = PyArray1::from_vec(py, s.max_dist);
        let counts = PyArray1::from_vec(py, s.counts.iter().map(|&c| i64::from(c)).collect());
        let points_shape = if s.dim == 0 {
            (0, 0)
        } else {
            (s.n_points, s.dim)
        };
        let points = Array2::from_shape_vec(points_shape, s.points)
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .into_pyarray(py);
        Ok((
            (s.n_points, s.dim, s.n_nodes, s.base),
            (point_ids, parent, level, max_dist, counts, points),
        ))
    }
}
