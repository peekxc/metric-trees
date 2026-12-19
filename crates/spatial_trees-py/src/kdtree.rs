//! PyO3 bindings for [`spatial_trees_core::KdTree`].

use ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use spatial_trees_core::{KdTree, LpMetric, Metric, MetricTree, SplitRule, TreeError};

type KnnArrays<'py> = (Bound<'py, PyArray2<i64>>, Bound<'py, PyArray2<f64>>);
type BoundsPair<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);
type CsrArrays<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
);
type MetaTuple = (usize, usize, usize, u32);
type ArrayTuple<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
);
type StructureTuple<'py> = (MetaTuple, ArrayTuple<'py>);

pub(crate) fn to_py_err(err: TreeError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn node_ids_to_i64(ids: &[u32]) -> Vec<i64> {
    ids.iter()
        .map(|&id| {
            if id == spatial_trees_core::NULL_NODE {
                -1
            } else {
                i64::from(id)
            }
        })
        .collect()
}

/// Compiled Rust $k$-d tree exposed to Python as `spatial_trees._core._KdTree`.
#[pyclass(name = "_KdTree", module = "spatial_trees._core")]
pub struct PyKdTree {
    pub(crate) inner: KdTree<LpMetric>,
}

#[pymethods]
impl PyKdTree {
    #[new]
    #[pyo3(signature = (points, metric="euclidean", p=None, leaf_size=16, split_rule="sliding_midpoint"))]
    fn new(
        py: Python<'_>,
        points: PyReadonlyArray2<'_, f64>,
        metric: &str,
        p: Option<f64>,
        leaf_size: usize,
        split_rule: &str,
    ) -> PyResult<Self> {
        let lp = LpMetric::from_spec(metric, p).map_err(to_py_err)?;
        let rule = SplitRule::from_name(split_rule).map_err(to_py_err)?;
        let view = points.as_array();
        let inner = py
            .allow_threads(|| KdTree::build(view, lp, leaf_size, rule))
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
        self.inner.num_nodes()
    }

    #[getter]
    fn height(&self) -> u32 {
        self.inner.height()
    }

    #[getter]
    fn leaf_size(&self) -> usize {
        self.inner.leaf_size()
    }

    #[getter]
    fn metric(&self) -> String {
        self.inner.metric().name()
    }

    #[getter]
    fn split_rule(&self) -> &'static str {
        self.inner.split_rule().as_str()
    }

    #[getter]
    fn layout(&self) -> &'static str {
        self.inner.layout().as_str()
    }

    fn bounds<'py>(&self, py: Python<'py>) -> Option<BoundsPair<'py>> {
        self.inner.bounds().map(|(lo, hi)| {
            (
                PyArray1::from_vec(py, lo.to_vec()),
                PyArray1::from_vec(py, hi.to_vec()),
            )
        })
    }

    fn points<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let pts = py.allow_threads(|| self.inner.points_in_caller_order());
        let arr = Array2::from_shape_vec((self.inner.num_points(), self.inner.dim()), pts)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(arr.into_pyarray(py))
    }

    /// Computes exact or $(1 + \varepsilon)$-approximate $k$ nearest neighbors, releasing the GIL.
    #[pyo3(signature = (queries, k=1, eps=0.0))]
    fn query_knn<'py>(
        &self,
        py: Python<'py>,
        queries: PyReadonlyArray2<'py, f64>,
        k: usize,
        eps: f64,
    ) -> PyResult<KnnArrays<'py>> {
        let view = queries.as_array();
        let res = py
            .allow_threads(|| self.inner.query_knn_approx(view, k, eps))
            .map_err(to_py_err)?;
        let idx_i64: Vec<i64> = res.indices.into_iter().map(i64::from).collect();
        let idx_arr = Array2::from_shape_vec((res.num_queries, res.k), idx_i64)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let dist_arr = Array2::from_shape_vec((res.num_queries, res.k), res.distances)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((idx_arr.into_pyarray(py), dist_arr.into_pyarray(py)))
    }

    /// Counts neighbors within closed radius `radius` using whole-box acceptance.
    fn count_radius<'py>(
        &self,
        py: Python<'py>,
        queries: PyReadonlyArray2<'py, f64>,
        radius: f64,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let view = queries.as_array();
        let counts = py
            .allow_threads(|| self.inner.count_radius(view, radius))
            .map_err(to_py_err)?;
        let out: Vec<i64> = counts.into_iter().map(|c| c as i64).collect();
        Ok(PyArray1::from_vec(py, out))
    }

    /// Returns sorted point indices inside the closed $d$-dimensional box `[low, high]`.
    fn query_box<'py>(
        &self,
        py: Python<'py>,
        low: PyReadonlyArray1<'py, f64>,
        high: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let lo = low.as_slice()?;
        let hi = high.as_slice()?;
        let ids = py
            .allow_threads(|| self.inner.query_box(lo, hi))
            .map_err(to_py_err)?;
        let out: Vec<i64> = ids.into_iter().map(i64::from).collect();
        Ok(PyArray1::from_vec(py, out))
    }

    /// Computes all neighbors within closed radius `radius`, returning canonical CSR arrays.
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

    /// Reorders the node arena into `dfs`, `bfs`, or `veb` cache-oblivious layout.
    #[pyo3(signature = (layout="veb"))]
    fn compact(&mut self, py: Python<'_>, layout: &str) -> PyResult<()> {
        let lay = spatial_trees_core::TreeLayout::from_name(layout).map_err(to_py_err)?;
        py.allow_threads(|| self.inner.compact(lay));
        Ok(())
    }

    /// Exports a flat structural snapshot tuple for visualization and inspection.
    fn structure<'py>(&self, py: Python<'py>) -> PyResult<StructureTuple<'py>> {
        let s = py.allow_threads(|| self.inner.structure());
        let left = PyArray1::from_vec(py, node_ids_to_i64(&s.left));
        let right = PyArray1::from_vec(py, node_ids_to_i64(&s.right));
        let parent = PyArray1::from_vec(py, node_ids_to_i64(&s.parent));
        let depth = PyArray1::from_vec(py, s.depth.iter().map(|&d| i64::from(d)).collect());
        let counts = PyArray1::from_vec(py, s.counts.iter().map(|&c| i64::from(c)).collect());
        let split_dim = PyArray1::from_vec(py, node_ids_to_i64(&s.split_dim));
        let split_val = PyArray1::from_vec(py, s.split_val);
        let aabb_mins = Array2::from_shape_vec((s.n_nodes, s.dim), s.aabb_mins)
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .into_pyarray(py);
        let aabb_maxs = Array2::from_shape_vec((s.n_nodes, s.dim), s.aabb_maxs)
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .into_pyarray(py);
        let points = Array2::from_shape_vec((s.n_points, s.dim), s.points)
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .into_pyarray(py);
        Ok((
            (s.n_points, s.dim, s.n_nodes, s.height),
            (
                left, right, parent, depth, counts, split_dim, split_val, aabb_mins, aabb_maxs,
                points,
            ),
        ))
    }
}
