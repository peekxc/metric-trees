//! PyO3 bindings for [`spatial_trees_core::GreedyTree`] and greedy permutations.

use ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use spatial_trees_core::{GreedyMetric, GreedyTree, NULL_NODE, Precomputed, TreeLayout};

use crate::kdtree::to_py_err;

type KnnArrays<'py> = (Bound<'py, PyArray2<i64>>, Bound<'py, PyArray2<f64>>);
type CsrArrays<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
);
type PermArrays<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
);
type GreedyMetaTuple = (usize, usize, usize, u32);
type GreedyArrayTuple<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<f64>>,
);
type GreedyStructureTuple<'py> = (GreedyMetaTuple, GreedyArrayTuple<'py>);

fn node_ids_to_i64(ids: &[u32]) -> Vec<i64> {
    ids.iter()
        .map(|&id| if id == NULL_NODE { -1 } else { i64::from(id) })
        .collect()
}

fn parse_greedy_metric(name: &str, p: Option<f64>) -> PyResult<GreedyMetric> {
    GreedyMetric::from_spec(name, p).map_err(to_py_err)
}

/// Compiled Rust binary greedy tree exposed as `spatial_trees._core._GreedyTree`.
#[pyclass(name = "_GreedyTree", module = "spatial_trees._core")]
pub struct PyGreedyTree {
    pub(crate) inner: GreedyTree,
}

#[pymethods]
impl PyGreedyTree {
    #[new]
    #[pyo3(signature = (points, metric="euclidean", p=None, start=0, layout="dfs"))]
    fn new(
        py: Python<'_>,
        points: PyReadonlyArray2<'_, f64>,
        metric: &str,
        p: Option<f64>,
        start: usize,
        layout: &str,
    ) -> PyResult<Self> {
        let gm = parse_greedy_metric(metric, p)?;
        let lay = TreeLayout::from_name(layout).map_err(to_py_err)?;
        let view = points.as_array();
        let mut inner = py
            .allow_threads(|| GreedyTree::build(view, gm, start))
            .map_err(to_py_err)?;
        if lay != TreeLayout::Dfs {
            py.allow_threads(|| inner.compact(lay));
        }
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (matrix, start=0, layout="dfs"))]
    fn from_square(
        py: Python<'_>,
        matrix: PyReadonlyArray2<'_, f64>,
        start: usize,
        layout: &str,
    ) -> PyResult<Self> {
        let lay = TreeLayout::from_name(layout).map_err(to_py_err)?;
        let view = matrix.as_array();
        let (n, m) = view.dim();
        if n != m {
            return Err(PyValueError::new_err(format!(
                "precomputed matrix must be square, got ({n}, {m})"
            )));
        }
        let flat: Vec<f64> = view.iter().copied().collect();
        let mut inner = py
            .allow_threads(|| {
                let pre = Precomputed::from_square(n, &flat)?;
                GreedyTree::from_precomputed(pre, start)
            })
            .map_err(to_py_err)?;
        if lay != TreeLayout::Dfs {
            py.allow_threads(|| inner.compact(lay));
        }
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (n_points, condensed, start=0, layout="dfs"))]
    fn from_condensed(
        py: Python<'_>,
        n_points: usize,
        condensed: PyReadonlyArray1<'_, f64>,
        start: usize,
        layout: &str,
    ) -> PyResult<Self> {
        let lay = TreeLayout::from_name(layout).map_err(to_py_err)?;
        let vals = condensed.as_slice()?.to_vec();
        let mut inner = py
            .allow_threads(|| {
                let pre = Precomputed::from_condensed(n_points, vals)?;
                GreedyTree::from_precomputed(pre, start)
            })
            .map_err(to_py_err)?;
        if lay != TreeLayout::Dfs {
            py.allow_threads(|| inner.compact(lay));
        }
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
    fn metric(&self) -> String {
        self.inner.metric_name()
    }

    #[getter]
    fn layout(&self) -> &'static str {
        self.inner.layout().as_str()
    }

    fn points<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let shape = if self.inner.dim() == 0 {
            (0, 0)
        } else {
            (self.inner.num_points(), self.inner.dim())
        };
        let arr = Array2::from_shape_vec(shape, self.inner.coords().to_vec())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(arr.into_pyarray(py))
    }

    #[pyo3(signature = (layout="veb"))]
    fn compact(&mut self, py: Python<'_>, layout: &str) -> PyResult<()> {
        let lay = TreeLayout::from_name(layout).map_err(to_py_err)?;
        py.allow_threads(|| self.inner.compact(lay));
        Ok(())
    }

    fn permutation<'py>(&self, py: Python<'py>) -> PermArrays<'py> {
        let p = self.inner.permutation();
        let order: Vec<i64> = p.order.iter().map(|&id| i64::from(id)).collect();
        let preds = node_ids_to_i64(&p.predecessors);
        (
            PyArray1::from_vec(py, order),
            PyArray1::from_vec(py, preds),
            PyArray1::from_vec(py, p.radii.clone()),
        )
    }

    fn prefix_net<'py>(&self, py: Python<'py>, k: usize) -> Bound<'py, PyArray1<i64>> {
        let out: Vec<i64> = self
            .inner
            .prefix_net(k)
            .iter()
            .map(|&id| i64::from(id))
            .collect();
        PyArray1::from_vec(py, out)
    }

    fn net_at_radius<'py>(&self, py: Python<'py>, radius: f64) -> Bound<'py, PyArray1<i64>> {
        let out: Vec<i64> = self
            .inner
            .net_at_radius(radius)
            .iter()
            .map(|&id| i64::from(id))
            .collect();
        PyArray1::from_vec(py, out)
    }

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
            .allow_threads(|| self.inner.query_knn(view, k, eps))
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

    fn verify_invariants(&self) -> PyResult<()> {
        self.inner.verify_invariants().map_err(to_py_err)
    }

    fn structure<'py>(&self, py: Python<'py>) -> PyResult<GreedyStructureTuple<'py>> {
        let s = py.allow_threads(|| self.inner.structure());
        let pts_rows = if s.dim == 0 { 0 } else { s.n_points };
        let points = Array2::from_shape_vec((pts_rows, s.dim), s.points)
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .into_pyarray(py);
        Ok((
            (s.n_points, s.dim, s.n_nodes, s.height),
            (
                PyArray1::from_vec(py, node_ids_to_i64(&s.left)),
                PyArray1::from_vec(py, node_ids_to_i64(&s.right)),
                PyArray1::from_vec(py, node_ids_to_i64(&s.parent)),
                PyArray1::from_vec(py, s.depth.into_iter().map(i64::from).collect()),
                PyArray1::from_vec(py, s.centers.into_iter().map(i64::from).collect()),
                PyArray1::from_vec(py, s.radii),
                PyArray1::from_vec(py, s.permutation.into_iter().map(i64::from).collect()),
                PyArray1::from_vec(py, node_ids_to_i64(&s.predecessors)),
                PyArray1::from_vec(py, s.insertion_radii),
                points,
            ),
        ))
    }
}
