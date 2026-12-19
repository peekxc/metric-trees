//! PyO3 bindings for 2D [`spatial_trees_core::QuadTree`] and generic Barnes-Hut kernel sums.

use ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use spatial_trees_core::{
    BarnesHutStats, CauchyKernel, CentroidSummary, GaussianKernel, InverseDistanceKernel,
    InverseSquareKernel, LaplaceKernel, LogarithmicKernel, Matern32Kernel, MetricTree, PointId,
    QuadTree, QuadraticSummary, ScalarCauchyKernel, evaluate_barnes_hut,
};

use crate::kdtree::to_py_err;

type KnnArrays<'py> = (Bound<'py, PyArray2<i64>>, Bound<'py, PyArray2<f64>>);
type CsrArrays<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
);
type BhStats = (u64, u64);
type BhVecReturn<'py> = (Bound<'py, PyArray2<f64>>, BhStats);
type BhScalarReturn<'py> = (Bound<'py, PyArray1<f64>>, BhStats);
type QuadMetaTuple = (usize, usize, u32);
type QuadArrayTuple<'py> = (
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
);
type QuadStructureTuple<'py> = (QuadMetaTuple, QuadArrayTuple<'py>);
type BhConfig = (String, u8, f64, f64);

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

fn read_targets_2d(targets: PyReadonlyArray2<'_, f64>) -> PyResult<Vec<[f64; 2]>> {
    let view = targets.as_array();
    if view.ncols() != 2 {
        return Err(PyValueError::new_err(format!(
            "targets must have shape (m, 2), got {:?}",
            view.dim()
        )));
    }
    let mut out = Vec::with_capacity(view.nrows());
    for row in view.rows() {
        let (x, y) = (row[0], row[1]);
        if !x.is_finite() || !y.is_finite() {
            return Err(PyValueError::new_err(
                "targets must contain only finite values",
            ));
        }
        out.push([x, y]);
    }
    Ok(out)
}

fn read_self_ids(self_ids: Option<PyReadonlyArray1<'_, i64>>) -> PyResult<Option<Vec<PointId>>> {
    match self_ids {
        None => Ok(None),
        Some(arr) => {
            let slice = arr.as_slice()?;
            let mut out = Vec::with_capacity(slice.len());
            for &id in slice {
                if id < 0 {
                    return Err(PyValueError::new_err("self_ids must be non-negative"));
                }
                out.push(id as PointId);
            }
            Ok(Some(out))
        }
    }
}

/// Compiled Rust 2D QuadTree exposed to Python as `spatial_trees._core._QuadTree`.
#[pyclass(name = "_QuadTree", module = "spatial_trees._core")]
pub struct PyQuadTree {
    pub(crate) inner: QuadTree,
}

#[pymethods]
impl PyQuadTree {
    #[new]
    #[pyo3(signature = (points, weights=None, leaf_size=8, max_depth=32))]
    fn new(
        py: Python<'_>,
        points: PyReadonlyArray2<'_, f64>,
        weights: Option<PyReadonlyArray1<'_, f64>>,
        leaf_size: usize,
        max_depth: u32,
    ) -> PyResult<Self> {
        let view = points.as_array();
        let weight_vec: Option<Vec<f64>> = match weights {
            Some(w) => Some(w.as_slice()?.to_vec()),
            None => None,
        };
        let inner = py
            .allow_threads(|| QuadTree::build(view, weight_vec.as_deref(), leaf_size, max_depth))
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
    fn max_depth(&self) -> u32 {
        self.inner.max_depth()
    }

    #[getter]
    fn metric(&self) -> &'static str {
        "euclidean"
    }

    #[getter]
    fn bounds(&self) -> Option<(f64, f64, f64, f64)> {
        self.inner
            .bounds()
            .map(|(lo, hi)| (lo[0], lo[1], hi[0], hi[1]))
    }

    fn points<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (pts, _) = py.allow_threads(|| self.inner.points_and_weights_caller_order());
        let arr = Array2::from_shape_vec((self.inner.num_points(), 2), pts)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(arr.into_pyarray(py))
    }

    fn weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let (_, w) = py.allow_threads(|| self.inner.points_and_weights_caller_order());
        PyArray1::from_vec(py, w)
    }

    fn query_box<'py>(
        &self,
        py: Python<'py>,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let ids = py
            .allow_threads(|| self.inner.query_box([min_x, min_y], [max_x, max_y]))
            .map_err(to_py_err)?;
        let out: Vec<i64> = ids.into_iter().map(i64::from).collect();
        Ok(PyArray1::from_vec(py, out))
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

    /// Evaluates a 2D vector-valued kernel (`inverse_square`, `inverse_distance`, `cauchy`)
    /// using an order-0 (`CentroidSummary`) or order-2 (`QuadraticSummary`) Taylor expansion.
    fn barnes_hut_vector<'py>(
        &self,
        py: Python<'py>,
        targets: PyReadonlyArray2<'py, f64>,
        sources: PyReadonlyArray1<'py, f64>,
        config: BhConfig,
        self_ids: Option<PyReadonlyArray1<'py, i64>>,
    ) -> PyResult<BhVecReturn<'py>> {
        let (kernel_name, order, theta, param) = config;
        let t_pts = read_targets_2d(targets)?;
        let s_vals = sources.as_slice()?.to_vec();
        let skip = read_self_ids(self_ids)?;

        let (vecs, stats): (Vec<[f64; 2]>, BarnesHutStats) = py
            .allow_threads(|| {
                dispatch_vector_kernel(
                    &self.inner,
                    &s_vals,
                    &t_pts,
                    &kernel_name,
                    order,
                    theta,
                    param,
                    skip.as_deref(),
                )
            })
            .map_err(to_py_err)?;

        let m = vecs.len();
        let mut flat = Vec::with_capacity(m * 2);
        for [fx, fy] in vecs {
            flat.push(fx);
            flat.push(fy);
        }
        let arr = Array2::from_shape_vec((m, 2), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((
            arr.into_pyarray(py),
            (stats.direct_evals, stats.far_field_evals),
        ))
    }

    /// Evaluates a scalar-valued kernel (`gaussian`, `logarithmic`)
    /// using an order-0 (`CentroidSummary`) or order-2 (`QuadraticSummary`) Taylor expansion.
    fn barnes_hut_scalar<'py>(
        &self,
        py: Python<'py>,
        targets: PyReadonlyArray2<'py, f64>,
        sources: PyReadonlyArray1<'py, f64>,
        config: BhConfig,
        self_ids: Option<PyReadonlyArray1<'py, i64>>,
    ) -> PyResult<BhScalarReturn<'py>> {
        let (kernel_name, order, theta, param) = config;
        let t_pts = read_targets_2d(targets)?;
        let s_vals = sources.as_slice()?.to_vec();
        let skip = read_self_ids(self_ids)?;

        let (vals, stats): (Vec<f64>, BarnesHutStats) = py
            .allow_threads(|| {
                dispatch_scalar_kernel(
                    &self.inner,
                    &s_vals,
                    &t_pts,
                    &kernel_name,
                    order,
                    theta,
                    param,
                    skip.as_deref(),
                )
            })
            .map_err(to_py_err)?;

        Ok((
            PyArray1::from_vec(py, vals),
            (stats.direct_evals, stats.far_field_evals),
        ))
    }

    fn structure<'py>(&self, py: Python<'py>) -> PyResult<QuadStructureTuple<'py>> {
        let s = py.allow_threads(|| self.inner.structure());
        let children = Array2::from_shape_vec((s.n_nodes, 4), node_ids_to_i64(&s.children))
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .into_pyarray(py);
        let parent = PyArray1::from_vec(py, node_ids_to_i64(&s.parent));
        let depth = PyArray1::from_vec(py, s.depth.iter().map(|&d| i64::from(d)).collect());
        let counts = PyArray1::from_vec(py, s.counts.iter().map(|&c| i64::from(c)).collect());
        let cell_centers = Array2::from_shape_vec((s.n_nodes, 2), s.cell_centers)
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .into_pyarray(py);
        let cell_sides = PyArray1::from_vec(py, s.cell_sides);
        let total_weight = PyArray1::from_vec(py, s.total_weight);
        let centroids = Array2::from_shape_vec((s.n_nodes, 2), s.centroids)
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .into_pyarray(py);
        let points = Array2::from_shape_vec((s.n_points, 2), s.points)
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .into_pyarray(py);
        let weights = PyArray1::from_vec(py, s.weights);
        Ok((
            (s.n_points, s.n_nodes, s.height),
            (
                children,
                parent,
                depth,
                counts,
                cell_centers,
                cell_sides,
                total_weight,
                centroids,
                points,
                weights,
            ),
        ))
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_vector_kernel(
    tree: &QuadTree,
    sources: &[f64],
    targets: &[[f64; 2]],
    kernel: &str,
    order: u8,
    theta: f64,
    param: f64,
    self_ids: Option<&[PointId]>,
) -> Result<(Vec<[f64; 2]>, BarnesHutStats), spatial_trees_core::TreeError> {
    match (kernel, order) {
        ("inverse_square", 0) => evaluate_barnes_hut::<CentroidSummary, _>(
            tree,
            sources,
            targets,
            &InverseSquareKernel::new(param),
            theta,
            self_ids,
        ),
        ("inverse_square", 2) => evaluate_barnes_hut::<QuadraticSummary, _>(
            tree,
            sources,
            targets,
            &InverseSquareKernel::new(param),
            theta,
            self_ids,
        ),
        ("inverse_distance", 0) => evaluate_barnes_hut::<CentroidSummary, _>(
            tree,
            sources,
            targets,
            &InverseDistanceKernel::new(param),
            theta,
            self_ids,
        ),
        ("inverse_distance", 2) => evaluate_barnes_hut::<QuadraticSummary, _>(
            tree,
            sources,
            targets,
            &InverseDistanceKernel::new(param),
            theta,
            self_ids,
        ),
        ("cauchy", 0) => evaluate_barnes_hut::<CentroidSummary, _>(
            tree,
            sources,
            targets,
            &CauchyKernel::new(param),
            theta,
            self_ids,
        ),
        ("cauchy", 2) => evaluate_barnes_hut::<QuadraticSummary, _>(
            tree,
            sources,
            targets,
            &CauchyKernel::new(param),
            theta,
            self_ids,
        ),
        _ => Err(spatial_trees_core::TreeError::InvalidParameter(format!(
            "unsupported vector kernel/order pair ({kernel:?}, {order})"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_scalar_kernel(
    tree: &QuadTree,
    sources: &[f64],
    targets: &[[f64; 2]],
    kernel: &str,
    order: u8,
    theta: f64,
    param: f64,
    self_ids: Option<&[PointId]>,
) -> Result<(Vec<f64>, BarnesHutStats), spatial_trees_core::TreeError> {
    match (kernel, order) {
        ("gaussian", 0) => evaluate_barnes_hut::<CentroidSummary, _>(
            tree,
            sources,
            targets,
            &GaussianKernel::new(param),
            theta,
            self_ids,
        ),
        ("gaussian", 2) => evaluate_barnes_hut::<QuadraticSummary, _>(
            tree,
            sources,
            targets,
            &GaussianKernel::new(param),
            theta,
            self_ids,
        ),
        ("logarithmic", 0) => evaluate_barnes_hut::<CentroidSummary, _>(
            tree,
            sources,
            targets,
            &LogarithmicKernel::new(param),
            theta,
            self_ids,
        ),
        ("logarithmic", 2) => evaluate_barnes_hut::<QuadraticSummary, _>(
            tree,
            sources,
            targets,
            &LogarithmicKernel::new(param),
            theta,
            self_ids,
        ),
        ("laplace", 0) => evaluate_barnes_hut::<CentroidSummary, _>(
            tree,
            sources,
            targets,
            &LaplaceKernel::new(param),
            theta,
            self_ids,
        ),
        ("laplace", 2) => evaluate_barnes_hut::<QuadraticSummary, _>(
            tree,
            sources,
            targets,
            &LaplaceKernel::new(param),
            theta,
            self_ids,
        ),
        ("scalar_cauchy", 0) => evaluate_barnes_hut::<CentroidSummary, _>(
            tree,
            sources,
            targets,
            &ScalarCauchyKernel::new(param),
            theta,
            self_ids,
        ),
        ("scalar_cauchy", 2) => evaluate_barnes_hut::<QuadraticSummary, _>(
            tree,
            sources,
            targets,
            &ScalarCauchyKernel::new(param),
            theta,
            self_ids,
        ),
        ("matern32", 0) => evaluate_barnes_hut::<CentroidSummary, _>(
            tree,
            sources,
            targets,
            &Matern32Kernel::new(param),
            theta,
            self_ids,
        ),
        ("matern32", 2) => evaluate_barnes_hut::<QuadraticSummary, _>(
            tree,
            sources,
            targets,
            &Matern32Kernel::new(param),
            theta,
            self_ids,
        ),
        _ => Err(spatial_trees_core::TreeError::InvalidParameter(format!(
            "unsupported scalar kernel/order pair ({kernel:?}, {order})"
        ))),
    }
}
