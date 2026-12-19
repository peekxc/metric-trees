//! PyO3 bindings for [`spatial_trees_core::SplitTree`].

use std::sync::Arc;

use ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use spatial_trees_core::{
    LpMetric, Metric, MetricTree, SplitTree, TraversalConfig, TraversalOrder, TraversalStats,
    TreeLayout, dual_tree_knn, dual_tree_mst, dual_tree_mutual_reachability_mst, dual_tree_radius,
};

use crate::kdtree::to_py_err;

type KnnArrays<'py> = (Bound<'py, PyArray2<i64>>, Bound<'py, PyArray2<f64>>);
type BoundsPair<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);
type CsrArrays<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
);
type StatsTuple = (u64, u64, u64, u32);
type ConfigTuple = (String, bool, f64, bool);
type DualKnnReturn<'py> = (
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray2<f64>>,
    StatsTuple,
);
type DualRadiusReturn<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    StatsTuple,
);
type MstReturn<'py> = (
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray1<f64>>,
    StatsTuple,
);
type SplitMetaTuple = (usize, usize, usize, u32);
type SplitArrayTuple<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
);
type SplitStructureTuple<'py> = (SplitMetaTuple, SplitArrayTuple<'py>);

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

fn parse_config(cfg: ConfigTuple) -> PyResult<TraversalConfig> {
    let (traversal, pruning, eps, exclude_self) = cfg;
    let order = TraversalOrder::from_name(&traversal).map_err(to_py_err)?;
    let config = TraversalConfig {
        order,
        pruning,
        eps,
        exclude_self,
    };
    config.validate().map_err(to_py_err)?;
    Ok(config)
}

fn stats_tuple(s: TraversalStats) -> StatsTuple {
    (s.base_cases, s.node_scores, s.prunes, s.rounds)
}

/// Compiled Rust fair split tree exposed to Python as `spatial_trees._core._SplitTree`.
#[pyclass(name = "_SplitTree", module = "spatial_trees._core")]
pub struct PySplitTree {
    pub(crate) inner: Arc<SplitTree<LpMetric>>,
}

#[pymethods]
impl PySplitTree {
    #[new]
    #[pyo3(signature = (points, metric="euclidean", p=None))]
    fn new(
        py: Python<'_>,
        points: PyReadonlyArray2<'_, f64>,
        metric: &str,
        p: Option<f64>,
    ) -> PyResult<Self> {
        let lp = LpMetric::from_spec(metric, p).map_err(to_py_err)?;
        let view = points.as_array();
        let tree = py
            .allow_threads(|| SplitTree::build(view, lp))
            .map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(tree),
        })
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
        self.inner.metric().name()
    }

    #[getter]
    fn layout(&self) -> &'static str {
        self.inner.layout().as_str()
    }

    #[getter]
    fn root_radius(&self) -> f64 {
        self.inner.root_radius()
    }

    fn enclosing_radius(&self, node: i64) -> PyResult<f64> {
        if node < 0 || (node as usize) >= self.inner.num_nodes() {
            return Err(PyIndexError::new_err(format!(
                "node index {node} out of range for {} nodes",
                self.inner.num_nodes()
            )));
        }
        Ok(self.inner.enclosing_radius(node as u32))
    }

    fn bounds<'py>(&self, py: Python<'py>) -> Option<BoundsPair<'py>> {
        self.inner
            .bounds()
            .map(|(lo, hi)| (PyArray1::from_slice(py, lo), PyArray1::from_slice(py, hi)))
    }

    fn points<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let flat = py.allow_threads(|| self.inner.points_in_caller_order());
        let arr = Array2::from_shape_vec((self.inner.num_points(), self.inner.dim()), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(arr.into_pyarray(py))
    }

    #[pyo3(signature = (layout="veb"))]
    fn compact(&mut self, py: Python<'_>, layout: &str) -> PyResult<()> {
        let lay = TreeLayout::from_name(layout).map_err(to_py_err)?;
        py.allow_threads(|| Arc::make_mut(&mut self.inner).compact(lay));
        Ok(())
    }

    fn verify_invariants(&self) -> PyResult<()> {
        self.inner.verify_invariants().map_err(to_py_err)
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
            .allow_threads(|| self.inner.query_knn_approx(view, k, eps))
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

    fn query_box<'py>(
        &self,
        py: Python<'py>,
        low: PyReadonlyArray1<'py, f64>,
        high: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let lo = low.as_slice()?;
        let hi = high.as_slice()?;
        let hits = py
            .allow_threads(|| self.inner.query_box(lo, hi))
            .map_err(to_py_err)?;
        let out: Vec<i64> = hits.into_iter().map(i64::from).collect();
        Ok(PyArray1::from_vec(py, out))
    }

    fn dual_knn<'py>(
        &self,
        py: Python<'py>,
        ref_tree: &Self,
        k: usize,
        config: ConfigTuple,
    ) -> PyResult<DualKnnReturn<'py>> {
        let cfg = parse_config(config)?;
        let (res, stats) = py
            .allow_threads(|| dual_tree_knn(self.inner.as_ref(), ref_tree.inner.as_ref(), k, cfg))
            .map_err(to_py_err)?;
        let idx_i64: Vec<i64> = res.indices.into_iter().map(i64::from).collect();
        let idx_arr = Array2::from_shape_vec((res.num_queries, res.k), idx_i64)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let dist_arr = Array2::from_shape_vec((res.num_queries, res.k), res.distances)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((
            idx_arr.into_pyarray(py),
            dist_arr.into_pyarray(py),
            stats_tuple(stats),
        ))
    }

    fn dual_radius<'py>(
        &self,
        py: Python<'py>,
        ref_tree: &Self,
        radius: f64,
        config: ConfigTuple,
    ) -> PyResult<DualRadiusReturn<'py>> {
        let cfg = parse_config(config)?;
        let (csr, stats) = py
            .allow_threads(|| {
                dual_tree_radius(self.inner.as_ref(), ref_tree.inner.as_ref(), radius, cfg)
            })
            .map_err(to_py_err)?;
        let indptr: Vec<i64> = csr.indptr.into_iter().map(|v| v as i64).collect();
        let indices: Vec<i64> = csr.indices.into_iter().map(i64::from).collect();
        Ok((
            PyArray1::from_vec(py, indptr),
            PyArray1::from_vec(py, indices),
            PyArray1::from_vec(py, csr.data),
            stats_tuple(stats),
        ))
    }

    #[pyo3(signature = (config, core_distances=None))]
    fn mst<'py>(
        &self,
        py: Python<'py>,
        config: ConfigTuple,
        core_distances: Option<PyReadonlyArray1<'py, f64>>,
    ) -> PyResult<MstReturn<'py>> {
        let cfg = parse_config(config)?;
        let res = match core_distances {
            Some(cores) => {
                let slice = cores.as_slice()?.to_vec();
                py.allow_threads(|| {
                    dual_tree_mutual_reachability_mst(self.inner.as_ref(), &slice, cfg)
                })
                .map_err(to_py_err)?
            }
            None => py
                .allow_threads(|| dual_tree_mst(self.inner.as_ref(), cfg))
                .map_err(to_py_err)?,
        };
        let m = res.edges.len();
        let mut flat = Vec::with_capacity(m * 2);
        for [u, v] in res.edges {
            flat.push(i64::from(u));
            flat.push(i64::from(v));
        }
        let edges_arr = Array2::from_shape_vec((m, 2), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((
            edges_arr.into_pyarray(py),
            PyArray1::from_vec(py, res.weights),
            stats_tuple(res.stats),
        ))
    }

    fn structure<'py>(&self, py: Python<'py>) -> PyResult<SplitStructureTuple<'py>> {
        let s = py.allow_threads(|| self.inner.structure());
        let left = PyArray1::from_vec(py, node_ids_to_i64(&s.left));
        let right = PyArray1::from_vec(py, node_ids_to_i64(&s.right));
        let parent = PyArray1::from_vec(py, node_ids_to_i64(&s.parent));
        let depth = PyArray1::from_vec(py, s.depth.iter().map(|&d| i64::from(d)).collect());
        let counts = PyArray1::from_vec(py, s.counts.iter().map(|&c| i64::from(c)).collect());
        let split_dim = PyArray1::from_vec(py, node_ids_to_i64(&s.split_dim));
        let split_val = PyArray1::from_vec(py, s.split_val);
        let max_side = PyArray1::from_vec(py, s.max_side);
        let radii = PyArray1::from_vec(py, s.radii);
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
                left, right, parent, depth, counts, split_dim, split_val, max_side, radii,
                aabb_mins, aabb_maxs, points,
            ),
        ))
    }
}
