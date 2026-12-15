//! PyO3 bindings for generic dual-tree queries and Dual-Tree Borůvka EMST.

use metric_trees_core::{
    Angular, Chebyshev, Euclidean, Manhattan, Minkowski, Precomputed, TraversalConfig,
    TraversalOrder, TraversalStats, dual_tree_emst, dual_tree_knn,
    dual_tree_mutual_reachability_emst, dual_tree_radius, prim_emst_coords, prim_emst_precomputed,
};
use ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::covertree::PyCoverTree;
use crate::greedy_tree::PyGreedyTree;
use crate::kdtree::{PyKdTree, to_py_err};
use crate::quadtree::PyQuadTree;

type StatsTuple = (u64, u64, u64, u32);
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
type EmstReturn<'py> = (
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray1<f64>>,
    StatsTuple,
);

type ConfigTuple = (String, bool, f64, bool);

fn stats_to_tuple(s: TraversalStats) -> StatsTuple {
    (s.base_cases, s.node_scores, s.prunes, s.rounds)
}

fn build_config(config: ConfigTuple) -> PyResult<TraversalConfig> {
    let (traversal, pruning, eps, exclude_self) = config;
    let order = TraversalOrder::from_name(&traversal).map_err(to_py_err)?;
    let cfg = TraversalConfig {
        order,
        pruning,
        eps,
        exclude_self,
    };
    cfg.validate().map_err(to_py_err)?;
    Ok(cfg)
}

#[pyfunction]
pub fn dual_kdtree_knn<'py>(
    py: Python<'py>,
    query_tree: &PyKdTree,
    ref_tree: &PyKdTree,
    k: usize,
    config: ConfigTuple,
) -> PyResult<DualKnnReturn<'py>> {
    let cfg = build_config(config)?;
    let (res, stats) = py
        .allow_threads(|| dual_tree_knn(&query_tree.inner, &ref_tree.inner, k, cfg))
        .map_err(to_py_err)?;
    let idx_i64: Vec<i64> = res.indices.into_iter().map(i64::from).collect();
    let idx_arr = Array2::from_shape_vec((res.num_queries, res.k), idx_i64)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let dist_arr = Array2::from_shape_vec((res.num_queries, res.k), res.distances)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((
        idx_arr.into_pyarray(py),
        dist_arr.into_pyarray(py),
        stats_to_tuple(stats),
    ))
}

#[pyfunction]
pub fn dual_kdtree_radius<'py>(
    py: Python<'py>,
    query_tree: &PyKdTree,
    ref_tree: &PyKdTree,
    radius: f64,
    config: ConfigTuple,
) -> PyResult<DualRadiusReturn<'py>> {
    let cfg = build_config(config)?;
    let (csr, stats) = py
        .allow_threads(|| dual_tree_radius(&query_tree.inner, &ref_tree.inner, radius, cfg))
        .map_err(to_py_err)?;
    let indptr: Vec<i64> = csr.indptr.into_iter().map(|v| v as i64).collect();
    let indices: Vec<i64> = csr.indices.into_iter().map(i64::from).collect();
    Ok((
        PyArray1::from_vec(py, indptr),
        PyArray1::from_vec(py, indices),
        PyArray1::from_vec(py, csr.data),
        stats_to_tuple(stats),
    ))
}

#[pyfunction]
pub fn dual_kdtree_emst<'py>(
    py: Python<'py>,
    tree: &PyKdTree,
    config: ConfigTuple,
) -> PyResult<EmstReturn<'py>> {
    let cfg = build_config(config)?;
    let res = py
        .allow_threads(|| dual_tree_emst(&tree.inner, cfg))
        .map_err(to_py_err)?;
    emst_to_py(py, res)
}

#[pyfunction]
pub fn dual_kdtree_mutual_reachability_emst<'py>(
    py: Python<'py>,
    tree: &PyKdTree,
    core_distances: PyReadonlyArray1<'py, f64>,
    config: ConfigTuple,
) -> PyResult<EmstReturn<'py>> {
    let cfg = build_config(config)?;
    let cores = core_distances.as_slice()?;
    let res = py
        .allow_threads(|| dual_tree_mutual_reachability_emst(&tree.inner, cores, cfg))
        .map_err(to_py_err)?;
    emst_to_py(py, res)
}

#[pyfunction]
pub fn dual_covertree_knn<'py>(
    py: Python<'py>,
    query_tree: &PyCoverTree,
    ref_tree: &PyCoverTree,
    k: usize,
    config: ConfigTuple,
) -> PyResult<DualKnnReturn<'py>> {
    let cfg = build_config(config)?;
    let (res, stats) = py
        .allow_threads(|| dual_tree_knn(&query_tree.inner, &ref_tree.inner, k, cfg))
        .map_err(to_py_err)?;
    let idx_i64: Vec<i64> = res.indices.into_iter().map(i64::from).collect();
    let idx_arr = Array2::from_shape_vec((res.num_queries, res.k), idx_i64)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let dist_arr = Array2::from_shape_vec((res.num_queries, res.k), res.distances)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((
        idx_arr.into_pyarray(py),
        dist_arr.into_pyarray(py),
        stats_to_tuple(stats),
    ))
}

#[pyfunction]
pub fn dual_covertree_radius<'py>(
    py: Python<'py>,
    query_tree: &PyCoverTree,
    ref_tree: &PyCoverTree,
    radius: f64,
    config: ConfigTuple,
) -> PyResult<DualRadiusReturn<'py>> {
    let cfg = build_config(config)?;
    let (csr, stats) = py
        .allow_threads(|| dual_tree_radius(&query_tree.inner, &ref_tree.inner, radius, cfg))
        .map_err(to_py_err)?;
    let indptr: Vec<i64> = csr.indptr.into_iter().map(|v| v as i64).collect();
    let indices: Vec<i64> = csr.indices.into_iter().map(i64::from).collect();
    Ok((
        PyArray1::from_vec(py, indptr),
        PyArray1::from_vec(py, indices),
        PyArray1::from_vec(py, csr.data),
        stats_to_tuple(stats),
    ))
}

#[pyfunction]
pub fn dual_covertree_emst<'py>(
    py: Python<'py>,
    tree: &PyCoverTree,
    config: ConfigTuple,
) -> PyResult<EmstReturn<'py>> {
    let cfg = build_config(config)?;
    let res = py
        .allow_threads(|| dual_tree_emst(&tree.inner, cfg))
        .map_err(to_py_err)?;
    emst_to_py(py, res)
}

#[pyfunction]
pub fn dual_covertree_mutual_reachability_emst<'py>(
    py: Python<'py>,
    tree: &PyCoverTree,
    core_distances: PyReadonlyArray1<'py, f64>,
    config: ConfigTuple,
) -> PyResult<EmstReturn<'py>> {
    let cfg = build_config(config)?;
    let cores = core_distances.as_slice()?;
    let res = py
        .allow_threads(|| dual_tree_mutual_reachability_emst(&tree.inner, cores, cfg))
        .map_err(to_py_err)?;
    emst_to_py(py, res)
}

#[pyfunction]
pub fn dual_quadtree_knn<'py>(
    py: Python<'py>,
    query_tree: &PyQuadTree,
    ref_tree: &PyQuadTree,
    k: usize,
    config: ConfigTuple,
) -> PyResult<DualKnnReturn<'py>> {
    let cfg = build_config(config)?;
    let (res, stats) = py
        .allow_threads(|| dual_tree_knn(&query_tree.inner, &ref_tree.inner, k, cfg))
        .map_err(to_py_err)?;
    let idx_i64: Vec<i64> = res.indices.into_iter().map(i64::from).collect();
    let idx_arr = Array2::from_shape_vec((res.num_queries, res.k), idx_i64)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let dist_arr = Array2::from_shape_vec((res.num_queries, res.k), res.distances)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((
        idx_arr.into_pyarray(py),
        dist_arr.into_pyarray(py),
        stats_to_tuple(stats),
    ))
}

#[pyfunction]
pub fn dual_quadtree_radius<'py>(
    py: Python<'py>,
    query_tree: &PyQuadTree,
    ref_tree: &PyQuadTree,
    radius: f64,
    config: ConfigTuple,
) -> PyResult<DualRadiusReturn<'py>> {
    let cfg = build_config(config)?;
    let (csr, stats) = py
        .allow_threads(|| dual_tree_radius(&query_tree.inner, &ref_tree.inner, radius, cfg))
        .map_err(to_py_err)?;
    let indptr: Vec<i64> = csr.indptr.into_iter().map(|v| v as i64).collect();
    let indices: Vec<i64> = csr.indices.into_iter().map(i64::from).collect();
    Ok((
        PyArray1::from_vec(py, indptr),
        PyArray1::from_vec(py, indices),
        PyArray1::from_vec(py, csr.data),
        stats_to_tuple(stats),
    ))
}

#[pyfunction]
pub fn dual_quadtree_emst<'py>(
    py: Python<'py>,
    tree: &PyQuadTree,
    config: ConfigTuple,
) -> PyResult<EmstReturn<'py>> {
    let cfg = build_config(config)?;
    let res = py
        .allow_threads(|| dual_tree_emst(&tree.inner, cfg))
        .map_err(to_py_err)?;
    emst_to_py(py, res)
}

#[pyfunction]
pub fn dual_quadtree_mutual_reachability_emst<'py>(
    py: Python<'py>,
    tree: &PyQuadTree,
    core_distances: PyReadonlyArray1<'py, f64>,
    config: ConfigTuple,
) -> PyResult<EmstReturn<'py>> {
    let cfg = build_config(config)?;
    let cores = core_distances.as_slice()?;
    let res = py
        .allow_threads(|| dual_tree_mutual_reachability_emst(&tree.inner, cores, cfg))
        .map_err(to_py_err)?;
    emst_to_py(py, res)
}

#[pyfunction]
pub fn dual_greedytree_knn<'py>(
    py: Python<'py>,
    query_tree: &PyGreedyTree,
    ref_tree: &PyGreedyTree,
    k: usize,
    config: ConfigTuple,
) -> PyResult<DualKnnReturn<'py>> {
    let cfg = build_config(config)?;
    let (res, stats) = py
        .allow_threads(|| dual_tree_knn(&query_tree.inner, &ref_tree.inner, k, cfg))
        .map_err(to_py_err)?;
    let idx_i64: Vec<i64> = res.indices.into_iter().map(i64::from).collect();
    let idx_arr = Array2::from_shape_vec((res.num_queries, res.k), idx_i64)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let dist_arr = Array2::from_shape_vec((res.num_queries, res.k), res.distances)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((
        idx_arr.into_pyarray(py),
        dist_arr.into_pyarray(py),
        stats_to_tuple(stats),
    ))
}

#[pyfunction]
pub fn dual_greedytree_radius<'py>(
    py: Python<'py>,
    query_tree: &PyGreedyTree,
    ref_tree: &PyGreedyTree,
    radius: f64,
    config: ConfigTuple,
) -> PyResult<DualRadiusReturn<'py>> {
    let cfg = build_config(config)?;
    let (csr, stats) = py
        .allow_threads(|| dual_tree_radius(&query_tree.inner, &ref_tree.inner, radius, cfg))
        .map_err(to_py_err)?;
    let indptr: Vec<i64> = csr.indptr.into_iter().map(|v| v as i64).collect();
    let indices: Vec<i64> = csr.indices.into_iter().map(i64::from).collect();
    Ok((
        PyArray1::from_vec(py, indptr),
        PyArray1::from_vec(py, indices),
        PyArray1::from_vec(py, csr.data),
        stats_to_tuple(stats),
    ))
}

#[pyfunction]
pub fn dual_greedytree_emst<'py>(
    py: Python<'py>,
    tree: &PyGreedyTree,
    config: ConfigTuple,
) -> PyResult<EmstReturn<'py>> {
    let cfg = build_config(config)?;
    let res = py
        .allow_threads(|| dual_tree_emst(&tree.inner, cfg))
        .map_err(to_py_err)?;
    emst_to_py(py, res)
}

#[pyfunction]
pub fn dual_greedytree_mutual_reachability_emst<'py>(
    py: Python<'py>,
    tree: &PyGreedyTree,
    core_distances: PyReadonlyArray1<'py, f64>,
    config: ConfigTuple,
) -> PyResult<EmstReturn<'py>> {
    let cfg = build_config(config)?;
    let cores = core_distances.as_slice()?;
    let res = py
        .allow_threads(|| dual_tree_mutual_reachability_emst(&tree.inner, cores, cfg))
        .map_err(to_py_err)?;
    emst_to_py(py, res)
}

#[pyfunction]
#[pyo3(signature = (points, metric="euclidean", p=None))]
pub fn prim_coords_emst<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    metric: &str,
    p: Option<f64>,
) -> PyResult<EmstReturn<'py>> {
    let view = points.as_array();
    let res = py
        .allow_threads(|| match metric {
            "euclidean" => prim_emst_coords(view, &Euclidean),
            "manhattan" => prim_emst_coords(view, &Manhattan),
            "chebyshev" => prim_emst_coords(view, &Chebyshev),
            "cosine" => prim_emst_coords(view, &Angular),
            "minkowski" => {
                let m = Minkowski::new(p.unwrap_or(2.0))?;
                prim_emst_coords(view, &m)
            }
            other => Err(metric_trees_core::TreeError::UnsupportedMetric(format!(
                "unsupported metric '{other}' for prim_emst"
            ))),
        })
        .map_err(to_py_err)?;
    emst_to_py(py, res)
}

#[pyfunction]
pub fn prim_square_emst<'py>(
    py: Python<'py>,
    matrix: PyReadonlyArray2<'py, f64>,
) -> PyResult<EmstReturn<'py>> {
    let view = matrix.as_array();
    let (n, m) = view.dim();
    if n != m {
        return Err(PyValueError::new_err(format!(
            "precomputed distance matrix must be square, got ({n}, {m})"
        )));
    }
    let flat: Vec<f64> = view.iter().copied().collect();
    let res = py
        .allow_threads(|| {
            let pre = Precomputed::from_square(n, &flat)?;
            Ok(prim_emst_precomputed(&pre))
        })
        .map_err(to_py_err)?;
    emst_to_py(py, res)
}

#[pyfunction]
pub fn prim_condensed_emst<'py>(
    py: Python<'py>,
    n_points: usize,
    condensed: PyReadonlyArray1<'py, f64>,
) -> PyResult<EmstReturn<'py>> {
    let vals = condensed.as_slice()?.to_vec();
    let res = py
        .allow_threads(|| {
            let pre = Precomputed::from_condensed(n_points, vals)?;
            Ok(prim_emst_precomputed(&pre))
        })
        .map_err(to_py_err)?;
    emst_to_py(py, res)
}

fn emst_to_py<'py>(
    py: Python<'py>,
    res: metric_trees_core::EmstResult,
) -> PyResult<EmstReturn<'py>> {
    let n_edges = res.edges.len();
    let mut flat = Vec::with_capacity(n_edges * 2);
    for [u, v] in res.edges {
        flat.push(i64::from(u));
        flat.push(i64::from(v));
    }
    let edges_arr = Array2::from_shape_vec((n_edges, 2), flat)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((
        edges_arr.into_pyarray(py),
        PyArray1::from_vec(py, res.weights),
        stats_to_tuple(res.stats),
    ))
}
