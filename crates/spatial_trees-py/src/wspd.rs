//! PyO3 bindings for [`spatial_trees_core::Wspd`] over `SplitTree`, `GreedyTree`, and `CoverTree`.

use std::sync::Arc;

use ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use spatial_trees_core::{CoverTree, GreedyTree, LpMetric, MetricTree, MstMethod, SplitTree, Wspd};

use crate::covertree::PyCoverTree;
use crate::greedy_tree::PyGreedyTree;
use crate::kdtree::to_py_err;
use crate::split_tree::PySplitTree;

type EdgesAndWeights<'py> = (Bound<'py, PyArray2<i64>>, Bound<'py, PyArray1<f64>>);
type KnnArrays<'py> = (Bound<'py, PyArray2<i64>>, Bound<'py, PyArray2<f64>>);
type SpannerReturn<'py> = (Bound<'py, PyArray2<i64>>, Bound<'py, PyArray1<f64>>, f64);
type DiameterTuple = (i64, i64, f64, f64, f64);
type MstReturn<'py> = (
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray1<f64>>,
    (u64, u64, u64, u32),
);
type PairPointsReturn<'py> = (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>);

enum WspdOwner {
    Split(Arc<SplitTree<LpMetric>>),
    Greedy(GreedyTree),
    Cover(CoverTree),
}

macro_rules! dispatch_owner {
    ($owner:expr, |$t:ident| $body:expr) => {
        match $owner {
            WspdOwner::Split($t) => {
                let $t = $t.as_ref();
                $body
            }
            WspdOwner::Greedy($t) => $body,
            WspdOwner::Cover($t) => $body,
        }
    };
}

/// Compiled Rust Well-Separated Pair Decomposition exposed as `spatial_trees._core._Wspd`.
#[pyclass(name = "_Wspd", module = "spatial_trees._core")]
pub struct PyWspd {
    wspd: Wspd,
    owner: WspdOwner,
}

#[pymethods]
impl PyWspd {
    #[new]
    fn new(py: Python<'_>, tree: &Bound<'_, PyAny>, s: f64) -> PyResult<Self> {
        let owner = if let Ok(st) = tree.extract::<PyRef<'_, PySplitTree>>() {
            WspdOwner::Split(Arc::clone(&st.inner))
        } else if let Ok(gt) = tree.extract::<PyRef<'_, PyGreedyTree>>() {
            WspdOwner::Greedy(gt.inner.clone())
        } else if let Ok(ct) = tree.extract::<PyRef<'_, PyCoverTree>>() {
            WspdOwner::Cover(ct.inner.clone())
        } else {
            return Err(PyTypeError::new_err(
                "_Wspd requires a _SplitTree, _GreedyTree, or _CoverTree",
            ));
        };
        let wspd = py
            .allow_threads(|| dispatch_owner!(&owner, |t| Wspd::build(t, s)))
            .map_err(to_py_err)?;
        Ok(Self { wspd, owner })
    }

    #[getter]
    fn s(&self) -> f64 {
        self.wspd.separation()
    }

    #[getter]
    fn n_points(&self) -> usize {
        self.wspd.num_points()
    }

    #[getter]
    fn n_pairs(&self) -> usize {
        self.wspd.num_pairs()
    }

    fn pairs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i64>>> {
        let m = self.wspd.num_pairs();
        let mut flat = Vec::with_capacity(m * 2);
        for &[u, v] in self.wspd.pairs() {
            flat.push(i64::from(u));
            flat.push(i64::from(v));
        }
        let arr = Array2::from_shape_vec((m, 2), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(arr.into_pyarray(py))
    }

    fn representative_edges<'py>(&self, py: Python<'py>) -> PyResult<EdgesAndWeights<'py>> {
        let (edges, weights) = py
            .allow_threads(|| dispatch_owner!(&self.owner, |t| self.wspd.representative_edges(t)));
        let m = edges.len();
        let mut flat = Vec::with_capacity(m * 2);
        for [u, v] in edges {
            flat.push(i64::from(u));
            flat.push(i64::from(v));
        }
        let arr = Array2::from_shape_vec((m, 2), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((arr.into_pyarray(py), PyArray1::from_vec(py, weights)))
    }

    fn pair_points<'py>(&self, py: Python<'py>, index: i64) -> PyResult<PairPointsReturn<'py>> {
        let m = self.wspd.num_pairs();
        let idx = if index < 0 {
            let shifted = m as i64 + index;
            if shifted < 0 {
                return Err(PyIndexError::new_err(format!(
                    "pair index {index} out of range for {m} pairs"
                )));
            }
            shifted as usize
        } else {
            index as usize
        };
        if idx >= m {
            return Err(PyIndexError::new_err(format!(
                "pair index {index} out of range for {m} pairs"
            )));
        }
        let [u, v] = self.wspd.pairs()[idx];
        let (a_ids, b_ids) = dispatch_owner!(&self.owner, |t| {
            let a: Vec<i64> = t.point_slice(u).iter().map(|&p| i64::from(p)).collect();
            let b: Vec<i64> = t.point_slice(v).iter().map(|&p| i64::from(p)).collect();
            (a, b)
        });
        Ok((PyArray1::from_vec(py, a_ids), PyArray1::from_vec(py, b_ids)))
    }

    fn verify_invariants(&self, py: Python<'_>) -> PyResult<()> {
        py.allow_threads(|| dispatch_owner!(&self.owner, |t| self.wspd.verify_invariants(t)))
            .map_err(to_py_err)
    }

    fn closest_pair(&self, py: Python<'_>) -> PyResult<Option<(i64, i64, f64)>> {
        let res = py
            .allow_threads(|| dispatch_owner!(&self.owner, |t| self.wspd.closest_pair(t)))
            .map_err(to_py_err)?;
        Ok(res.map(|([u, v], d)| (i64::from(u), i64::from(v), d)))
    }

    fn k_closest_pairs<'py>(&self, py: Python<'py>, k: usize) -> PyResult<EdgesAndWeights<'py>> {
        let items =
            py.allow_threads(|| dispatch_owner!(&self.owner, |t| self.wspd.k_closest_pairs(t, k)));
        let m = items.len();
        let mut flat = Vec::with_capacity(m * 2);
        let mut dists = Vec::with_capacity(m);
        for ([u, v], d) in items {
            flat.push(i64::from(u));
            flat.push(i64::from(v));
            dists.push(d);
        }
        let arr = Array2::from_shape_vec((m, 2), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((arr.into_pyarray(py), PyArray1::from_vec(py, dists)))
    }

    fn spanner<'py>(&self, py: Python<'py>) -> PyResult<SpannerReturn<'py>> {
        let sp = py.allow_threads(|| dispatch_owner!(&self.owner, |t| self.wspd.spanner(t)));
        let m = sp.edges.len();
        let mut flat = Vec::with_capacity(m * 2);
        for [u, v] in sp.edges {
            flat.push(i64::from(u));
            flat.push(i64::from(v));
        }
        let arr = Array2::from_shape_vec((m, 2), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((
            arr.into_pyarray(py),
            PyArray1::from_vec(py, sp.weights),
            sp.stretch,
        ))
    }

    fn diameter(&self, py: Python<'_>) -> DiameterTuple {
        let res = py.allow_threads(|| dispatch_owner!(&self.owner, |t| self.wspd.diameter(t)));
        (
            i64::from(res.pair[0]),
            i64::from(res.pair[1]),
            res.distance,
            res.upper_bound,
            res.approx_ratio,
        )
    }

    #[pyo3(signature = (approx=false))]
    fn all_nearest_neighbors<'py>(
        &self,
        py: Python<'py>,
        approx: bool,
    ) -> PyResult<KnnArrays<'py>> {
        let res = py
            .allow_threads(|| {
                dispatch_owner!(&self.owner, |t| self.wspd.all_nearest_neighbors(t, approx))
            })
            .map_err(to_py_err)?;
        let idx_i64: Vec<i64> = res.indices.into_iter().map(i64::from).collect();
        let idx_arr = Array2::from_shape_vec((res.num_queries, res.k), idx_i64)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let dist_arr = Array2::from_shape_vec((res.num_queries, res.k), res.distances)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((idx_arr.into_pyarray(py), dist_arr.into_pyarray(py)))
    }

    #[pyo3(signature = (method="approx"))]
    fn mst<'py>(&self, py: Python<'py>, method: &str) -> PyResult<MstReturn<'py>> {
        let meth = MstMethod::from_name(method).map_err(to_py_err)?;
        let res = py
            .allow_threads(|| dispatch_owner!(&self.owner, |t| self.wspd.mst(t, meth)))
            .map_err(to_py_err)?;
        let m = res.edges.len();
        let mut flat = Vec::with_capacity(m * 2);
        for [u, v] in res.edges {
            flat.push(i64::from(u));
            flat.push(i64::from(v));
        }
        let arr = Array2::from_shape_vec((m, 2), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let st = (
            res.stats.base_cases,
            res.stats.node_scores,
            res.stats.prunes,
            res.stats.rounds,
        );
        Ok((
            arr.into_pyarray(py),
            PyArray1::from_vec(py, res.weights),
            st,
        ))
    }
}
