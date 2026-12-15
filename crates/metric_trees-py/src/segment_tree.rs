//! PyO3 bindings for [`metric_trees_core::SegmentTree`] and [`metric_trees_core::IntervalTree`].

use metric_trees_core::{IntervalIndex, IntervalTree, RangeAggregate, SegmentOp, SegmentTree};
use ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::kdtree::to_py_err;

type SegMetaTuple = (usize, usize, String);
type SegArrayTuple<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);
type SegStructureTuple<'py> = (SegMetaTuple, SegArrayTuple<'py>);
type BatchQueryArrays<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<i64>>);
type CsrIndptrIndices<'py> = (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>);

type IntervalArrayTuple<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
);
type IntervalStructureTuple<'py> = (usize, IntervalArrayTuple<'py>);

fn parse_segment_op(op: &str) -> PyResult<SegmentOp> {
    match op {
        "sum" => Ok(SegmentOp::Sum),
        "min" => Ok(SegmentOp::Min),
        "max" => Ok(SegmentOp::Max),
        "argmin" => Ok(SegmentOp::ArgMin),
        "argmax" => Ok(SegmentOp::ArgMax),
        _ => Err(PyValueError::new_err(format!(
            "unsupported SegmentTree op {op:?}; expected 'sum', 'min', 'max', 'argmin', or 'argmax'"
        ))),
    }
}

/// Compiled Rust lazy segment tree exposed as `metric_trees._core._SegmentTree`.
#[pyclass(name = "_SegmentTree", module = "metric_trees._core")]
pub struct PySegmentTree {
    inner: SegmentTree,
}

#[pymethods]
impl PySegmentTree {
    #[new]
    #[pyo3(signature = (values, op="sum"))]
    fn new(py: Python<'_>, values: PyReadonlyArray1<'_, f64>, op: &str) -> PyResult<Self> {
        let seg_op = parse_segment_op(op)?;
        let slice = values.as_slice()?.to_vec();
        let inner = py
            .allow_threads(|| SegmentTree::build(&slice, seg_op))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn n(&self) -> usize {
        self.inner.len()
    }

    #[getter]
    fn op(&self) -> &'static str {
        self.inner.op().name()
    }

    fn query(&mut self, start: usize, end: usize) -> PyResult<(f64, Option<i64>)> {
        let res = self.inner.query(start, end).map_err(to_py_err)?;
        Ok((res.value, res.index.map(i64::from)))
    }

    fn query_batch<'py>(
        &mut self,
        py: Python<'py>,
        ranges: PyReadonlyArray2<'py, i64>,
    ) -> PyResult<BatchQueryArrays<'py>> {
        let view = ranges.as_array();
        if view.ncols() != 2 {
            return Err(PyValueError::new_err(format!(
                "ranges must have shape (m, 2), got {:?}",
                view.dim()
            )));
        }
        let mut pairs = Vec::with_capacity(view.nrows());
        for row in view.rows() {
            if row[0] < 0 || row[1] < 0 {
                return Err(PyValueError::new_err("range indices must be non-negative"));
            }
            pairs.push((row[0] as usize, row[1] as usize));
        }
        let results = py
            .allow_threads(|| self.inner.query_batch(&pairs))
            .map_err(to_py_err)?;
        let vals: Vec<f64> = results.iter().map(|r| r.value).collect();
        let idxs: Vec<i64> = results
            .iter()
            .map(|r| r.index.map_or(-1, i64::from))
            .collect();
        Ok((PyArray1::from_vec(py, vals), PyArray1::from_vec(py, idxs)))
    }

    fn update_point(&mut self, index: usize, value: f64) -> PyResult<()> {
        self.inner.update_point(index, value).map_err(to_py_err)
    }

    fn range_add(&mut self, start: usize, end: usize, delta: f64) -> PyResult<()> {
        self.inner.range_add(start, end, delta).map_err(to_py_err)
    }

    fn range_assign(&mut self, start: usize, end: usize, value: f64) -> PyResult<()> {
        self.inner
            .range_assign(start, end, value)
            .map_err(to_py_err)
    }

    fn to_array<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let vals = py.allow_threads(|| self.inner.to_vec());
        PyArray1::from_vec(py, vals)
    }

    fn structure<'py>(&self, py: Python<'py>) -> SegStructureTuple<'py> {
        let s = py.allow_threads(|| self.inner.structure());
        (
            (s.n, s.cap, s.op),
            (
                PyArray1::from_vec(py, s.values),
                PyArray1::from_vec(py, s.tree_values),
            ),
        )
    }
}

/// Compiled Rust elementary-interval tree exposed as `metric_trees._core._IntervalTree`.
#[pyclass(name = "_IntervalTree", module = "metric_trees._core")]
pub struct PyIntervalTree {
    inner: IntervalTree,
}

#[pymethods]
impl PyIntervalTree {
    #[new]
    #[pyo3(signature = (intervals, points=None))]
    fn new(
        py: Python<'_>,
        intervals: PyReadonlyArray2<'_, f64>,
        points: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<Self> {
        let view = intervals.as_array();
        if view.ncols() != 2 {
            return Err(PyValueError::new_err(format!(
                "intervals must have shape (m, 2), got {:?}",
                view.dim()
            )));
        }
        let ivs: Vec<[f64; 2]> = view.rows().into_iter().map(|r| [r[0], r[1]]).collect();
        let pts_vec: Option<Vec<f64>> = match points {
            Some(p) => Some(p.as_slice()?.to_vec()),
            None => None,
        };
        let inner = py
            .allow_threads(|| IntervalTree::build(&ivs, pts_vec.as_deref()))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn n_intervals(&self) -> usize {
        self.inner.num_intervals()
    }

    #[getter]
    fn n_points(&self) -> usize {
        self.inner.num_points()
    }

    fn endpoints<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.endpoints().to_vec())
    }

    fn stab<'py>(&self, py: Python<'py>, x: f64) -> Bound<'py, PyArray1<i64>> {
        let hits: Vec<i64> = self.inner.stab(x).into_iter().map(i64::from).collect();
        PyArray1::from_vec(py, hits)
    }

    fn stab_batch<'py>(
        &self,
        py: Python<'py>,
        xs: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<CsrIndptrIndices<'py>> {
        let slice = xs.as_slice()?.to_vec();
        let csr = py
            .allow_threads(|| self.inner.stab_batch(&slice))
            .map_err(to_py_err)?;
        let indptr: Vec<i64> = csr.indptr.into_iter().map(|v| v as i64).collect();
        let indices: Vec<i64> = csr.indices.into_iter().map(i64::from).collect();
        Ok((
            PyArray1::from_vec(py, indptr),
            PyArray1::from_vec(py, indices),
        ))
    }

    fn query_overlap<'py>(
        &self,
        py: Python<'py>,
        low: f64,
        high: f64,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let hits = self.inner.query_overlap(low, high).map_err(to_py_err)?;
        let out: Vec<i64> = hits.into_iter().map(i64::from).collect();
        Ok(PyArray1::from_vec(py, out))
    }

    fn query_points<'py>(
        &self,
        py: Python<'py>,
        low: f64,
        high: f64,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let hits = self.inner.query_points(low, high).map_err(to_py_err)?;
        let out: Vec<i64> = hits.into_iter().map(i64::from).collect();
        Ok(PyArray1::from_vec(py, out))
    }

    fn interval_points<'py>(
        &self,
        py: Python<'py>,
        interval_id: usize,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let hits = self.inner.interval_points(interval_id).map_err(to_py_err)?;
        let out: Vec<i64> = hits.into_iter().map(i64::from).collect();
        Ok(PyArray1::from_vec(py, out))
    }

    fn structure<'py>(&self, py: Python<'py>) -> PyResult<IntervalStructureTuple<'py>> {
        let s = py.allow_threads(|| self.inner.structure());
        let intervals = Array2::from_shape_vec((s.n_intervals, 2), s.intervals)
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .into_pyarray(py);
        let node_counts =
            PyArray1::from_vec(py, s.node_counts.into_iter().map(i64::from).collect());
        Ok((
            s.n_intervals,
            (
                PyArray1::from_vec(py, s.endpoints),
                intervals,
                node_counts,
                PyArray1::from_vec(py, s.points),
            ),
        ))
    }
}
