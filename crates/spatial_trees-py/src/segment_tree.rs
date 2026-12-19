//! PyO3 bindings for [`spatial_trees_core::SegmentTree`] and [`spatial_trees_core::IntervalTree`].

use ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use spatial_trees_core::{
    IntervalBoundary, IntervalIndex, IntervalTree, RangeAggregate, SegmentOp, SegmentTree,
    union_area_2d, union_perimeter_2d,
};

use crate::kdtree::to_py_err;

type SegMetaTuple = (usize, usize, String);
type SegArrayTuple<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<f64>>,
);
type SegStructureTuple<'py> = (SegMetaTuple, SegArrayTuple<'py>);
type QueryArrays<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<i64>>);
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

/// Compiled Rust lazy segment tree exposed as `spatial_trees._core._SegmentTree`.
#[pyclass(name = "_SegmentTree", module = "spatial_trees._core")]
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

    #[classmethod]
    #[pyo3(signature = (endpoints, op="sum"))]
    fn from_endpoints(
        _cls: &Bound<'_, pyo3::types::PyType>,
        py: Python<'_>,
        endpoints: PyReadonlyArray1<'_, f64>,
        op: &str,
    ) -> PyResult<Self> {
        let seg_op = parse_segment_op(op)?;
        let slice = endpoints.as_slice()?.to_vec();
        let inner = py
            .allow_threads(|| SegmentTree::from_endpoints(&slice, seg_op))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[classmethod]
    #[pyo3(signature = (intervals, closed="both", weights=None, op="sum"))]
    fn from_intervals(
        _cls: &Bound<'_, pyo3::types::PyType>,
        py: Python<'_>,
        intervals: PyReadonlyArray2<'_, f64>,
        closed: &str,
        weights: Option<PyReadonlyArray1<'_, f64>>,
        op: &str,
    ) -> PyResult<Self> {
        let seg_op = parse_segment_op(op)?;
        let boundary = IntervalBoundary::from_name(closed).map_err(to_py_err)?;
        let view = intervals.as_array();
        if view.ncols() != 2 {
            return Err(PyValueError::new_err(format!(
                "intervals must have shape (m, 2), got {:?}",
                view.dim()
            )));
        }
        let ivs: Vec<[f64; 2]> = view.rows().into_iter().map(|r| [r[0], r[1]]).collect();
        let ws = match weights {
            Some(w) => Some(w.as_slice()?.to_vec()),
            None => None,
        };
        let inner = py
            .allow_threads(|| SegmentTree::from_intervals(&ivs, boundary, ws.as_deref(), seg_op))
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

    #[getter]
    fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    #[getter]
    fn has_endpoints(&self) -> bool {
        self.inner.has_endpoints()
    }

    #[getter]
    fn n_intervals(&self) -> usize {
        self.inner.num_intervals()
    }

    fn endpoints<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.endpoints().to_vec())
    }

    fn query<'py>(
        &mut self,
        py: Python<'py>,
        ranges: PyReadonlyArray2<'py, i64>,
    ) -> PyResult<QueryArrays<'py>> {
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
            .allow_threads(|| {
                let mut out = Vec::with_capacity(pairs.len());
                for &(l, r) in &pairs {
                    out.push(self.inner.query(l, r)?);
                }
                Ok::<_, spatial_trees_core::TreeError>(out)
            })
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

    #[pyo3(signature = (low, high, closed="both"))]
    fn query_coord(&mut self, low: f64, high: f64, closed: &str) -> PyResult<(f64, i64)> {
        let b = IntervalBoundary::from_name(closed).map_err(to_py_err)?;
        let res = self.inner.query_coord(low, high, b).map_err(to_py_err)?;
        Ok((res.value, res.index.map_or(-1, i64::from)))
    }

    #[pyo3(signature = (low, high, delta, closed="both"))]
    fn range_add_coord(&mut self, low: f64, high: f64, delta: f64, closed: &str) -> PyResult<()> {
        let b = IntervalBoundary::from_name(closed).map_err(to_py_err)?;
        self.inner
            .range_add_coord(low, high, delta, b)
            .map_err(to_py_err)
    }

    #[pyo3(signature = (low, high, value, closed="both"))]
    fn range_assign_coord(
        &mut self,
        low: f64,
        high: f64,
        value: f64,
        closed: &str,
    ) -> PyResult<()> {
        let b = IntervalBoundary::from_name(closed).map_err(to_py_err)?;
        self.inner
            .range_assign_coord(low, high, value, b)
            .map_err(to_py_err)
    }

    #[pyo3(signature = (low, high, closed="both", weight=1.0))]
    fn insert_interval(&mut self, low: f64, high: f64, closed: &str, weight: f64) -> PyResult<i64> {
        let b = IntervalBoundary::from_name(closed).map_err(to_py_err)?;
        let id = self
            .inner
            .insert_interval(low, high, b, weight)
            .map_err(to_py_err)?;
        Ok(i64::from(id))
    }

    fn delete_interval(&mut self, interval_id: u32) -> PyResult<bool> {
        self.inner.delete_interval(interval_id).map_err(to_py_err)
    }

    fn stab<'py>(
        &self,
        py: Python<'py>,
        xs: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<CsrIndptrIndices<'py>> {
        let slice = xs.as_slice()?.to_vec();
        if slice.iter().any(|x| !x.is_finite()) {
            return Err(PyValueError::new_err("probe coordinates must be finite"));
        }
        let (indptr, indices) = py
            .allow_threads(|| {
                let mut indptr = Vec::with_capacity(slice.len() + 1);
                indptr.push(0i64);
                let mut indices = Vec::new();
                for &x in &slice {
                    for id in self.inner.stab(x)? {
                        indices.push(i64::from(id));
                    }
                    indptr.push(indices.len() as i64);
                }
                Ok::<_, spatial_trees_core::TreeError>((indptr, indices))
            })
            .map_err(to_py_err)?;
        Ok((
            PyArray1::from_vec(py, indptr),
            PyArray1::from_vec(py, indices),
        ))
    }

    fn stab_count<'py>(
        &mut self,
        py: Python<'py>,
        xs: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let slice = xs.as_slice()?.to_vec();
        let vals = py
            .allow_threads(|| {
                let mut out = Vec::with_capacity(slice.len());
                for &x in &slice {
                    out.push(self.inner.stab_count(x)?);
                }
                Ok::<_, spatial_trees_core::TreeError>(out)
            })
            .map_err(to_py_err)?;
        Ok(PyArray1::from_vec(py, vals))
    }

    fn value_at<'py>(
        &mut self,
        py: Python<'py>,
        xs: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let slice = xs.as_slice()?.to_vec();
        let vals = py
            .allow_threads(|| {
                let mut out = Vec::with_capacity(slice.len());
                for &x in &slice {
                    out.push(self.inner.value_at(x)?);
                }
                Ok::<_, spatial_trees_core::TreeError>(out)
            })
            .map_err(to_py_err)?;
        Ok(PyArray1::from_vec(py, vals))
    }

    #[pyo3(signature = (low=None, high=None))]
    fn measure(&mut self, low: Option<f64>, high: Option<f64>) -> PyResult<f64> {
        let range = match (low, high) {
            (None, None) => None,
            (Some(lo), Some(hi)) => Some((lo, hi)),
            _ => {
                return Err(PyValueError::new_err(
                    "both low and high must be supplied together, or neither",
                ));
            }
        };
        self.inner.measure(range).map_err(to_py_err)
    }

    fn n_components(&self) -> usize {
        self.inner.n_components()
    }

    #[pyo3(signature = (low=None, high=None))]
    fn max_depth(&mut self, low: Option<f64>, high: Option<f64>) -> PyResult<(f64, Option<f64>)> {
        let range = match (low, high) {
            (None, None) => None,
            (Some(lo), Some(hi)) => Some((lo, hi)),
            _ => {
                return Err(PyValueError::new_err(
                    "both low and high must be supplied together, or neither",
                ));
            }
        };
        self.inner.max_depth(range).map_err(to_py_err)
    }

    fn find_first_ge(
        &mut self,
        start: usize,
        end: usize,
        threshold: f64,
    ) -> PyResult<Option<usize>> {
        self.inner
            .find_first_ge(start, end, threshold)
            .map_err(to_py_err)
    }

    fn prefix_lower_bound(&mut self, target: f64) -> PyResult<Option<usize>> {
        self.inner.prefix_lower_bound(target).map_err(to_py_err)
    }

    fn to_array<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let vals = py.allow_threads(|| self.inner.to_vec());
        PyArray1::from_vec(py, vals)
    }

    fn structure<'py>(&self, py: Python<'py>) -> PyResult<SegStructureTuple<'py>> {
        let s = py.allow_threads(|| self.inner.structure());
        let m = s.intervals.len() / 2;
        let iv_mat = Array2::from_shape_vec((m, 2), s.intervals)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((
            (s.n, s.cap, s.op),
            (
                PyArray1::from_vec(py, s.values),
                PyArray1::from_vec(py, s.tree_values),
                PyArray1::from_vec(py, s.endpoints),
                iv_mat.into_pyarray(py),
            ),
        ))
    }
}

/// Computes exact 2D union area of axis-aligned rectangles `[x0, y0, x1, y1]` in $O(n \log n)$.
#[pyfunction(name = "union_area_2d")]
pub fn py_union_area_2d(py: Python<'_>, rectangles: PyReadonlyArray2<'_, f64>) -> PyResult<f64> {
    let view = rectangles.as_array();
    if view.ncols() != 4 {
        return Err(PyValueError::new_err(format!(
            "rectangles must have shape (n, 4), got {:?}",
            view.dim()
        )));
    }
    let rects: Vec<[f64; 4]> = view
        .rows()
        .into_iter()
        .map(|r| [r[0], r[1], r[2], r[3]])
        .collect();
    py.allow_threads(|| union_area_2d(&rects))
        .map_err(to_py_err)
}

/// Computes exact 2D union perimeter of axis-aligned rectangles `[x0, y0, x1, y1]` in $O(n \log n)$.
#[pyfunction(name = "union_perimeter_2d")]
pub fn py_union_perimeter_2d(
    py: Python<'_>,
    rectangles: PyReadonlyArray2<'_, f64>,
) -> PyResult<f64> {
    let view = rectangles.as_array();
    if view.ncols() != 4 {
        return Err(PyValueError::new_err(format!(
            "rectangles must have shape (n, 4), got {:?}",
            view.dim()
        )));
    }
    let rects: Vec<[f64; 4]> = view
        .rows()
        .into_iter()
        .map(|r| [r[0], r[1], r[2], r[3]])
        .collect();
    py.allow_threads(|| union_perimeter_2d(&rects))
        .map_err(to_py_err)
}

/// Compiled Rust elementary-interval tree exposed as `spatial_trees._core._IntervalTree`.
#[pyclass(name = "_IntervalTree", module = "spatial_trees._core")]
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

    #[getter]
    fn n_nodes(&self) -> usize {
        self.inner.num_nodes()
    }

    #[getter]
    fn height(&self) -> u32 {
        self.inner.height()
    }

    #[getter]
    fn bounds(&self) -> Option<(f64, f64)> {
        self.inner.bounds()
    }

    fn endpoints<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.endpoints().to_vec())
    }

    fn stab<'py>(
        &self,
        py: Python<'py>,
        xs: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<CsrIndptrIndices<'py>> {
        let slice = xs.as_slice()?.to_vec();
        if slice.iter().any(|x| !x.is_finite()) {
            return Err(PyValueError::new_err("values must be finite"));
        }
        let (indptr, indices) = py.allow_threads(|| {
            let mut indptr = Vec::with_capacity(slice.len() + 1);
            indptr.push(0i64);
            let mut indices = Vec::new();
            for &x in &slice {
                for id in self.inner.stab(x) {
                    indices.push(i64::from(id));
                }
                indptr.push(indices.len() as i64);
            }
            (indptr, indices)
        });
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
