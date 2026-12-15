//! PyO3 bindings for [`metric_trees_core::BTree`], [`metric_trees_core::SpatialBTree`],
//! and Morton/Hilbert space-filling curve keys.

use metric_trees_core::{
    BTree, NULL_NODE, OrderedF64, OrderedIndex, SpatialBTree, hilbert_decode_2d, hilbert_encode_2d,
    morton_decode_2d, morton_decode_3d, morton_encode_2d, morton_encode_3d,
};
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::kdtree::to_py_err;

type BTreeMetaTuple = (usize, usize, usize, u32);
type BTreeArrayTuple<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);
type BTreeStructureTuple<'py> = (BTreeMetaTuple, BTreeArrayTuple<'py>);
type BatchRangeTuple<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
);
type KeyValArrays<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<i64>>);
type U32Pair<'py> = (Bound<'py, PyArray1<u32>>, Bound<'py, PyArray1<u32>>);
type U32Triple<'py> = (
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
);

fn check_finite(val: f64, name: &str) -> PyResult<f64> {
    if !val.is_finite() {
        return Err(PyValueError::new_err(format!("{name} must be finite")));
    }
    Ok(val)
}

fn to_u32_id(val: i64, name: &str) -> PyResult<u32> {
    u32::try_from(val)
        .map_err(|_| PyValueError::new_err(format!("{name} must fit in uint32, got {val}")))
}

/// Compiled Rust arena order-statistic B-tree exposed as `metric_trees._core._BTree`.
#[pyclass(name = "_BTree", module = "metric_trees._core")]
pub struct PyBTree {
    inner: BTree<OrderedF64>,
}

#[pymethods]
impl PyBTree {
    #[new]
    #[pyo3(signature = (keys=None, values=None, order=16))]
    fn new(
        py: Python<'_>,
        keys: Option<PyReadonlyArray1<'_, f64>>,
        values: Option<PyReadonlyArray1<'_, i64>>,
        order: usize,
    ) -> PyResult<Self> {
        let Some(k_arr) = keys else {
            let inner = BTree::new(order).map_err(to_py_err)?;
            return Ok(Self { inner });
        };
        let k_slice = k_arr.as_slice()?;
        let mut entries = Vec::with_capacity(k_slice.len());
        match values {
            Some(v_arr) => {
                let v_slice = v_arr.as_slice()?;
                if v_slice.len() != k_slice.len() {
                    return Err(PyValueError::new_err(format!(
                        "values length {} != keys length {}",
                        v_slice.len(),
                        k_slice.len()
                    )));
                }
                for (&k, &v) in k_slice.iter().zip(v_slice.iter()) {
                    entries.push((
                        OrderedF64(check_finite(k, "keys")?),
                        to_u32_id(v, "values")?,
                    ));
                }
            }
            None => {
                for (i, &k) in k_slice.iter().enumerate() {
                    entries.push((OrderedF64(check_finite(k, "keys")?), i as u32));
                }
            }
        }
        let inner = py
            .allow_threads(|| BTree::bulk_load(&entries, order))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn n_entries(&self) -> usize {
        self.inner.len()
    }

    #[getter]
    fn order(&self) -> usize {
        self.inner.order()
    }

    #[getter]
    fn n_nodes(&self) -> usize {
        self.inner.num_nodes()
    }

    #[getter]
    fn height(&self) -> u32 {
        self.inner.height()
    }

    fn insert(&mut self, key: f64, value: i64) -> PyResult<()> {
        let k = OrderedF64(check_finite(key, "key")?);
        let v = to_u32_id(value, "value")?;
        self.inner.insert(k, v);
        Ok(())
    }

    #[pyo3(signature = (key, value=None))]
    fn remove(&mut self, key: f64, value: Option<i64>) -> PyResult<bool> {
        let k = OrderedF64(check_finite(key, "key")?);
        let v = match value {
            Some(id) => Some(to_u32_id(id, "value")?),
            None => None,
        };
        Ok(self.inner.remove(k, v))
    }

    fn contains(&self, key: f64) -> PyResult<bool> {
        let k = OrderedF64(check_finite(key, "key")?);
        Ok(self.inner.contains(k))
    }

    fn rank(&self, key: f64) -> PyResult<usize> {
        let k = OrderedF64(check_finite(key, "key")?);
        Ok(self.inner.rank(k))
    }

    fn select(&self, index: usize) -> PyResult<(f64, i64)> {
        let (k, v) = self.inner.select(index).map_err(to_py_err)?;
        Ok((k.0, i64::from(v)))
    }

    fn predecessor(&self, key: f64) -> PyResult<Option<(f64, i64)>> {
        let k = OrderedF64(check_finite(key, "key")?);
        Ok(self
            .inner
            .predecessor(k)
            .map(|(pk, pv)| (pk.0, i64::from(pv))))
    }

    fn successor(&self, key: f64) -> PyResult<Option<(f64, i64)>> {
        let k = OrderedF64(check_finite(key, "key")?);
        Ok(self
            .inner
            .successor(k)
            .map(|(sk, sv)| (sk.0, i64::from(sv))))
    }

    fn range_scan<'py>(&self, py: Python<'py>, low: f64, high: f64) -> PyResult<KeyValArrays<'py>> {
        let lo = OrderedF64(check_finite(low, "low")?);
        let hi = OrderedF64(check_finite(high, "high")?);
        let hits = self.inner.range_scan(lo, hi).map_err(to_py_err)?;
        let ks: Vec<f64> = hits.iter().map(|&(k, _)| k.0).collect();
        let vs: Vec<i64> = hits.iter().map(|&(_, v)| i64::from(v)).collect();
        Ok((PyArray1::from_vec(py, ks), PyArray1::from_vec(py, vs)))
    }

    fn batch_range_scan<'py>(
        &self,
        py: Python<'py>,
        lows: PyReadonlyArray1<'py, f64>,
        highs: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<BatchRangeTuple<'py>> {
        let lo_slice = lows.as_slice()?;
        let hi_slice = highs.as_slice()?;
        if lo_slice.len() != hi_slice.len() {
            return Err(PyValueError::new_err(format!(
                "lows length {} != highs length {}",
                lo_slice.len(),
                hi_slice.len()
            )));
        }
        let mut pairs = Vec::with_capacity(lo_slice.len());
        for (&l, &h) in lo_slice.iter().zip(hi_slice.iter()) {
            pairs.push((
                OrderedF64(check_finite(l, "lows")?),
                OrderedF64(check_finite(h, "highs")?),
            ));
        }
        let (indptr, ks, vs) = py
            .allow_threads(|| {
                let mut indptr = Vec::with_capacity(pairs.len() + 1);
                indptr.push(0i64);
                let mut ks = Vec::new();
                let mut vs = Vec::new();
                for (l, h) in pairs {
                    let hits = self.inner.range_scan(l, h)?;
                    for (k, v) in hits {
                        ks.push(k.0);
                        vs.push(i64::from(v));
                    }
                    indptr.push(ks.len() as i64);
                }
                Ok::<_, metric_trees_core::TreeError>((indptr, ks, vs))
            })
            .map_err(to_py_err)?;
        Ok((
            PyArray1::from_vec(py, indptr),
            PyArray1::from_vec(py, ks),
            PyArray1::from_vec(py, vs),
        ))
    }

    fn entries<'py>(
        &self,
        py: Python<'py>,
    ) -> (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<i64>>) {
        let all = py.allow_threads(|| self.inner.entries());
        let ks: Vec<f64> = all.iter().map(|&(k, _)| k.0).collect();
        let vs: Vec<i64> = all.iter().map(|&(_, v)| i64::from(v)).collect();
        (PyArray1::from_vec(py, ks), PyArray1::from_vec(py, vs))
    }

    fn verify_invariants(&self) -> PyResult<()> {
        self.inner.verify_invariants().map_err(to_py_err)
    }

    fn structure<'py>(&self, py: Python<'py>) -> BTreeStructureTuple<'py> {
        let s = py.allow_threads(|| self.inner.structure());
        let parent: Vec<i64> = s
            .parent
            .into_iter()
            .map(|id| if id == NULL_NODE { -1 } else { i64::from(id) })
            .collect();
        let depth: Vec<i64> = s.depth.into_iter().map(i64::from).collect();
        let key_counts: Vec<i64> = s.key_counts.into_iter().map(i64::from).collect();
        let subtree_sizes: Vec<i64> = s.subtree_sizes.into_iter().map(i64::from).collect();
        (
            (s.n_entries, s.n_nodes, s.order, s.height),
            (
                PyArray1::from_vec(py, parent),
                PyArray1::from_vec(py, depth),
                PyArray1::from_vec(py, key_counts),
                PyArray1::from_vec(py, subtree_sizes),
                PyArray1::from_vec(py, s.min_keys),
                PyArray1::from_vec(py, s.max_keys),
            ),
        )
    }
}

/// Dynamic 2D Morton-keyed spatial B-tree exposed as `metric_trees._core._SpatialBTree`.
#[pyclass(name = "_SpatialBTree", module = "metric_trees._core")]
pub struct PySpatialBTree {
    inner: SpatialBTree,
}

#[pymethods]
impl PySpatialBTree {
    #[new]
    #[pyo3(signature = (points, bounds=None, order=16))]
    fn new(
        py: Python<'_>,
        points: PyReadonlyArray2<'_, f64>,
        bounds: Option<(f64, f64, f64, f64)>,
        order: usize,
    ) -> PyResult<Self> {
        let view = points.as_array();
        if view.ncols() != 2 {
            return Err(PyValueError::new_err(format!(
                "points must have shape (n, 2), got {:?}",
                view.dim()
            )));
        }
        let pts: Vec<[f64; 2]> = view.rows().into_iter().map(|r| [r[0], r[1]]).collect();
        let b = bounds.map(|(x0, y0, x1, y1)| ([x0, y0], [x1, y1]));
        let inner = py
            .allow_threads(|| SpatialBTree::build(&pts, b, order))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn n_points(&self) -> usize {
        self.inner.len()
    }

    #[getter]
    fn order(&self) -> usize {
        self.inner.order()
    }

    #[getter]
    fn bounds(&self) -> (f64, f64, f64, f64) {
        let (lo, hi) = self.inner.bounds();
        (lo[0], lo[1], hi[0], hi[1])
    }

    fn insert(&mut self, x: f64, y: f64) -> PyResult<i64> {
        let id = self.inner.insert([x, y]).map_err(to_py_err)?;
        Ok(i64::from(id))
    }

    fn remove(&mut self, point_id: i64) -> PyResult<bool> {
        let id = to_u32_id(point_id, "point_id")?;
        Ok(self.inner.remove(id))
    }

    fn query_box<'py>(
        &self,
        py: Python<'py>,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let hits = py
            .allow_threads(|| self.inner.query_box([min_x, min_y], [max_x, max_y]))
            .map_err(to_py_err)?;
        let out: Vec<i64> = hits.into_iter().map(i64::from).collect();
        Ok(PyArray1::from_vec(py, out))
    }
}

#[pyfunction]
pub fn py_morton_encode_2d<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'py, u32>,
    ys: PyReadonlyArray1<'py, u32>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let x_s = xs.as_slice()?;
    let y_s = ys.as_slice()?;
    if x_s.len() != y_s.len() {
        return Err(PyValueError::new_err(
            "xs and ys must have identical length",
        ));
    }
    let out: Vec<u64> = x_s
        .iter()
        .zip(y_s.iter())
        .map(|(&x, &y)| morton_encode_2d(x, y))
        .collect();
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
pub fn py_morton_decode_2d<'py>(
    py: Python<'py>,
    codes: PyReadonlyArray1<'py, u64>,
) -> PyResult<U32Pair<'py>> {
    let c_s = codes.as_slice()?;
    let mut xs = Vec::with_capacity(c_s.len());
    let mut ys = Vec::with_capacity(c_s.len());
    for &c in c_s {
        let (x, y) = morton_decode_2d(c);
        xs.push(x);
        ys.push(y);
    }
    Ok((PyArray1::from_vec(py, xs), PyArray1::from_vec(py, ys)))
}

#[pyfunction]
pub fn py_morton_encode_3d<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'py, u32>,
    ys: PyReadonlyArray1<'py, u32>,
    zs: PyReadonlyArray1<'py, u32>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let x_s = xs.as_slice()?;
    let y_s = ys.as_slice()?;
    let z_s = zs.as_slice()?;
    if x_s.len() != y_s.len() || x_s.len() != z_s.len() {
        return Err(PyValueError::new_err(
            "xs, ys, and zs must have identical length",
        ));
    }
    let out: Vec<u64> = x_s
        .iter()
        .zip(y_s.iter())
        .zip(z_s.iter())
        .map(|((&x, &y), &z)| morton_encode_3d(x, y, z))
        .collect();
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
pub fn py_morton_decode_3d<'py>(
    py: Python<'py>,
    codes: PyReadonlyArray1<'py, u64>,
) -> PyResult<U32Triple<'py>> {
    let c_s = codes.as_slice()?;
    let mut xs = Vec::with_capacity(c_s.len());
    let mut ys = Vec::with_capacity(c_s.len());
    let mut zs = Vec::with_capacity(c_s.len());
    for &c in c_s {
        let (x, y, z) = morton_decode_3d(c);
        xs.push(x);
        ys.push(y);
        zs.push(z);
    }
    Ok((
        PyArray1::from_vec(py, xs),
        PyArray1::from_vec(py, ys),
        PyArray1::from_vec(py, zs),
    ))
}

#[pyfunction]
pub fn py_hilbert_encode_2d<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'py, u32>,
    ys: PyReadonlyArray1<'py, u32>,
    bits: u32,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let x_s = xs.as_slice()?;
    let y_s = ys.as_slice()?;
    if x_s.len() != y_s.len() {
        return Err(PyValueError::new_err(
            "xs and ys must have identical length",
        ));
    }
    let mut out = Vec::with_capacity(x_s.len());
    for (&x, &y) in x_s.iter().zip(y_s.iter()) {
        out.push(hilbert_encode_2d(x, y, bits).map_err(to_py_err)?);
    }
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
pub fn py_hilbert_decode_2d<'py>(
    py: Python<'py>,
    codes: PyReadonlyArray1<'py, u64>,
    bits: u32,
) -> PyResult<U32Pair<'py>> {
    let c_s = codes.as_slice()?;
    let mut xs = Vec::with_capacity(c_s.len());
    let mut ys = Vec::with_capacity(c_s.len());
    for &c in c_s {
        let (x, y) = hilbert_decode_2d(c, bits).map_err(to_py_err)?;
        xs.push(x);
        ys.push(y);
    }
    Ok((PyArray1::from_vec(py, xs), PyArray1::from_vec(py, ys)))
}
