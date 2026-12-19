//! PyO3 extension module exposing `spatial_trees-core` to Python as `spatial_trees._core`.

mod btree;
mod covertree;
mod dual_tree;
mod greedy_tree;
mod kdtree;
mod quadtree;
mod segment_tree;
mod split_tree;
mod wspd;

use pyo3::prelude::*;

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<kdtree::PyKdTree>()?;
    m.add_class::<covertree::PyCoverTree>()?;
    m.add_class::<greedy_tree::PyGreedyTree>()?;
    m.add_class::<split_tree::PySplitTree>()?;
    m.add_class::<wspd::PyWspd>()?;
    m.add_class::<quadtree::PyQuadTree>()?;
    m.add_class::<segment_tree::PySegmentTree>()?;
    m.add_class::<segment_tree::PyIntervalTree>()?;
    m.add_class::<btree::PyBTree>()?;
    m.add_class::<btree::PySpatialBTree>()?;
    m.add_function(wrap_pyfunction!(btree::py_morton_encode_2d, m)?)?;
    m.add_function(wrap_pyfunction!(btree::py_morton_decode_2d, m)?)?;
    m.add_function(wrap_pyfunction!(btree::py_morton_encode_3d, m)?)?;
    m.add_function(wrap_pyfunction!(btree::py_morton_decode_3d, m)?)?;
    m.add_function(wrap_pyfunction!(btree::py_hilbert_encode_2d, m)?)?;
    m.add_function(wrap_pyfunction!(btree::py_hilbert_decode_2d, m)?)?;
    m.add_function(wrap_pyfunction!(dual_tree::dual_kdtree_knn, m)?)?;
    m.add_function(wrap_pyfunction!(dual_tree::dual_kdtree_radius, m)?)?;
    m.add_function(wrap_pyfunction!(dual_tree::dual_kdtree_mst, m)?)?;
    m.add_function(wrap_pyfunction!(
        dual_tree::dual_kdtree_mutual_reachability_mst,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(dual_tree::dual_covertree_knn, m)?)?;
    m.add_function(wrap_pyfunction!(dual_tree::dual_covertree_radius, m)?)?;
    m.add_function(wrap_pyfunction!(dual_tree::dual_covertree_mst, m)?)?;
    m.add_function(wrap_pyfunction!(
        dual_tree::dual_covertree_mutual_reachability_mst,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(dual_tree::dual_quadtree_knn, m)?)?;
    m.add_function(wrap_pyfunction!(dual_tree::dual_quadtree_radius, m)?)?;
    m.add_function(wrap_pyfunction!(dual_tree::dual_quadtree_mst, m)?)?;
    m.add_function(wrap_pyfunction!(
        dual_tree::dual_quadtree_mutual_reachability_mst,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(dual_tree::dual_greedytree_knn, m)?)?;
    m.add_function(wrap_pyfunction!(dual_tree::dual_greedytree_radius, m)?)?;
    m.add_function(wrap_pyfunction!(dual_tree::dual_greedytree_mst, m)?)?;
    m.add_function(wrap_pyfunction!(
        dual_tree::dual_greedytree_mutual_reachability_mst,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(dual_tree::prim_coords_mst, m)?)?;
    m.add_function(wrap_pyfunction!(dual_tree::prim_square_mst, m)?)?;
    m.add_function(wrap_pyfunction!(dual_tree::prim_condensed_mst, m)?)?;
    m.add_function(wrap_pyfunction!(segment_tree::py_union_area_2d, m)?)?;
    m.add_function(wrap_pyfunction!(segment_tree::py_union_perimeter_2d, m)?)?;
    Ok(())
}
