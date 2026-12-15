//! PyO3 extension module exposing `metric_trees-core` to Python as `metric_trees._core`.

mod btree;
mod covertree;
mod dual_tree;
mod greedy_tree;
mod kdtree;
mod quadtree;
mod segment_tree;

use pyo3::prelude::*;

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<kdtree::PyKdTree>()?;
    m.add_class::<covertree::PyCoverTree>()?;
    m.add_class::<greedy_tree::PyGreedyTree>()?;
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
    m.add_function(wrap_pyfunction!(dual_tree::dual_kdtree_emst, m)?)?;
    m.add_function(wrap_pyfunction!(
        dual_tree::dual_kdtree_mutual_reachability_emst,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(dual_tree::dual_covertree_knn, m)?)?;
    m.add_function(wrap_pyfunction!(dual_tree::dual_covertree_radius, m)?)?;
    m.add_function(wrap_pyfunction!(dual_tree::dual_covertree_emst, m)?)?;
    m.add_function(wrap_pyfunction!(
        dual_tree::dual_covertree_mutual_reachability_emst,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(dual_tree::dual_quadtree_knn, m)?)?;
    m.add_function(wrap_pyfunction!(dual_tree::dual_quadtree_radius, m)?)?;
    m.add_function(wrap_pyfunction!(dual_tree::dual_quadtree_emst, m)?)?;
    m.add_function(wrap_pyfunction!(
        dual_tree::dual_quadtree_mutual_reachability_emst,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(dual_tree::dual_greedytree_knn, m)?)?;
    m.add_function(wrap_pyfunction!(dual_tree::dual_greedytree_radius, m)?)?;
    m.add_function(wrap_pyfunction!(dual_tree::dual_greedytree_emst, m)?)?;
    m.add_function(wrap_pyfunction!(
        dual_tree::dual_greedytree_mutual_reachability_emst,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(dual_tree::prim_coords_emst, m)?)?;
    m.add_function(wrap_pyfunction!(dual_tree::prim_square_emst, m)?)?;
    m.add_function(wrap_pyfunction!(dual_tree::prim_condensed_emst, m)?)?;
    Ok(())
}
