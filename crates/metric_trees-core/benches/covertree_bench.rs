//! Microbenchmarks for `CoverTree` on low-intrinsic-dimension manifolds embedded in $\mathbb{R}^d$.

use divan::Bencher;
use metric_trees_core::{CoverMetric, CoverTree, TraversalConfig, dual_tree_emst};
use ndarray::Array2;

#[global_allocator]
static ALLOC: divan::AllocProfiler = divan::AllocProfiler::system();

fn main() {
    divan::main();
}

/// Generates points on a 2D helical manifold embedded in `ambient_dim` dimensions.
fn manifold_points(n: usize, ambient_dim: usize, seed: u64) -> Array2<f64> {
    let mut x = seed;
    let mut next_u = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    };
    let mut data = vec![0.0_f64; n * ambient_dim];
    for i in 0..n {
        let t = next_u() * std::f64::consts::TAU * 3.0;
        let s = next_u() * 2.0 - 1.0;
        let row = &mut data[i * ambient_dim..(i + 1) * ambient_dim];
        for (j, slot) in row.iter_mut().enumerate() {
            let phase = (j as f64) * 0.37;
            *slot = (t + phase).sin() + 0.5 * s * (t + phase).cos();
        }
    }
    Array2::from_shape_vec((n, ambient_dim), data).expect("valid shape")
}

#[divan::bench(args = [500, 2_000])]
fn covertree_build_d32(bencher: Bencher, n: usize) {
    let pts = manifold_points(n, 32, 0xCAFE_BEEFu64);
    bencher
        .bench_local(|| CoverTree::build(pts.view(), CoverMetric::Euclidean, 1.3).expect("build"));
}

#[divan::bench(args = [500, 2_000])]
fn covertree_knn_d32_k10(bencher: Bencher, n: usize) {
    let pts = manifold_points(n, 32, 0xCAFE_BEEFu64);
    let queries = manifold_points(128, 32, 0x1234_ABCDu64);
    let tree = CoverTree::build(pts.view(), CoverMetric::Euclidean, 1.3).expect("build");
    bencher.bench_local(|| tree.query_knn(queries.view(), 10).expect("knn"));
}

#[divan::bench(args = [500, 1_500])]
fn covertree_emst_d32(bencher: Bencher, n: usize) {
    let pts = manifold_points(n, 32, 0xCAFE_BEEFu64);
    let tree = CoverTree::build(pts.view(), CoverMetric::Euclidean, 1.3).expect("build");
    bencher.bench_local(|| dual_tree_emst(&tree, TraversalConfig::default()).expect("emst"));
}
