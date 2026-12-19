//! Microbenchmarks for `KdTree` construction and queries using `divan` with allocation tracking.

use divan::Bencher;
use ndarray::Array2;
use spatial_trees_core::{KdTree, LpMetric, SplitRule};

#[global_allocator]
static ALLOC: divan::AllocProfiler = divan::AllocProfiler::system();

fn main() {
    divan::main();
}

fn synthetic_points(n: usize, d: usize, seed: u64) -> Array2<f64> {
    let mut x = seed;
    let mut data = Vec::with_capacity(n * d);
    for _ in 0..n * d {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let u = (x >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        data.push(u * 2.0 - 1.0);
    }
    Array2::from_shape_vec((n, d), data).expect("valid shape")
}

#[divan::bench(args = [1_000, 10_000])]
fn kdtree_build_2d(bencher: Bencher, n: usize) {
    let pts = synthetic_points(n, 2, 0xCAFE_BABEu64);
    bencher.bench_local(|| {
        KdTree::build(
            pts.view(),
            LpMetric::Euclidean,
            16,
            SplitRule::SlidingMidpoint,
        )
        .expect("build")
    });
}

#[divan::bench(args = [1_000, 10_000])]
fn kdtree_knn_2d_k10(bencher: Bencher, n: usize) {
    let pts = synthetic_points(n, 2, 0xCAFE_BABEu64);
    let queries = synthetic_points(256, 2, 0xBEEF_1234u64);
    let tree = KdTree::build(
        pts.view(),
        LpMetric::Euclidean,
        16,
        SplitRule::SlidingMidpoint,
    )
    .expect("build");
    bencher.bench_local(|| tree.query_knn(queries.view(), 10).expect("knn"));
}

#[divan::bench(args = [1_000, 10_000])]
fn kdtree_radius_2d(bencher: Bencher, n: usize) {
    let pts = synthetic_points(n, 2, 0xCAFE_BABEu64);
    let queries = synthetic_points(256, 2, 0xBEEF_1234u64);
    let tree = KdTree::build(
        pts.view(),
        LpMetric::Euclidean,
        16,
        SplitRule::SlidingMidpoint,
    )
    .expect("build");
    bencher.bench_local(|| tree.query_radius(queries.view(), 0.08).expect("radius"));
}
