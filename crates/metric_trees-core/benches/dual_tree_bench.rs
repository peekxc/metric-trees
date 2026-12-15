//! Microbenchmarks for dual-tree $k$-NN, radius graph, and Dual-Tree Borůvka EMST using `divan`.

use divan::Bencher;
use metric_trees_core::{
    KdTree, LpMetric, SplitRule, TraversalConfig, TraversalOrder, dual_tree_emst, dual_tree_knn,
    dual_tree_radius,
};
use ndarray::Array2;

#[global_allocator]
static ALLOC: divan::AllocProfiler = divan::AllocProfiler::system();

fn main() {
    divan::main();
}

fn clustered_points(n: usize, d: usize, seed: u64) -> Array2<f64> {
    let mut x = seed;
    let mut data = Vec::with_capacity(n * d);
    let n_clusters = 5usize;
    for i in 0..n {
        let cluster = (i % n_clusters) as f64;
        for j in 0..d {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let u = (x >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
            let offset = if j == 0 { cluster * 10.0 } else { 0.0 };
            data.push(offset + u);
        }
    }
    Array2::from_shape_vec((n, d), data).expect("valid shape")
}

#[divan::bench(args = [1_000, 5_000])]
fn dual_knn_2d_k5(bencher: Bencher, n: usize) {
    let pts = clustered_points(n, 2, 0xCAFE_1234u64);
    let tree = KdTree::build(
        pts.view(),
        LpMetric::Euclidean,
        16,
        SplitRule::SlidingMidpoint,
    )
    .expect("build");
    let cfg = TraversalConfig {
        order: TraversalOrder::DepthFirst,
        exclude_self: true,
        ..TraversalConfig::default()
    };
    bencher.bench_local(|| dual_tree_knn(&tree, &tree, 5, cfg).expect("dual knn"));
}

#[divan::bench(args = [1_000, 5_000])]
fn dual_radius_2d(bencher: Bencher, n: usize) {
    let pts = clustered_points(n, 2, 0xCAFE_1234u64);
    let tree = KdTree::build(
        pts.view(),
        LpMetric::Euclidean,
        16,
        SplitRule::SlidingMidpoint,
    )
    .expect("build");
    let cfg = TraversalConfig {
        order: TraversalOrder::DepthFirst,
        exclude_self: true,
        ..TraversalConfig::default()
    };
    bencher.bench_local(|| dual_tree_radius(&tree, &tree, 0.15, cfg).expect("dual radius"));
}

#[divan::bench(args = [1_000, 5_000])]
fn dual_emst_2d(bencher: Bencher, n: usize) {
    let pts = clustered_points(n, 2, 0xCAFE_1234u64);
    let tree = KdTree::build(
        pts.view(),
        LpMetric::Euclidean,
        16,
        SplitRule::SlidingMidpoint,
    )
    .expect("build");
    bencher.bench_local(|| dual_tree_emst(&tree, TraversalConfig::default()).expect("emst"));
}
