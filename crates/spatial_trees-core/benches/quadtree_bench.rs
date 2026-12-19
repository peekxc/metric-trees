//! Microbenchmarks for 2D `QuadTree` and generic `Monopole` / `Quadrupole` Barnes-Hut kernels.

use divan::Bencher;
use ndarray::Array2;
use spatial_trees_core::{
    CentroidSummary, InverseSquareKernel, PointId, QuadTree, QuadraticSummary, evaluate_barnes_hut,
};

#[global_allocator]
static ALLOC: divan::AllocProfiler = divan::AllocProfiler::system();

fn main() {
    divan::main();
}

fn synthetic_2d(n: usize, seed: u64) -> (Array2<f64>, Vec<[f64; 2]>, Vec<f64>) {
    let mut x = seed;
    let mut next_u = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    };
    let mut flat = Vec::with_capacity(n * 2);
    let mut pts = Vec::with_capacity(n);
    let mut masses = Vec::with_capacity(n);
    for _ in 0..n {
        let px = next_u() * 20.0 - 10.0;
        let py = next_u() * 20.0 - 10.0;
        flat.push(px);
        flat.push(py);
        pts.push([px, py]);
        masses.push(0.5 + next_u() * 1.5);
    }
    let arr = Array2::from_shape_vec((n, 2), flat).expect("valid shape");
    (arr, pts, masses)
}

#[divan::bench(args = [1_000, 5_000])]
fn barnes_hut_order0_theta05(bencher: Bencher, n: usize) {
    let (arr, pts, weights) = synthetic_2d(n, 0xCAFE_4444u64);
    let tree = QuadTree::build(arr.view(), Some(&weights), 8, 24).expect("build");
    let ids: Vec<PointId> = (0..n as PointId).collect();
    let kernel = InverseSquareKernel::new(0.1);
    bencher.bench_local(|| {
        evaluate_barnes_hut::<CentroidSummary, _>(&tree, &weights, &pts, &kernel, 0.5, Some(&ids))
            .expect("bh order 0")
    });
}

#[divan::bench(args = [1_000, 5_000])]
fn barnes_hut_order2_theta05(bencher: Bencher, n: usize) {
    let (arr, pts, weights) = synthetic_2d(n, 0xCAFE_4444u64);
    let tree = QuadTree::build(arr.view(), Some(&weights), 8, 24).expect("build");
    let ids: Vec<PointId> = (0..n as PointId).collect();
    let kernel = InverseSquareKernel::new(0.1);
    bencher.bench_local(|| {
        evaluate_barnes_hut::<QuadraticSummary, _>(&tree, &weights, &pts, &kernel, 0.5, Some(&ids))
            .expect("bh order 2")
    });
}
