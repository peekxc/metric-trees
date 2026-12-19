//! Divan benchmarks for `SegmentTree`, `IntervalTree`, and `BTree`.

use divan::Bencher;
use spatial_trees_core::{
    BTree, IntervalIndex, IntervalTree, OrderedF64, OrderedIndex, RangeAggregate, SegmentOp,
    SegmentTree,
};

#[global_allocator]
static ALLOC: divan::AllocProfiler = divan::AllocProfiler::system();

fn main() {
    divan::main();
}

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
}

#[divan::bench(args = [1_000, 10_000, 50_000])]
fn segment_tree_range_add_and_query(bencher: Bencher, n: usize) {
    let mut rng = Rng(1);
    let vals: Vec<f64> = (0..n).map(|_| rng.next_f64() * 100.0).collect();
    let mut seg = SegmentTree::build(&vals, SegmentOp::Sum).expect("build");
    let queries: Vec<(usize, usize)> = (0..500)
        .map(|_| {
            let a = (rng.next_u64() as usize) % n;
            let b = (rng.next_u64() as usize) % n;
            (a.min(b), a.max(b) + 1)
        })
        .collect();
    bencher.bench_local(|| {
        let mut acc = 0.0_f64;
        for &(l, r) in &queries {
            seg.range_add(l, r, 0.25).expect("add");
            acc += seg.query(l, r).expect("q").value;
        }
        divan::black_box(acc);
    });
}

#[divan::bench(args = [500, 2_000, 10_000])]
fn interval_tree_stab_1000(bencher: Bencher, m: usize) {
    let mut rng = Rng(2);
    let ivs: Vec<[f64; 2]> = (0..m)
        .map(|_| {
            let a = rng.next_f64() * 1000.0;
            [a, a + rng.next_f64() * 5.0]
        })
        .collect();
    let tree = IntervalTree::build(&ivs, None).expect("build");
    let xs: Vec<f64> = (0..1000).map(|_| rng.next_f64() * 1000.0).collect();
    bencher.bench_local(|| {
        let mut total = 0usize;
        for &x in &xs {
            total += tree.stab(x).len();
        }
        divan::black_box(total);
    });
}

#[divan::bench(args = [1_000, 10_000, 50_000])]
fn btree_rank_select_1000(bencher: Bencher, n: usize) {
    let mut rng = Rng(3);
    let entries: Vec<(OrderedF64, u32)> = (0..n)
        .map(|i| (OrderedF64(rng.next_f64() * 1000.0), i as u32))
        .collect();
    let bt = BTree::bulk_load(&entries, 16).expect("bulk");
    let probes: Vec<f64> = (0..1000).map(|_| rng.next_f64() * 1000.0).collect();
    bencher.bench_local(|| {
        let mut acc = 0usize;
        for &p in &probes {
            let r = bt.rank(OrderedF64(p));
            if r < n {
                acc += bt.select(r).expect("sel").1 as usize;
            }
        }
        divan::black_box(acc);
    });
}
