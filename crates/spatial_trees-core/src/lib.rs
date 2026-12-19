//! Pure-Rust spatial and metric indexing kernels for `spatial_trees`.
//!
//! This crate has zero Python/FFI dependencies and compiles cleanly to `wasm32-unknown-unknown`.

pub mod bounds;
pub mod btree;
pub mod covertree;
pub mod dsu;
pub mod dual_tree;
pub mod greedy_tree;
pub mod inspect;
pub mod kdtree;
pub mod metrics;
pub mod quadtree;
pub mod segment_tree;
pub mod split_tree;
pub mod tree;
pub mod types;
pub mod veb;
pub mod wspd;

pub use bounds::{Aabb, AabbView, Ball};
pub use btree::{
    BTree, OrderedF64, OrderedIndex, SpatialBTree, hilbert_decode_2d, hilbert_encode_2d,
    morton_decode_2d, morton_decode_3d, morton_encode_2d, morton_encode_3d,
};
pub use covertree::{CoverMetric, CoverNode, CoverTree};
pub use dsu::DisjointSet;
pub use dual_tree::{
    BarnesHutStats, CauchyKernel, CellSummary, CentroidSummary, DualTreeRule, GaussianKernel,
    InverseDistanceKernel, InverseSquareKernel, KernelSum, LaplaceKernel, LogarithmicKernel,
    Matern32Kernel, MstResult, MutualReachabilityTreeMetric, QuadraticSummary, ScalarCauchyKernel,
    TraversalConfig, TraversalOrder, TraversalStats, build_summaries, dual_tree_knn, dual_tree_mst,
    dual_tree_mst_with_metric, dual_tree_mutual_reachability_mst, dual_tree_radius,
    evaluate_barnes_hut, evaluate_direct, prim_mst_coords, prim_mst_precomputed, traverse_dual,
};
pub use greedy_tree::{
    GreedyMetric, GreedyNode, GreedyPermutation, GreedyTree, compute_greedy_permutation,
};
pub use inspect::{
    BTreeStructure, CoverTreeStructure, GreedyTreeStructure, IntervalTreeStructure,
    KdTreeStructure, QuadTreeStructure, SegmentTreeStructure, SplitTreeStructure,
};
pub use kdtree::{KdNode, KdTree, SplitRule};
pub use metrics::{
    Angular, Canberra, Chebyshev, Euclidean, GeneralMetric, Hamming, Haversine, Hellinger, Jaccard,
    JensenShannon, LpMetric, Manhattan, Metric, Minkowski, MutualReachability, Precomputed,
};
pub use quadtree::{BBox2D, QuadNode, QuadTree};
pub use segment_tree::{
    IntervalBoundary, IntervalIndex, IntervalTree, Monoid, MonoidSegmentTree, RangeAggregate,
    SegmentOp, SegmentTree, SegmentValue, union_area_2d, union_perimeter_2d,
};
pub use split_tree::{SplitNode, SplitTree};
pub use tree::{BaseTreeMetric, MetricTree, TreeMetric};
pub use types::{CsrGraph, Distance, KnnResult, NULL_NODE, NodeId, PointId, TreeError};
pub use veb::{TreeLayout, compute_bfs_order, compute_veb_order};
pub use wspd::{DiameterResult, MstMethod, SpannerResult, Wspd, WspdTree};

#[cfg(test)]
mod tests {
    use ndarray::Array2;

    use super::*;

    /// Deterministic xorshift64 PRNG so core tests stay WASM-clean with zero extra dependencies.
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

        fn uniform_matrix(&mut self, n: usize, d: usize) -> Array2<f64> {
            let data: Vec<f64> = (0..n * d).map(|_| self.next_f64() * 20.0 - 10.0).collect();
            Array2::from_shape_vec((n, d), data).expect("valid shape")
        }
    }

    fn row_slice(mat: &Array2<f64>, i: usize) -> &[f64] {
        let d = mat.ncols();
        &mat.as_slice().expect("contiguous")[i * d..(i + 1) * d]
    }

    fn brute_knn<M: Metric>(
        refs: &Array2<f64>,
        queries: &Array2<f64>,
        k: usize,
        metric: &M,
    ) -> KnnResult {
        let n = refs.nrows();
        let m = queries.nrows();
        let k_eff = k.min(n);
        let mut indices = Vec::with_capacity(m * k_eff);
        let mut distances = Vec::with_capacity(m * k_eff);
        for qi in 0..m {
            let q_slice = row_slice(queries, qi);
            let mut pairs: Vec<(f64, PointId)> = (0..n)
                .map(|ri| (metric.distance(q_slice, row_slice(refs, ri)), ri as PointId))
                .collect();
            pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            for &(dist, id) in pairs.iter().take(k_eff) {
                indices.push(id);
                distances.push(dist);
            }
        }
        KnnResult {
            num_queries: m,
            k: k_eff,
            indices,
            distances,
        }
    }

    fn brute_radius<M: Metric>(
        refs: &Array2<f64>,
        queries: &Array2<f64>,
        radius: f64,
        metric: &M,
    ) -> CsrGraph {
        let n = refs.nrows();
        let m = queries.nrows();
        let mut indptr = Vec::with_capacity(m + 1);
        indptr.push(0);
        let mut indices = Vec::new();
        let mut data = Vec::new();
        for qi in 0..m {
            let q_slice = row_slice(queries, qi);
            let mut hits: Vec<(f64, PointId)> = (0..n)
                .filter_map(|ri| {
                    let d = metric.distance(q_slice, row_slice(refs, ri));
                    (d <= radius).then_some((d, ri as PointId))
                })
                .collect();
            hits.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            for (d, id) in hits {
                indices.push(id);
                data.push(d);
            }
            indptr.push(indices.len());
        }
        CsrGraph {
            indptr,
            indices,
            data,
        }
    }

    #[test]
    fn metric_axioms_and_aabb_bounds_soundness() {
        let mut rng = Rng(0xDEAD_BEEF_CAFE_BABEu64);
        let pts = rng.uniform_matrix(30, 4);
        let lp_metrics = [
            LpMetric::Euclidean,
            LpMetric::Manhattan,
            LpMetric::Chebyshev,
            LpMetric::Minkowski(Minkowski::new(3.0).expect("valid p")),
        ];

        for metric in lp_metrics {
            let mut box_a = Aabb::empty(4);
            let mut box_b = Aabb::empty(4);
            for i in 0..15 {
                box_a.include_point(row_slice(&pts, i));
            }
            for i in 15..30 {
                box_b.include_point(row_slice(&pts, i));
            }
            let min_ab = metric.min_dist_aabb_aabb(box_a.as_view(), box_b.as_view());
            let max_ab = metric.max_dist_aabb_aabb(box_a.as_view(), box_b.as_view());
            assert!(min_ab <= max_ab + 1e-12);

            for i in 0..15 {
                let x = row_slice(&pts, i);
                assert!(box_a.as_view().contains(x));
                let min_xb = metric.min_dist_point_aabb(x, box_b.as_view());
                let max_xb = metric.max_dist_point_aabb(x, box_b.as_view());
                for j in 15..30 {
                    let y = row_slice(&pts, j);
                    let d = metric.distance(x, y);
                    assert!(d + 1e-12 >= min_ab && d <= max_ab + 1e-12);
                    assert!(d + 1e-12 >= min_xb && d <= max_xb + 1e-12);
                    assert!((d - metric.distance(y, x)).abs() <= 1e-12);
                }
            }
        }

        // Verify Angular triangle inequality and Precomputed/MutualReachability basics.
        for i in 0..10 {
            let a = row_slice(&pts, i);
            let b = row_slice(&pts, i + 1);
            let c = row_slice(&pts, i + 2);
            assert!(
                Angular.distance(a, c) <= Angular.distance(a, b) + Angular.distance(b, c) + 1e-12
            );
        }
        assert_eq!(Angular.distance(&[0.0, 0.0], &[0.0, 0.0]), 0.0);

        let pre = Precomputed::from_condensed(3, vec![1.0, 2.5, 1.5]).expect("valid");
        assert_eq!(pre.distance_ids(0, 2), 2.5);
        assert_eq!(pre.distance_ids(2, 0), 2.5);
        assert_eq!(pre.distance_ids(1, 1), 0.0);

        let mr = MutualReachability::new(Euclidean, vec![0.5, 2.0, 1.0]).expect("valid");
        assert_eq!(mr.combine(0, 1, 1.2), 2.0);
        assert_eq!(mr.combine(0, 2, 3.0), 3.0);
        assert_eq!(mr.combine(1, 1, 0.0), 0.0);
    }

    #[test]
    fn disjoint_set_invariants() {
        let mut dsu = DisjointSet::new(6);
        assert_eq!(dsu.num_components(), 6);
        assert!(dsu.union(0, 1));
        assert!(dsu.union(1, 2));
        assert!(!dsu.union(0, 2));
        assert_eq!(dsu.num_components(), 4);
        assert!(dsu.connected(0, 2));
        assert_eq!(dsu.component_size(2), 3);
        dsu.reset();
        assert_eq!(dsu.num_components(), 6);
        assert!(!dsu.connected(0, 2));
    }

    #[test]
    fn kdtree_matches_brute_force_across_metrics_dims_and_splits() {
        let mut rng = Rng(0x1234_5678_9ABC_DEF0u64);
        let metrics = [
            LpMetric::Euclidean,
            LpMetric::Manhattan,
            LpMetric::Chebyshev,
            LpMetric::Minkowski(Minkowski::new(3.0).expect("valid p")),
        ];
        let splits = [SplitRule::SlidingMidpoint, SplitRule::Median];

        for &dim in &[1usize, 2, 3, 8] {
            let refs = rng.uniform_matrix(120, dim);
            let queries = rng.uniform_matrix(35, dim);
            for metric in metrics {
                let expected_knn = brute_knn(&refs, &queries, 7, &metric);
                let radius = if dim == 1 { 2.5 } else { 7.5 };
                let expected_rad = brute_radius(&refs, &queries, radius, &metric);

                for split in splits {
                    for &leaf_size in &[1usize, 8, 32] {
                        let tree = KdTree::build(refs.view(), metric, leaf_size, split)
                            .expect("tree build");
                        let got_knn = tree.query_knn(queries.view(), 7).expect("knn");
                        assert_eq!(got_knn.k, expected_knn.k);
                        for (g, e) in got_knn.distances.iter().zip(expected_knn.distances.iter()) {
                            assert!((g - e).abs() <= 1e-11, "knn dist mismatch: {g} vs {e}");
                        }
                        assert_eq!(got_knn.indices, expected_knn.indices);

                        let got_rad = tree.query_radius(queries.view(), radius).expect("radius");
                        assert_eq!(got_rad.indptr, expected_rad.indptr);
                        assert_eq!(got_rad.indices, expected_rad.indices);
                        for (g, e) in got_rad.data.iter().zip(expected_rad.data.iter()) {
                            assert!((g - e).abs() <= 1e-11, "radius dist mismatch: {g} vs {e}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn kdtree_handles_degenerate_and_boundary_inputs() {
        let queries = Array2::from_shape_vec((2, 2), vec![0.0, 0.0, 5.0, 5.0]).expect("shape");

        // Empty dataset (n = 0).
        let empty = Array2::<f64>::zeros((0, 2));
        let empty_tree = KdTree::build(
            empty.view(),
            LpMetric::Euclidean,
            8,
            SplitRule::SlidingMidpoint,
        )
        .expect("empty build");
        assert_eq!(empty_tree.root(), NULL_NODE);
        assert_eq!(empty_tree.query_knn(queries.view(), 3).expect("knn").k, 0);
        assert_eq!(
            empty_tree
                .query_radius(queries.view(), 1.0)
                .expect("radius")
                .nnz(),
            0
        );

        // Singleton (n = 1) with k > n.
        let single = Array2::from_shape_vec((1, 2), vec![1.0, 2.0]).expect("shape");
        let single_tree =
            KdTree::build(single.view(), LpMetric::Euclidean, 4, SplitRule::Median).expect("build");
        let knn = single_tree.query_knn(queries.view(), 5).expect("knn");
        assert_eq!(knn.k, 1);
        assert_eq!(knn.indices, vec![0, 0]);

        // All identical points (n = 25) and r = 0 / r = inf.
        let dup = Array2::from_elem((25, 2), 3.0);
        let dup_tree = KdTree::build(
            dup.view(),
            LpMetric::Euclidean,
            4,
            SplitRule::SlidingMidpoint,
        )
        .expect("dup build");
        assert_eq!(dup_tree.num_nodes(), 1);
        let q_dup = Array2::from_shape_vec((1, 2), vec![3.0, 3.0]).expect("shape");
        let rad0 = dup_tree.query_radius(q_dup.view(), 0.0).expect("r=0");
        assert_eq!(rad0.nnz(), 25);
        let rad_inf = dup_tree
            .query_radius(queries.view(), f64::INFINITY)
            .expect("r=inf");
        assert_eq!(rad_inf.nnz(), 50);

        // Collinear points along a diagonal line.
        let mut col_data = Vec::with_capacity(40);
        for i in 0..20 {
            col_data.push(i as f64);
            col_data.push(2.0 * i as f64);
        }
        let col = Array2::from_shape_vec((20, 2), col_data).expect("shape");
        let col_tree = KdTree::build(
            col.view(),
            LpMetric::Euclidean,
            3,
            SplitRule::SlidingMidpoint,
        )
        .expect("collinear");
        let expected = brute_knn(&col, &queries, 4, &LpMetric::Euclidean);
        let got = col_tree.query_knn(queries.view(), 4).expect("knn");
        assert_eq!(got.indices, expected.indices);
    }

    fn brute_kruskal<M: Metric>(
        pts: &Array2<f64>,
        metric: &M,
        core_distances: Option<&[f64]>,
    ) -> (Vec<[PointId; 2]>, Vec<f64>) {
        let n = pts.nrows();
        let mut all_edges = Vec::with_capacity(n * n.saturating_sub(1) / 2);
        for i in 0..n {
            let pi = row_slice(pts, i);
            for j in (i + 1)..n {
                let mut d = metric.distance(pi, row_slice(pts, j));
                if let Some(cores) = core_distances {
                    d = d.max(cores[i]).max(cores[j]);
                }
                all_edges.push((d, i as PointId, j as PointId));
            }
        }
        all_edges.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        let mut dsu = DisjointSet::new(n);
        let mut edges = Vec::with_capacity(n.saturating_sub(1));
        let mut weights = Vec::with_capacity(n.saturating_sub(1));
        for (w, u, v) in all_edges {
            if dsu.union(u, v) {
                edges.push([u, v]);
                weights.push(w);
            }
        }
        (edges, weights)
    }

    #[test]
    fn dual_tree_knn_and_radius_match_oracle_and_prune() {
        let mut rng = Rng(0xABCD_EF01_2345_6789u64);
        let refs = rng.uniform_matrix(120, 3);
        let queries = rng.uniform_matrix(60, 3);
        let r_tree = KdTree::build(
            refs.view(),
            LpMetric::Euclidean,
            8,
            SplitRule::SlidingMidpoint,
        )
        .expect("r_tree");
        let q_tree = KdTree::build(
            queries.view(),
            LpMetric::Euclidean,
            8,
            SplitRule::SlidingMidpoint,
        )
        .expect("q_tree");

        let expected_knn = brute_knn(&refs, &queries, 5, &LpMetric::Euclidean);
        let expected_rad = brute_radius(&refs, &queries, 4.5, &LpMetric::Euclidean);

        let unpruned_cfg = TraversalConfig {
            order: TraversalOrder::DepthFirst,
            pruning: false,
            ..TraversalConfig::default()
        };
        let (unpruned_knn, unpruned_knn_stats) =
            dual_tree_knn(&q_tree, &r_tree, 5, unpruned_cfg).expect("unpruned knn");
        let (unpruned_rad, unpruned_rad_stats) =
            dual_tree_radius(&q_tree, &r_tree, 4.5, unpruned_cfg).expect("unpruned rad");
        assert_eq!(unpruned_knn.indices, expected_knn.indices);
        assert_eq!(unpruned_rad.indices, expected_rad.indices);

        for order in [
            TraversalOrder::DepthFirst,
            TraversalOrder::BestFirst,
            TraversalOrder::BreadthFirst,
        ] {
            let cfg = TraversalConfig {
                order,
                pruning: true,
                ..TraversalConfig::default()
            };
            let (got_knn, knn_stats) = dual_tree_knn(&q_tree, &r_tree, 5, cfg).expect("dual knn");
            assert_eq!(got_knn.indices, expected_knn.indices);
            for (g, e) in got_knn.distances.iter().zip(expected_knn.distances.iter()) {
                assert!((g - e).abs() <= 1e-11);
            }
            assert!(knn_stats.base_cases < unpruned_knn_stats.base_cases);

            let (got_rad, rad_stats) =
                dual_tree_radius(&q_tree, &r_tree, 4.5, cfg).expect("dual rad");
            assert_eq!(got_rad.indptr, expected_rad.indptr);
            assert_eq!(got_rad.indices, expected_rad.indices);
            assert!(rad_stats.base_cases < unpruned_rad_stats.base_cases);
        }

        // Monochromatic exclude_self = true check.
        let mono_cfg = TraversalConfig {
            order: TraversalOrder::BestFirst,
            exclude_self: true,
            ..TraversalConfig::default()
        };
        let (mono_knn, _) = dual_tree_knn(&r_tree, &r_tree, 3, mono_cfg).expect("mono knn");
        assert_eq!(mono_knn.k, 3);
        for i in 0..refs.nrows() {
            let row = &mono_knn.indices[i * 3..(i + 1) * 3];
            assert!(!row.contains(&(i as PointId)));
        }
    }

    #[test]
    fn dual_tree_boruvka_emst_and_mutual_reachability_match_kruskal() {
        let mut rng = Rng(0x0F1E_2D3C_4B5A_6978u64);
        // Build 3 well-separated clusters so pruning is substantial.
        let mut data = Vec::with_capacity(150 * 2);
        for c in 0..3 {
            let ox = (c as f64) * 30.0;
            for _ in 0..50 {
                data.push(ox + rng.next_f64() * 2.0);
                data.push(rng.next_f64() * 2.0);
            }
        }
        let pts = Array2::from_shape_vec((150, 2), data).expect("shape");

        for metric in [
            LpMetric::Euclidean,
            LpMetric::Manhattan,
            LpMetric::Chebyshev,
        ] {
            let tree =
                KdTree::build(pts.view(), metric, 8, SplitRule::SlidingMidpoint).expect("build");
            let (_, oracle_w) = brute_kruskal(&pts, &metric, None);
            let oracle_total: f64 = oracle_w.iter().sum();

            let unpruned = dual_tree_mst(
                &tree,
                TraversalConfig {
                    pruning: false,
                    ..TraversalConfig::default()
                },
            )
            .expect("unpruned emst");
            let pruned = dual_tree_mst(&tree, TraversalConfig::default()).expect("pruned emst");

            assert_eq!(pruned.edges.len(), pts.nrows() - 1);
            assert!((pruned.total_weight() - oracle_total).abs() <= 1e-10);
            assert!((unpruned.total_weight() - oracle_total).abs() <= 1e-10);
            assert!(pruned.stats.base_cases < unpruned.stats.base_cases);

            // Verify single connected acyclic spanning tree.
            let mut dsu = DisjointSet::new(pts.nrows());
            for &[u, v] in &pruned.edges {
                assert!(dsu.union(u, v), "EMST contains a cycle");
            }
            assert_eq!(dsu.num_components(), 1);
        }

        // Verify Mutual-Reachability EMST against explicit Kruskal oracle.
        let tree = KdTree::build(
            pts.view(),
            LpMetric::Euclidean,
            8,
            SplitRule::SlidingMidpoint,
        )
        .expect("build");
        let (knn5, _) = dual_tree_knn(
            &tree,
            &tree,
            5,
            TraversalConfig {
                exclude_self: false,
                ..TraversalConfig::default()
            },
        )
        .expect("core knn");
        let cores: Vec<f64> = (0..pts.nrows())
            .map(|i| knn5.distances[i * 5 + 4])
            .collect();
        let (_, oracle_mr_w) = brute_kruskal(&pts, &LpMetric::Euclidean, Some(&cores));
        let oracle_mr_total: f64 = oracle_mr_w.iter().sum();
        let mr_emst = dual_tree_mutual_reachability_mst(&tree, &cores, TraversalConfig::default())
            .expect("mr emst");
        assert_eq!(mr_emst.edges.len(), pts.nrows() - 1);
        assert!((mr_emst.total_weight() - oracle_mr_total).abs() <= 1e-10);
    }

    #[test]
    fn covertree_invariants_queries_and_emst_across_metrics() {
        let mut rng = Rng(0x55AA_33CC_11EE_7799u64);
        let refs = rng.uniform_matrix(100, 4);
        let queries = rng.uniform_matrix(25, 4);

        let coord_metrics = [
            CoverMetric::Euclidean,
            CoverMetric::Manhattan,
            CoverMetric::Chebyshev,
            CoverMetric::Minkowski(Minkowski::new(3.0).expect("p")),
            CoverMetric::Cosine,
        ];

        for &base in &[1.3_f64, 2.0_f64] {
            for metric in &coord_metrics {
                let tree = CoverTree::build(refs.view(), metric.clone(), base).expect("build");
                tree.verify_invariants().expect("invariants");

                // Verify single-tree kNN & radius against exact metric distances.
                let got_knn = tree.query_knn(queries.view(), 5).expect("knn");
                let radius = if matches!(metric, CoverMetric::Cosine) {
                    1.0
                } else {
                    8.0
                };
                let got_rad = tree.query_radius(queries.view(), radius).expect("radius");
                for qi in 0..queries.nrows() {
                    let q = row_slice(&queries, qi);
                    let mut pairs: Vec<(f64, PointId)> = (0..refs.nrows())
                        .map(|ri| (tree.distance_to_point(ri as PointId, q), ri as PointId))
                        .collect();
                    pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                    for j in 0..5 {
                        assert!(
                            (got_knn.distances[qi * 5 + j] - pairs[j].0).abs() <= 1e-10,
                            "covertree knn mismatch"
                        );
                    }
                    let exp_hits: Vec<PointId> = pairs
                        .iter()
                        .filter(|&&(d, _)| d <= radius)
                        .map(|&(_, id)| id)
                        .collect();
                    let row_slice_ids =
                        &got_rad.indices[got_rad.indptr[qi]..got_rad.indptr[qi + 1]];
                    assert_eq!(row_slice_ids, exp_hits.as_slice());
                }

                // Verify dual-tree EMST on CoverTree matches Kruskal oracle.
                let ct_emst = dual_tree_mst(&tree, TraversalConfig::default()).expect("ct emst");
                let mut all_edges = Vec::new();
                for i in 0..refs.nrows() {
                    for j in (i + 1)..refs.nrows() {
                        all_edges.push((
                            tree.distance_ids(i as PointId, j as PointId),
                            i as PointId,
                            j as PointId,
                        ));
                    }
                }
                all_edges.sort_by(|a, b| a.0.total_cmp(&b.0));
                let mut dsu = DisjointSet::new(refs.nrows());
                let mut oracle_w = 0.0_f64;
                for (w, u, v) in all_edges {
                    if dsu.union(u, v) {
                        oracle_w += w;
                    }
                }
                assert_eq!(ct_emst.edges.len(), refs.nrows() - 1);
                assert!((ct_emst.total_weight() - oracle_w).abs() <= 1e-9);
            }
        }

        // Precomputed metric space + dual-tree kNN, radius, and EMST.
        let n_pre = 45usize;
        let pts_pre = rng.uniform_matrix(n_pre, 3);
        let mut sq = vec![0.0_f64; n_pre * n_pre];
        for i in 0..n_pre {
            for j in 0..n_pre {
                sq[i * n_pre + j] =
                    Euclidean.distance(row_slice(&pts_pre, i), row_slice(&pts_pre, j));
            }
        }
        let pre = Precomputed::from_square(n_pre, &sq).expect("pre");
        let pre_tree = CoverTree::from_precomputed(pre, 1.3).expect("pre tree");
        pre_tree.verify_invariants().expect("pre invariants");
        let (pre_knn, _) = dual_tree_knn(
            &pre_tree,
            &pre_tree,
            4,
            TraversalConfig {
                exclude_self: true,
                ..TraversalConfig::default()
            },
        )
        .expect("pre dual knn");
        assert_eq!(pre_knn.k, 4);
        let pre_emst = dual_tree_mst(&pre_tree, TraversalConfig::default()).expect("pre emst");
        let (_, kruskal_w) = brute_kruskal(&pts_pre, &Euclidean, None);
        assert!((pre_emst.total_weight() - kruskal_w.iter().sum::<f64>()).abs() <= 1e-9);
    }

    #[test]
    fn covertree_dynamic_insert_remove_and_degeneracies() {
        let mut rng = Rng(0x9988_7766_5544_3322u64);
        let init = rng.uniform_matrix(30, 3);
        let mut tree = CoverTree::build(init.view(), CoverMetric::Euclidean, 1.3).expect("build");
        let mut live: Vec<Vec<f64>> = (0..30).map(|i| row_slice(&init, i).to_vec()).collect();

        // Insert 20 dynamic points including an exact duplicate and a far outlier.
        for step in 0..20 {
            let pt = if step == 5 {
                live[0].clone()
            } else if step == 10 {
                vec![500.0, -500.0, 250.0]
            } else {
                vec![
                    rng.next_f64() * 20.0 - 10.0,
                    rng.next_f64() * 20.0 - 10.0,
                    rng.next_f64() * 20.0 - 10.0,
                ]
            };
            let row = Array2::from_shape_vec((1, 3), pt.clone()).expect("row");
            let assigned = tree.insert(row.view()).expect("insert")[0];
            assert_eq!(assigned as usize, live.len());
            live.push(pt);
            tree.verify_invariants().expect("invariants after insert");
        }

        // Remove 15 points (including root index 0, duplicates, and interior nodes).
        for &rm_idx in &[0usize, 4, 0, 12, 7, 25, 1, 9, 3, 18, 0, 5, 2, 11, 6] {
            tree.remove(&[rm_idx as PointId]).expect("remove");
            live.remove(rm_idx);
            assert_eq!(tree.num_points(), live.len());
            tree.verify_invariants().expect("invariants after remove");
        }

        // Verify exact kNN on remaining dynamic points against brute force.
        let flat: Vec<f64> = live.iter().flatten().copied().collect();
        let live_arr = Array2::from_shape_vec((live.len(), 3), flat).expect("shape");
        let queries = rng.uniform_matrix(15, 3);
        let exp = brute_knn(&live_arr, &queries, 5, &Euclidean);
        let got = tree.query_knn(queries.view(), 5).expect("knn");
        assert_eq!(got.indices, exp.indices);
        for (g, e) in got.distances.iter().zip(exp.distances.iter()) {
            assert!((g - e).abs() <= 1e-11);
        }

        // Degenerate empty, singleton, and all-identical trees.
        let empty = Array2::<f64>::zeros((0, 2));
        let empty_ct = CoverTree::build(empty.view(), CoverMetric::Euclidean, 1.3).expect("empty");
        assert_eq!(empty_ct.root(), NULL_NODE);
        let dup = Array2::from_elem((18, 2), 4.2);
        let dup_ct = CoverTree::build(dup.view(), CoverMetric::Euclidean, 1.3).expect("dup");
        dup_ct.verify_invariants().expect("dup invariants");
        assert_eq!(dup_ct.num_logical_nodes(), 1);
    }

    #[test]
    fn prim_reference_matches_dual_tree_boruvka() {
        let mut rng = Rng(0x1357_2468_ACE0_BDF1u64);
        let pts = rng.uniform_matrix(90, 3);
        let tree = KdTree::build(
            pts.view(),
            LpMetric::Euclidean,
            8,
            SplitRule::SlidingMidpoint,
        )
        .expect("build");
        let dt = dual_tree_mst(&tree, TraversalConfig::default()).expect("dt emst");
        let prim_on_demand = prim_mst_coords(pts.view(), &Euclidean).expect("prim coords");

        let n = pts.nrows();
        let mut sq = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..n {
                sq[i * n + j] = Euclidean.distance(row_slice(&pts, i), row_slice(&pts, j));
            }
        }
        let pre = Precomputed::from_square(n, &sq).expect("pre");
        let prim_pre = prim_mst_precomputed(&pre);

        assert_eq!(prim_on_demand.edges.len(), n - 1);
        assert_eq!(prim_pre.edges.len(), n - 1);
        assert!((prim_on_demand.total_weight() - dt.total_weight()).abs() <= 1e-10);
        assert!((prim_pre.total_weight() - dt.total_weight()).abs() <= 1e-10);
    }

    #[test]
    fn quadtree_spatial_queries_and_emst_match_oracles() {
        let mut rng = Rng(0x2468_1357_9BDF_0246u64);
        let refs = rng.uniform_matrix(120, 2);
        let queries = rng.uniform_matrix(30, 2);
        let tree = QuadTree::build(refs.view(), None, 8, 24).expect("quad build");

        // Exact k-NN and radius queries.
        let exp_knn = brute_knn(&refs, &queries, 6, &Euclidean);
        let got_knn = tree.query_knn(queries.view(), 6).expect("knn");
        assert_eq!(got_knn.indices, exp_knn.indices);
        for (g, e) in got_knn.distances.iter().zip(exp_knn.distances.iter()) {
            assert!((g - e).abs() <= 1e-11);
        }

        let exp_rad = brute_radius(&refs, &queries, 4.0, &Euclidean);
        let got_rad = tree.query_radius(queries.view(), 4.0).expect("radius");
        assert_eq!(got_rad.indptr, exp_rad.indptr);
        assert_eq!(got_rad.indices, exp_rad.indices);

        // Exact box query.
        let (bmin, bmax) = ([-3.5, -2.0], [4.0, 5.5]);
        let got_box = tree.query_box(bmin, bmax).expect("box");
        let exp_box: Vec<PointId> = (0..refs.nrows())
            .filter(|&i| {
                let p = row_slice(&refs, i);
                p[0] >= bmin[0] && p[0] <= bmax[0] && p[1] >= bmin[1] && p[1] <= bmax[1]
            })
            .map(|i| i as PointId)
            .collect();
        assert_eq!(got_box, exp_box);

        // Dual-tree EMST on QuadTree matches Prim oracle.
        let qt_emst = dual_tree_mst(&tree, TraversalConfig::default()).expect("qt emst");
        let prim = prim_mst_coords(refs.view(), &Euclidean).expect("prim");
        assert!((qt_emst.total_weight() - prim.total_weight()).abs() <= 1e-10);

        // Degenerates: empty, singleton, and coincident points capped by max_depth.
        let empty = Array2::<f64>::zeros((0, 2));
        let empty_qt = QuadTree::build(empty.view(), None, 4, 16).expect("empty");
        assert_eq!(empty_qt.root(), NULL_NODE);
        let dup = Array2::from_elem((20, 2), 2.5);
        let dup_qt = QuadTree::build(dup.view(), None, 2, 8).expect("dup");
        assert_eq!(dup_qt.num_nodes(), 1);
    }

    #[test]
    fn barnes_hut_generic_summaries_converge_and_order2_beats_order0() {
        let mut rng = Rng(0x7777_8888_9999_AAAAu64);
        let n = 140usize;
        let pts = rng.uniform_matrix(n, 2);
        let weights: Vec<f64> = (0..n).map(|_| 0.5 + rng.next_f64() * 2.0).collect();
        let tree = QuadTree::build(pts.view(), Some(&weights), 4, 24).expect("build");
        let targets: Vec<[f64; 2]> = (0..n)
            .map(|i| {
                let r = row_slice(&pts, i);
                [r[0], r[1]]
            })
            .collect();
        let self_ids: Vec<PointId> = (0..n as PointId).collect();

        fn rel_l2_vec(approx: &[[f64; 2]], exact: &[[f64; 2]]) -> f64 {
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for (a, e) in approx.iter().zip(exact.iter()) {
                num += (a[0] - e[0]).powi(2) + (a[1] - e[1]).powi(2);
                den += e[0] * e[0] + e[1] * e[1];
            }
            (num / den).sqrt()
        }

        fn rel_l2_scalar(approx: &[f64], exact: &[f64]) -> f64 {
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for (&a, &e) in approx.iter().zip(exact.iter()) {
                num += (a - e).powi(2);
                den += e * e;
            }
            (num / den).sqrt()
        }

        // 1. InverseSquareKernel: exact at theta=0, monotonic convergence, order-2 < order-0 error.
        let k_inv2 = InverseSquareKernel::new(0.25);
        let exact_inv2 = evaluate_direct::<CentroidSummary, _>(
            &tree,
            &weights,
            &targets,
            &k_inv2,
            Some(&self_ids),
        )
        .expect("direct");
        let mut prev_err = f64::INFINITY;
        for &theta in &[0.9, 0.5, 0.25, 0.0] {
            let (ord0, _) = evaluate_barnes_hut::<CentroidSummary, _>(
                &tree,
                &weights,
                &targets,
                &k_inv2,
                theta,
                Some(&self_ids),
            )
            .expect("order0");
            let err = rel_l2_vec(&ord0, &exact_inv2);
            assert!(
                err <= prev_err + 1e-12,
                "non-monotonic error at theta={theta}: {err} > {prev_err}"
            );
            prev_err = err;
            if theta == 0.0 {
                assert!(err <= 1e-12);
            }
        }
        let (ord0_05, stats_05) = evaluate_barnes_hut::<CentroidSummary, _>(
            &tree,
            &weights,
            &targets,
            &k_inv2,
            0.5,
            Some(&self_ids),
        )
        .expect("order0 0.5");
        let (ord2_05, _) = evaluate_barnes_hut::<QuadraticSummary, _>(
            &tree,
            &weights,
            &targets,
            &k_inv2,
            0.5,
            Some(&self_ids),
        )
        .expect("order2 0.5");
        assert!(stats_05.far_field_evals > 0);
        assert!(rel_l2_vec(&ord2_05, &exact_inv2) < rel_l2_vec(&ord0_05, &exact_inv2));

        // 2. InverseDistanceKernel, CauchyKernel, GaussianKernel, LogarithmicKernel: order-2 < order-0.
        let k_inv1 = InverseDistanceKernel::new(0.25);
        let exact_inv1 = evaluate_direct::<CentroidSummary, _>(
            &tree,
            &weights,
            &targets,
            &k_inv1,
            Some(&self_ids),
        )
        .expect("direct");
        let (m1, _) = evaluate_barnes_hut::<CentroidSummary, _>(
            &tree,
            &weights,
            &targets,
            &k_inv1,
            0.5,
            Some(&self_ids),
        )
        .expect("m");
        let (q1, _) = evaluate_barnes_hut::<QuadraticSummary, _>(
            &tree,
            &weights,
            &targets,
            &k_inv1,
            0.5,
            Some(&self_ids),
        )
        .expect("q");
        assert!(rel_l2_vec(&q1, &exact_inv1) < rel_l2_vec(&m1, &exact_inv1));

        let k_cauchy = CauchyKernel::new(1.5);
        let exact_cauchy = evaluate_direct::<CentroidSummary, _>(
            &tree,
            &weights,
            &targets,
            &k_cauchy,
            Some(&self_ids),
        )
        .expect("direct");
        let (mc, _) = evaluate_barnes_hut::<CentroidSummary, _>(
            &tree,
            &weights,
            &targets,
            &k_cauchy,
            0.5,
            Some(&self_ids),
        )
        .expect("m");
        let (qc, _) = evaluate_barnes_hut::<QuadraticSummary, _>(
            &tree,
            &weights,
            &targets,
            &k_cauchy,
            0.5,
            Some(&self_ids),
        )
        .expect("q");
        assert!(rel_l2_vec(&qc, &exact_cauchy) < rel_l2_vec(&mc, &exact_cauchy));

        let k_gauss = GaussianKernel::new(3.0);
        let exact_gauss =
            evaluate_direct::<CentroidSummary, _>(&tree, &weights, &targets, &k_gauss, None)
                .expect("direct");
        let (mg, _) = evaluate_barnes_hut::<CentroidSummary, _>(
            &tree, &weights, &targets, &k_gauss, 0.4, None,
        )
        .expect("m");
        let (qg, _) = evaluate_barnes_hut::<QuadraticSummary, _>(
            &tree, &weights, &targets, &k_gauss, 0.4, None,
        )
        .expect("q");
        assert!(rel_l2_scalar(&qg, &exact_gauss) < rel_l2_scalar(&mg, &exact_gauss));

        let k_log = LogarithmicKernel::new(0.25);
        let exact_log = evaluate_direct::<CentroidSummary, _>(
            &tree,
            &weights,
            &targets,
            &k_log,
            Some(&self_ids),
        )
        .expect("direct");
        let (ml, _) = evaluate_barnes_hut::<CentroidSummary, _>(
            &tree,
            &weights,
            &targets,
            &k_log,
            0.5,
            Some(&self_ids),
        )
        .expect("m");
        let (ql, _) = evaluate_barnes_hut::<QuadraticSummary, _>(
            &tree,
            &weights,
            &targets,
            &k_log,
            0.5,
            Some(&self_ids),
        )
        .expect("q");
        assert!(rel_l2_scalar(&ql, &exact_log) < rel_l2_scalar(&ml, &exact_log));

        let k_lap = LaplaceKernel::new(3.0);
        let exact_lap =
            evaluate_direct::<CentroidSummary, _>(&tree, &weights, &targets, &k_lap, None)
                .expect("direct");
        let (mlap, _) =
            evaluate_barnes_hut::<CentroidSummary, _>(&tree, &weights, &targets, &k_lap, 0.4, None)
                .expect("m");
        let (qlap, _) = evaluate_barnes_hut::<QuadraticSummary, _>(
            &tree, &weights, &targets, &k_lap, 0.4, None,
        )
        .expect("q");
        assert!(rel_l2_scalar(&qlap, &exact_lap) < rel_l2_scalar(&mlap, &exact_lap));

        let k_sc = ScalarCauchyKernel::new(2.5);
        let exact_sc =
            evaluate_direct::<CentroidSummary, _>(&tree, &weights, &targets, &k_sc, None)
                .expect("direct");
        let (msc, _) =
            evaluate_barnes_hut::<CentroidSummary, _>(&tree, &weights, &targets, &k_sc, 0.4, None)
                .expect("m");
        let (qsc, _) =
            evaluate_barnes_hut::<QuadraticSummary, _>(&tree, &weights, &targets, &k_sc, 0.4, None)
                .expect("q");
        assert!(rel_l2_scalar(&qsc, &exact_sc) < rel_l2_scalar(&msc, &exact_sc));

        let k_m32 = Matern32Kernel::new(3.0);
        let exact_m32 =
            evaluate_direct::<CentroidSummary, _>(&tree, &weights, &targets, &k_m32, None)
                .expect("direct");
        let (mm32, _) =
            evaluate_barnes_hut::<CentroidSummary, _>(&tree, &weights, &targets, &k_m32, 0.4, None)
                .expect("m");
        let (qm32, _) = evaluate_barnes_hut::<QuadraticSummary, _>(
            &tree, &weights, &targets, &k_m32, 0.4, None,
        )
        .expect("q");
        assert!(rel_l2_scalar(&qm32, &exact_m32) < rel_l2_scalar(&mm32, &exact_m32));
    }

    #[test]
    fn segment_tree_lazy_updates_and_interval_tree_match_naive_oracles() {
        let mut rng = Rng(0xA1B2_C3D4_E5F6_0718u64);
        let ops = [
            SegmentOp::Sum,
            SegmentOp::Min,
            SegmentOp::Max,
            SegmentOp::ArgMin,
            SegmentOp::ArgMax,
        ];

        for &n in &[1usize, 7, 16, 37] {
            let init: Vec<f64> = (0..n).map(|_| rng.next_f64() * 20.0 - 10.0).collect();
            for op in ops {
                let mut arr = init.clone();
                let mut seg = SegmentTree::build(&arr, op).expect("build");

                // Execute 120 interleaved point updates, range_add, range_assign, and range queries.
                for step in 0..120 {
                    let a = (rng.next_u64() as usize) % n;
                    let b = (rng.next_u64() as usize) % n;
                    let (l, r) = (a.min(b), a.max(b) + 1);
                    match step % 4 {
                        0 => {
                            let val = (rng.next_f64() * 10.0 - 5.0).round();
                            arr[a] = val;
                            seg.update_point(a, val).expect("update_point");
                        }
                        1 => {
                            let delta = (rng.next_f64() * 6.0 - 3.0).round();
                            for v in &mut arr[l..r] {
                                *v += delta;
                            }
                            seg.range_add(l, r, delta).expect("range_add");
                        }
                        2 => {
                            let val = (rng.next_f64() * 10.0 - 5.0).round();
                            for v in &mut arr[l..r] {
                                *v = val;
                            }
                            seg.range_assign(l, r, val).expect("range_assign");
                        }
                        _ => {
                            let got = seg.query(l, r).expect("query");
                            let slice = &arr[l..r];
                            match op {
                                SegmentOp::Sum => {
                                    let exp: f64 = slice.iter().sum();
                                    assert!((got.value - exp).abs() <= 1e-9);
                                    assert_eq!(got.index, None);
                                }
                                SegmentOp::Min => {
                                    let exp = slice.iter().copied().fold(f64::INFINITY, f64::min);
                                    assert!((got.value - exp).abs() <= 1e-9);
                                }
                                SegmentOp::Max => {
                                    let exp =
                                        slice.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                                    assert!((got.value - exp).abs() <= 1e-9);
                                }
                                SegmentOp::ArgMin => {
                                    let (ei, ev) = slice.iter().enumerate().fold(
                                        (0usize, f64::INFINITY),
                                        |(bi, bv), (i, &v)| {
                                            if v < bv { (i, v) } else { (bi, bv) }
                                        },
                                    );
                                    assert!((got.value - ev).abs() <= 1e-9);
                                    assert_eq!(got.index, Some((l + ei) as u32));
                                }
                                SegmentOp::ArgMax => {
                                    let (ei, ev) = slice.iter().enumerate().fold(
                                        (0usize, f64::NEG_INFINITY),
                                        |(bi, bv), (i, &v)| {
                                            if v > bv { (i, v) } else { (bi, bv) }
                                        },
                                    );
                                    assert!((got.value - ev).abs() <= 1e-9);
                                    assert_eq!(got.index, Some((l + ei) as u32));
                                }
                            }
                        }
                    }
                }
                let mat = seg.to_vec();
                for (g, e) in mat.iter().zip(arr.iter()) {
                    assert!((g - e).abs() <= 1e-9);
                }
            }
        }

        // Generic MonoidSegmentTree sanity check (XOR monoid).
        #[derive(Clone, Copy)]
        struct XorMonoid(u64);
        impl Monoid for XorMonoid {
            fn identity() -> Self {
                Self(0)
            }
            fn combine(&self, other: &Self) -> Self {
                Self(self.0 ^ other.0)
            }
        }
        let items: Vec<XorMonoid> = (1..=11).map(XorMonoid).collect();
        let mut mt = MonoidSegmentTree::build(&items);
        mt.update(3, XorMonoid(99)).expect("update");
        let exp_xor = (2..8).fold(0u64, |acc, i| {
            acc ^ if i == 3 { 99 } else { (i + 1) as u64 }
        });
        assert_eq!(mt.query(2, 8).expect("q").0, exp_xor);

        // IntervalTree stabbing, overlap, and 1D point membership vs. linear oracle.
        let mut intervals = Vec::new();
        for i in 0..40 {
            let a = (rng.next_f64() * 20.0 - 10.0).round();
            let b = if i % 7 == 0 {
                a // degenerate point interval [a, a]
            } else {
                a + (rng.next_f64() * 6.0).round()
            };
            intervals.push([a, b]);
        }
        let pts_1d: Vec<f64> = (0..80).map(|_| rng.next_f64() * 24.0 - 12.0).collect();
        let itree = IntervalTree::build(&intervals, Some(&pts_1d)).expect("itree");

        // Test stabbing at endpoints, midpoints, and outside bounds.
        let mut probes = vec![-15.0, 15.0];
        for &[a, b] in &intervals {
            probes.push(a);
            probes.push(b);
            probes.push(0.5 * (a + b));
        }
        for &x in &probes {
            let got = itree.stab(x);
            let exp: Vec<u32> = intervals
                .iter()
                .enumerate()
                .filter(|&(_, &[a, b])| a <= x && x <= b)
                .map(|(i, _)| i as u32)
                .collect();
            assert_eq!(got, exp, "stab mismatch at x={x}");
        }

        // Test overlap and 1D point range membership.
        for _ in 0..50 {
            let u = rng.next_f64() * 22.0 - 11.0;
            let v = rng.next_f64() * 22.0 - 11.0;
            let (lo, hi) = (u.min(v), u.max(v));
            let got_ov = itree.query_overlap(lo, hi).expect("overlap");
            let exp_ov: Vec<u32> = intervals
                .iter()
                .enumerate()
                .filter(|&(_, &[a, b])| a <= hi && b >= lo)
                .map(|(i, _)| i as u32)
                .collect();
            assert_eq!(got_ov, exp_ov, "overlap mismatch on [{lo}, {hi}]");

            let got_pts = itree.query_points(lo, hi).expect("pts");
            let exp_pts: Vec<u32> = pts_1d
                .iter()
                .enumerate()
                .filter(|&(_, &x)| x >= lo && x <= hi)
                .map(|(i, _)| i as u32)
                .collect();
            assert_eq!(got_pts, exp_pts);
        }
    }

    #[test]
    fn btree_order_statistics_invariants_and_sfc_spatial_index() {
        let mut rng = Rng(0xCAFE_BABE_1234_5678u64);

        for &order in &[4usize, 8, 16] {
            let n = 150usize;
            let init: Vec<(OrderedF64, u32)> = (0..n)
                .map(|i| (OrderedF64((rng.next_f64() * 100.0).round() / 2.0), i as u32))
                .collect();
            let mut bt = BTree::bulk_load(&init, order).expect("bulk_load");
            bt.verify_invariants().expect("bulk_load invariants");
            let mut oracle = init.clone();
            oracle.sort();
            assert_eq!(bt.entries(), oracle);

            // Dynamic inserts + deletes with invariant verification after every mutation.
            for step in 0..80 {
                let k = OrderedF64((rng.next_f64() * 100.0).round() / 2.0);
                let v = (n + step) as u32;
                bt.insert(&[(k, v)]);
                oracle.push((k, v));
                oracle.sort();
                bt.verify_invariants().expect("invariants after insert");
            }
            for _ in 0..90 {
                let pick = (rng.next_u64() as usize) % oracle.len();
                let (k, v) = oracle.remove(pick);
                assert!(bt.remove(&[(k, Some(v))])[0]);
                bt.verify_invariants().expect("invariants after remove");
            }
            assert_eq!(bt.entries(), oracle);

            // Verify rank, select, predecessor, successor, and range_scan against oracle.
            for (i, &(k, v)) in oracle.iter().enumerate() {
                assert_eq!(bt.select(i).expect("select"), (k, v));
                let exp_rank = oracle.partition_point(|&(ok, _)| ok < k);
                assert_eq!(bt.rank(k), exp_rank);
                // When key is unique, select(rank(k)).0 == k.
                assert_eq!(bt.select(bt.rank(k)).expect("bijection").0, k);
            }
            for probe in [-5.0, 0.0, 12.25, 25.0, 50.0, 99.5, 120.0] {
                let kp = OrderedF64(probe);
                let exp_pred = oracle.iter().copied().rfind(|&(ok, _)| ok < kp);
                let exp_succ = oracle.iter().copied().find(|&(ok, _)| ok > kp);
                assert_eq!(bt.predecessor(kp), exp_pred);
                assert_eq!(bt.successor(kp), exp_succ);
            }
            let lo = OrderedF64(15.0);
            let hi = OrderedF64(65.0);
            let exp_range: Vec<_> = oracle
                .iter()
                .copied()
                .filter(|&(ok, _)| ok >= lo && ok <= hi)
                .collect();
            assert_eq!(bt.range_scan(lo, hi).expect("range"), exp_range);
        }

        // Morton 2D/3D and Hilbert 2D exact bijections.
        for &(x, y) in &[(0u32, 0u32), (1, 0), (0, 1), (13, 29), (65535, 12345)] {
            assert_eq!(morton_decode_2d(morton_encode_2d(x, y)), (x, y));
            let h = hilbert_encode_2d(x, y, 16).expect("hilbert");
            assert_eq!(hilbert_decode_2d(h, 16).expect("decode"), (x, y));
        }
        for &(x, y, z) in &[(0u32, 0u32, 0u32), (7, 19, 31), (1024, 2048, 4095)] {
            assert_eq!(morton_decode_3d(morton_encode_3d(x, y, z)), (x, y, z));
        }

        // Dynamic SpatialBTree streaming insert/remove/query_box vs. brute-force oracle.
        let mut pts: Vec<Option<[f64; 2]>> = (0..60)
            .map(|_| Some([rng.next_f64() * 20.0 - 10.0, rng.next_f64() * 20.0 - 10.0]))
            .collect();
        let init_pts: Vec<[f64; 2]> = pts.iter().flatten().copied().collect();
        let mut sbt = SpatialBTree::build(&init_pts, None, 8).expect("sbt");
        for _ in 0..20 {
            let p = [rng.next_f64() * 20.0 - 10.0, rng.next_f64() * 20.0 - 10.0];
            let id = sbt.insert(&[p]).expect("insert")[0];
            assert_eq!(id as usize, pts.len());
            pts.push(Some(p));
        }
        for rm in [0u32, 5, 17, 42, 65] {
            assert!(sbt.remove(&[rm])[0]);
            pts[rm as usize] = None;
        }
        for _ in 0..25 {
            let x0 = rng.next_f64() * 20.0 - 10.0;
            let x1 = rng.next_f64() * 20.0 - 10.0;
            let y0 = rng.next_f64() * 20.0 - 10.0;
            let y1 = rng.next_f64() * 20.0 - 10.0;
            let lo = [x0.min(x1), y0.min(y1)];
            let hi = [x0.max(x1), y0.max(y1)];
            let (_, got) = sbt.query_box(&[lo], &[hi]).expect("box");
            let exp: Vec<u32> = pts
                .iter()
                .enumerate()
                .filter_map(|(i, opt)| {
                    let [x, y] = (*opt)?;
                    (x >= lo[0] && x <= hi[0] && y >= lo[1] && y <= hi[1]).then_some(i as u32)
                })
                .collect();
            assert_eq!(got, exp);
        }
    }

    #[test]
    fn greedy_tree_permutation_proximity_and_veb_compaction_invariants() {
        let mut rng = Rng(0x3141_5926_5358_9793u64);
        let refs = rng.uniform_matrix(110, 3);
        let queries = rng.uniform_matrix(25, 3);

        // Naive O(n^2) Gonzalez greedy permutation oracle on Euclidean distance.
        let n = refs.nrows();
        let mut min_d = vec![f64::INFINITY; n];
        let mut chosen = vec![false; n];
        chosen[0] = true;
        for (i, slot) in min_d.iter_mut().enumerate().skip(1) {
            *slot = Euclidean.distance(row_slice(&refs, 0), row_slice(&refs, i));
        }
        let mut oracle_radii = vec![f64::INFINITY];
        for _ in 1..n {
            let mut best_i = 0usize;
            let mut best_d = -1.0_f64;
            for i in 0..n {
                if !chosen[i] && min_d[i] > best_d {
                    best_d = min_d[i];
                    best_i = i;
                }
            }
            chosen[best_i] = true;
            oracle_radii.push(best_d);
            for i in 0..n {
                if !chosen[i] {
                    let d = Euclidean.distance(row_slice(&refs, best_i), row_slice(&refs, i));
                    if d < min_d[i] {
                        min_d[i] = d;
                    }
                }
            }
        }

        let mut gt = GreedyTree::build(refs.view(), GreedyMetric::Euclidean, 0).expect("gt");
        gt.verify_invariants().expect("invariants");
        assert_eq!(gt.num_nodes(), 2 * n - 1);
        for (i, &exp_r) in oracle_radii.iter().enumerate().skip(1) {
            assert!(
                (gt.permutation().radii[i] - exp_r).abs() <= 1e-10,
                "greedy radius mismatch at {i}: {} vs {exp_r}",
                gt.permutation().radii[i]
            );
        }

        // Exact single-tree kNN, eps-approximate kNN, radius, and dual-tree EMST.
        let exp_knn = brute_knn(&refs, &queries, 6, &Euclidean);
        let exp_rad = brute_radius(&refs, &queries, 6.0, &Euclidean);
        let (_, kruskal_w) = brute_kruskal(&refs, &Euclidean, None);
        let oracle_emst: f64 = kruskal_w.iter().sum();

        for layout in [TreeLayout::Dfs, TreeLayout::Bfs, TreeLayout::Veb] {
            gt.compact(layout);
            gt.verify_invariants().expect("invariants after layout");
            let got_knn = gt.query_knn(queries.view(), 6, 0.0).expect("knn");
            assert_eq!(got_knn.indices, exp_knn.indices);
            for (g, e) in got_knn.distances.iter().zip(exp_knn.distances.iter()) {
                assert!((g - e).abs() <= 1e-11);
            }
            let approx_knn = gt.query_knn(queries.view(), 6, 0.5).expect("approx knn");
            for (g, e) in approx_knn.distances.iter().zip(exp_knn.distances.iter()) {
                assert!(*g <= e * 1.5 + 1e-10);
            }
            let got_rad = gt.query_radius(queries.view(), 6.0).expect("radius");
            assert_eq!(got_rad.indptr, exp_rad.indptr);
            assert_eq!(got_rad.indices, exp_rad.indices);

            let gt_emst = dual_tree_mst(&gt, TraversalConfig::default()).expect("gt emst");
            assert_eq!(gt_emst.edges.len(), n - 1);
            assert!((gt_emst.total_weight() - oracle_emst).abs() <= 1e-9);
        }

        // Verify r-net prefix packing & covering property.
        let net = gt.prefix_net(15);
        assert_eq!(net.len(), 15);
        let r_net = gt.permutation().radii[14];
        for a in 0..net.len() {
            for b in (a + 1)..net.len() {
                let d = Euclidean.distance(
                    row_slice(&refs, net[a] as usize),
                    row_slice(&refs, net[b] as usize),
                );
                assert!(d + 1e-10 >= r_net);
            }
        }

        // Verify KdTree vEB & BFS compaction produces identical results to DFS.
        let mut kd = KdTree::build(
            refs.view(),
            LpMetric::Euclidean,
            6,
            SplitRule::SlidingMidpoint,
        )
        .expect("kd");
        let kd_dfs_knn = kd.query_knn(queries.view(), 6).expect("dfs knn");
        let kd_dfs_emst = dual_tree_mst(&kd, TraversalConfig::default()).expect("dfs emst");
        for layout in [TreeLayout::Bfs, TreeLayout::Veb, TreeLayout::Dfs] {
            kd.compact(layout);
            let k_res = kd.query_knn(queries.view(), 6).expect("layout knn");
            assert_eq!(k_res.indices, kd_dfs_knn.indices);
            assert_eq!(k_res.distances, kd_dfs_knn.distances);
            let e_res = dual_tree_mst(&kd, TraversalConfig::default()).expect("layout emst");
            assert!((e_res.total_weight() - kd_dfs_emst.total_weight()).abs() <= 1e-11);
        }

        // Precomputed metric + duplicate points degeneracy on GreedyTree.
        let dup = Array2::from_elem((12, 2), 1.5);
        let dup_gt = GreedyTree::build(dup.view(), GreedyMetric::Euclidean, 0).expect("dup");
        dup_gt.verify_invariants().expect("dup invariants");
        assert_eq!(dup_gt.num_nodes(), 23);

        let n_pre = 30usize;
        let pts_pre = rng.uniform_matrix(n_pre, 3);
        let mut sq = vec![0.0_f64; n_pre * n_pre];
        for i in 0..n_pre {
            for j in 0..n_pre {
                sq[i * n_pre + j] =
                    Manhattan.distance(row_slice(&pts_pre, i), row_slice(&pts_pre, j));
            }
        }
        let pre = Precomputed::from_square(n_pre, &sq).expect("pre");
        let pre_gt = GreedyTree::from_precomputed(pre, 0).expect("pre gt");
        pre_gt.verify_invariants().expect("pre invariants");
        let pre_emst = dual_tree_mst(&pre_gt, TraversalConfig::default()).expect("pre emst");
        let (_, pre_kw) = brute_kruskal(&pts_pre, &Manhattan, None);
        assert!((pre_emst.total_weight() - pre_kw.iter().sum::<f64>()).abs() <= 1e-9);
    }

    #[test]
    fn non_lp_metrics_axioms_and_tree_exactness() {
        let mut rng = Rng(0x7007_CAFE_1337_ABCDu64);
        let n = 45usize;

        // Build domain-appropriate datasets for each non-Lp metric family.
        let discrete = {
            let data: Vec<f64> = (0..n * 6).map(|_| (rng.next_u64() % 4) as f64).collect();
            Array2::from_shape_vec((n, 6), data).expect("discrete")
        };
        let signed = rng.uniform_matrix(n, 4);
        let geo = {
            let mut data = Vec::with_capacity(n * 2);
            for _ in 0..n {
                data.push((rng.next_f64() - 0.5) * std::f64::consts::PI);
                data.push((rng.next_f64() - 0.5) * 2.0 * std::f64::consts::PI);
            }
            Array2::from_shape_vec((n, 2), data).expect("geo")
        };
        let nonneg = {
            let data: Vec<f64> = (0..n * 5)
                .map(|_| {
                    if rng.next_f64() < 0.25 {
                        0.0
                    } else {
                        rng.next_f64() * 5.0
                    }
                })
                .collect();
            Array2::from_shape_vec((n, 5), data).expect("nonneg")
        };

        let cases: Vec<(GeneralMetric, &Array2<f64>, f64)> = vec![
            (GeneralMetric::Hamming, &discrete, 0.55),
            (GeneralMetric::Canberra, &signed, 2.2),
            (GeneralMetric::Haversine, &geo, 0.8),
            (GeneralMetric::Jaccard, &nonneg, 0.65),
            (GeneralMetric::JensenShannon, &nonneg, 0.45),
            (GeneralMetric::Hellinger, &nonneg, 0.45),
        ];

        for (metric, pts, radius) in cases {
            // Verify metric axioms (non-negativity, identity, symmetry, triangle inequality).
            for i in 0..15 {
                let a = row_slice(pts, i);
                assert_eq!(metric.distance(a, a), 0.0);
                for j in 0..15 {
                    let b = row_slice(pts, j);
                    let dab = metric.distance(a, b);
                    assert!(dab >= 0.0);
                    assert!((dab - metric.distance(b, a)).abs() <= 1e-12);
                    for k in 0..10 {
                        let c = row_slice(pts, k);
                        let dac = metric.distance(a, c);
                        let dbc = metric.distance(b, c);
                        assert!(
                            dac <= dab + dbc + 1e-11,
                            "triangle inequality violated for {}: {dac} > {dab} + {dbc}",
                            metric.name()
                        );
                    }
                }
            }

            let queries = pts.slice(ndarray::s![0..12, ..]).to_owned();
            let exp_knn = brute_knn(pts, &queries, 5, &metric);
            let exp_rad = brute_radius(pts, &queries, radius, &metric);
            let (_, exp_mst_w) = brute_kruskal(pts, &metric, None);
            let exp_mst_total: f64 = exp_mst_w.iter().sum();

            // CoverTree exactness.
            let ct = CoverTree::build(pts.view(), metric.clone(), 1.3).expect("ct build");
            ct.verify_invariants().expect("ct invariants");
            let ct_knn = ct.query_knn(queries.view(), 5).expect("ct knn");
            for (g, e) in ct_knn.distances.iter().zip(exp_knn.distances.iter()) {
                assert!((g - e).abs() <= 1e-10);
            }
            let ct_rad = ct.query_radius(queries.view(), radius).expect("ct rad");
            assert_eq!(ct_rad.indptr, exp_rad.indptr);
            let ct_emst = dual_tree_mst(&ct, TraversalConfig::default()).expect("ct emst");
            assert!((ct_emst.total_weight() - exp_mst_total).abs() <= 1e-9);

            // GreedyTree exactness.
            let gt = GreedyTree::build(pts.view(), metric.clone(), 0).expect("gt build");
            gt.verify_invariants().expect("gt invariants");
            let gt_knn = gt.query_knn(queries.view(), 5, 0.0).expect("gt knn");
            for (g, e) in gt_knn.distances.iter().zip(exp_knn.distances.iter()) {
                assert!((g - e).abs() <= 1e-10);
            }
            let gt_rad = gt.query_radius(queries.view(), radius).expect("gt rad");
            assert_eq!(gt_rad.indptr, exp_rad.indptr);
            let gt_emst = dual_tree_mst(&gt, TraversalConfig::default()).expect("gt emst");
            assert!((gt_emst.total_weight() - exp_mst_total).abs() <= 1e-9);

            // Prim reference EMST exactness.
            let prim = prim_mst_coords(pts.view(), &metric).expect("prim emst");
            assert!((prim.total_weight() - exp_mst_total).abs() <= 1e-9);
        }

        // Verify zero-vector edge cases & domain validation errors.
        assert_eq!(Hamming.distance(&[], &[]), 0.0);
        assert_eq!(Jaccard.distance(&[0.0, 0.0], &[0.0, 0.0]), 0.0);
        assert_eq!(JensenShannon.distance(&[0.0, 0.0], &[0.0, 0.0]), 0.0);
        assert!(
            (JensenShannon.distance(&[0.0, 0.0], &[1.0, 2.0]) - std::f64::consts::LN_2.sqrt())
                .abs()
                <= 1e-12
        );
        assert_eq!(Hellinger.distance(&[0.0, 0.0], &[0.0, 0.0]), 0.0);
        assert_eq!(Hellinger.distance(&[0.0, 0.0], &[1.0, 2.0]), 1.0);
        assert!(CoverTree::build(signed.view(), GeneralMetric::Haversine, 1.3).is_err());
        assert!(CoverTree::build(signed.view(), GeneralMetric::Jaccard, 1.3).is_err());
        assert!(GreedyTree::build(signed.view(), GeneralMetric::JensenShannon, 0).is_err());
        assert!(GreedyTree::build(signed.view(), GeneralMetric::Hellinger, 0).is_err());
    }

    #[test]
    fn split_tree_fair_splits_adversarial_and_queries() {
        let mut rng = Rng(0x3141_5926_5358_9793u64);
        for &dim in &[1usize, 2, 3, 5] {
            let refs = rng.uniform_matrix(110, dim);
            let queries = rng.uniform_matrix(25, dim);
            for metric in [
                LpMetric::Euclidean,
                LpMetric::Manhattan,
                LpMetric::Chebyshev,
            ] {
                let mut st = SplitTree::build(refs.view(), metric).expect("split build");
                st.verify_invariants().expect("invariants");
                assert!(st.root_radius() > 0.0);

                let exp_knn = brute_knn(&refs, &queries, 6, &metric);
                let got_knn = st.query_knn(queries.view(), 6).expect("knn");
                assert_eq!(got_knn.indices, exp_knn.indices);
                for (g, e) in got_knn.distances.iter().zip(exp_knn.distances.iter()) {
                    assert!((g - e).abs() <= 1e-11);
                }

                let radius = if dim == 1 { 3.0 } else { 7.5 };
                let exp_rad = brute_radius(&refs, &queries, radius, &metric);
                let got_rad = st.query_radius(queries.view(), radius).expect("radius");
                assert_eq!(got_rad.indptr, exp_rad.indptr);
                assert_eq!(got_rad.indices, exp_rad.indices);

                let counts = st.count_radius(queries.view(), radius).expect("count");
                for qi in 0..queries.nrows() {
                    assert_eq!(counts[qi], exp_rad.indptr[qi + 1] - exp_rad.indptr[qi]);
                }

                // Dual-tree EMST matches Prim oracle, and vEB compaction preserves queries.
                let dt_emst = dual_tree_mst(&st, TraversalConfig::default()).expect("emst");
                let prim = prim_mst_coords(refs.view(), &metric).expect("prim");
                assert!((dt_emst.total_weight() - prim.total_weight()).abs() <= 1e-10);

                st.compact(TreeLayout::Veb);
                st.verify_invariants().expect("veb invariants");
                let veb_knn = st.query_knn(queries.view(), 6).expect("veb knn");
                assert_eq!(veb_knn.indices, exp_knn.indices);
            }
        }

        // Adversarial exponentially decaying sequence x_i = 2^{-i} (depth O(n) worst-case).
        let n_adv = 400usize;
        let mut adv_data = Vec::with_capacity(n_adv * 2);
        for i in 0..n_adv {
            let v = 0.5_f64.powi(i as i32);
            adv_data.push(v);
            adv_data.push(0.0);
        }
        let adv = Array2::from_shape_vec((n_adv, 2), adv_data).expect("adv");
        let adv_tree = SplitTree::build(adv.view(), LpMetric::Euclidean).expect("adv build");
        adv_tree.verify_invariants().expect("adv invariants");

        // Degenerates: empty, singleton, and all-identical duplicates.
        let empty = Array2::<f64>::zeros((0, 2));
        let et = SplitTree::build(empty.view(), LpMetric::Euclidean).expect("empty");
        assert_eq!(et.root(), NULL_NODE);
        assert_eq!(et.root_radius(), 0.0);

        let dup = Array2::from_elem((16, 3), 2.5);
        let dt = SplitTree::build(dup.view(), LpMetric::Euclidean).expect("dup");
        assert_eq!(dt.num_nodes(), 1);
        assert_eq!(dt.root_radius(), 0.0);
        dt.verify_invariants().expect("dup invariants");
    }

    #[test]
    fn wspd_invariants_and_geometric_algorithms_across_trees() {
        let mut rng = Rng(0x2718_2818_2845_9045u64);
        let pts = rng.uniform_matrix(75, 2);
        let n = pts.nrows();

        // Precompute exact pairwise Euclidean distances for oracle verification.
        let mut all_pairs: Vec<(f64, PointId, PointId)> = Vec::with_capacity(n * (n - 1) / 2);
        let mut exact_nn_dist = vec![f64::INFINITY; n];
        let mut exact_nn_id = vec![PointId::MAX; n];
        let mut true_diam = 0.0_f64;
        for i in 0..n {
            for j in (i + 1)..n {
                let d = Euclidean.distance(row_slice(&pts, i), row_slice(&pts, j));
                all_pairs.push((d, i as PointId, j as PointId));
                if d > true_diam {
                    true_diam = d;
                }
                if d < exact_nn_dist[i] {
                    exact_nn_dist[i] = d;
                    exact_nn_id[i] = j as PointId;
                }
                if d < exact_nn_dist[j] {
                    exact_nn_dist[j] = d;
                    exact_nn_id[j] = i as PointId;
                }
            }
        }
        all_pairs.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        let true_mst = prim_mst_coords(pts.view(), &Euclidean)
            .expect("prim")
            .total_weight();

        let st = SplitTree::build(pts.view(), LpMetric::Euclidean).expect("split build");
        let w = Wspd::build(&st, 2.5).expect("wspd");
        w.verify_invariants(&st).expect("wspd invariants");

        // 1. Exact closest pair & k-closest pairs.
        let (cp, cp_d) = w.closest_pair(&st).expect("cp").expect("some");
        assert_eq!(cp, [all_pairs[0].1, all_pairs[0].2]);
        assert!((cp_d - all_pairs[0].0).abs() <= 1e-12);

        for &k in &[1usize, 5, 25, 100] {
            let kcp = w.k_closest_pairs(&st, k);
            assert_eq!(kcp.len(), k);
            for idx in 0..k {
                assert_eq!(kcp[idx].0, [all_pairs[idx].1, all_pairs[idx].2]);
                assert!((kcp[idx].1 - all_pairs[idx].0).abs() <= 1e-12);
            }
        }

        // 2. All-nearest neighbors (exact and (1 + 2/s)-approx).
        let exact_ann = w.all_nearest_neighbors(&st, false).expect("exact ann");
        let approx_ann = w.all_nearest_neighbors(&st, true).expect("approx ann");
        for i in 0..n {
            assert_eq!(exact_ann.indices[i], exact_nn_id[i]);
            assert!((exact_ann.distances[i] - exact_nn_dist[i]).abs() <= 1e-11);
            assert!(approx_ann.distances[i] <= (1.0 + 2.0 / 2.5) * exact_nn_dist[i] + 1e-11);
        }

        // 3. t-Spanner verified via all-pairs shortest paths (Dijkstra).
        let target_t = 2.0_f64;
        let s_span = 4.0 * (target_t + 1.0) / (target_t - 1.0);
        let w_span = Wspd::build(&st, s_span).expect("span wspd");
        w_span.verify_invariants(&st).expect("span invariants");
        let sp = w_span.spanner(&st);
        assert!((sp.stretch - target_t).abs() <= 1e-12);
        let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for (&[u, v], &wt) in sp.edges.iter().zip(sp.weights.iter()) {
            adj[u as usize].push((v as usize, wt));
            adj[v as usize].push((u as usize, wt));
        }
        // Check shortest-path stretch from first 15 sources to all targets.
        for src in 0..15 {
            let mut dist = vec![f64::INFINITY; n];
            let mut used = vec![false; n];
            dist[src] = 0.0;
            for _ in 0..n {
                let mut u = usize::MAX;
                let mut best = f64::INFINITY;
                for i in 0..n {
                    if !used[i] && dist[i] < best {
                        best = dist[i];
                        u = i;
                    }
                }
                if u == usize::MAX {
                    break;
                }
                used[u] = true;
                for &(v, wt) in &adj[u] {
                    if dist[u] + wt < dist[v] {
                        dist[v] = dist[u] + wt;
                    }
                }
            }
            for (dst, &g_d) in dist.iter().enumerate() {
                if dst != src {
                    let eu = Euclidean.distance(row_slice(&pts, src), row_slice(&pts, dst));
                    assert!(
                        g_d <= target_t * eu + 1e-10,
                        "stretch exceeded: {g_d} > {target_t} * {eu}"
                    );
                }
            }
        }

        // 4. (1 - eps)-approximate diameter.
        let eps_d = 0.1_f64;
        let w_diam = Wspd::build(&st, 4.0 / eps_d).expect("diam wspd");
        let diam = w_diam.diameter(&st);
        assert!(diam.distance >= (1.0 - eps_d) * true_diam - 1e-11);
        assert!(diam.distance <= true_diam + 1e-11);
        assert!(diam.upper_bound >= true_diam - 1e-11);

        // 5. (1 + eps)-approximate EMST and exact BCP EMST.
        let approx_mst = w.mst(&st, MstMethod::Approx).expect("approx mst");
        assert_eq!(approx_mst.edges.len(), n - 1);
        assert!(approx_mst.total_weight() >= true_mst - 1e-10);
        assert!(approx_mst.total_weight() <= (1.0 + 4.0 / 2.5) * true_mst + 1e-10);

        let exact_mst = w.mst(&st, MstMethod::Bcp).expect("bcp mst");
        assert_eq!(exact_mst.edges.len(), n - 1);
        assert!((exact_mst.total_weight() - true_mst).abs() <= 1e-10);

        // 6. Metric WSPD on GreedyTree and CoverTree (Haversine on S^2).
        let mut geo_data = Vec::with_capacity(50 * 2);
        for _ in 0..50 {
            geo_data.push((rng.next_f64() - 0.5) * 2.5);
            geo_data.push((rng.next_f64() - 0.5) * 5.0);
        }
        let geo = Array2::from_shape_vec((50, 2), geo_data).expect("geo");
        let gt = GreedyTree::build(geo.view(), GeneralMetric::Haversine, 0).expect("gt");
        let w_gt = Wspd::build(&gt, 2.5).expect("gt wspd");
        w_gt.verify_invariants(&gt).expect("gt wspd invariants");
        let gt_mst = w_gt.mst(&gt, MstMethod::Bcp).expect("gt bcp mst");
        let geo_prim = prim_mst_coords(geo.view(), &GeneralMetric::Haversine).expect("geo prim");
        assert!((gt_mst.total_weight() - geo_prim.total_weight()).abs() <= 1e-9);

        let ct = CoverTree::build(geo.view(), GeneralMetric::Haversine, 1.5).expect("ct");
        let w_ct = Wspd::build(&ct, 2.5).expect("ct wspd");
        w_ct.verify_invariants(&ct).expect("ct wspd invariants");
        let ct_mst = w_ct.mst(&ct, MstMethod::Bcp).expect("ct bcp mst");
        assert!((ct_mst.total_weight() - geo_prim.total_weight()).abs() <= 1e-9);
    }

    #[test]
    fn segment_tree_elementary_intervals_tree_descent_and_klee_2d() {
        // 1. Lee's 2m - 1 topological boundary semantics (closed vs open vs point intervals).
        let ivs = [[1.0, 3.0], [3.0, 5.0], [3.0, 3.0]];
        let mut st =
            SegmentTree::from_intervals(&ivs, IntervalBoundary::Closed, None, SegmentOp::Sum)
                .expect("from_intervals");
        assert_eq!(st.endpoints(), &[1.0, 3.0, 5.0]);
        assert_eq!(st.len(), 5);
        assert_eq!(st.num_intervals(), 3);
        assert_eq!(st.stab(1.0).unwrap(), vec![0]);
        assert_eq!(st.stab(2.0).unwrap(), vec![0]);
        assert_eq!(st.stab(3.0).unwrap(), vec![0, 1, 2]);
        assert_eq!(st.stab(5.0).unwrap(), vec![1]);
        assert!(st.stab(0.5).unwrap().is_empty());
        assert!(st.stab(5.5).unwrap().is_empty());
        assert!((st.stab_count(3.0).unwrap() - 3.0).abs() <= 1e-12);
        assert!((st.measure(None).unwrap() - 4.0).abs() <= 1e-12);
        assert!((st.measure(Some((1.5, 4.25))).unwrap() - 2.75).abs() <= 1e-12);
        assert_eq!(st.n_components(), 1);
        let (max_d, coord) = st.max_depth(None).unwrap();
        assert!((max_d - 3.0).abs() <= 1e-12);
        assert!((coord.unwrap() - 3.0).abs() <= 1e-12);

        // Semi-dynamic delete of [3, 3] and [1, 3]
        assert!(st.delete_interval(2).unwrap());
        assert!(!st.delete_interval(2).unwrap());
        assert_eq!(st.stab(3.0).unwrap(), vec![0, 1]);
        assert_eq!(st.n_components(), 1);
        assert!(st.delete_interval(0).unwrap());
        assert!((st.measure(None).unwrap() - 2.0).abs() <= 1e-12);
        assert_eq!(st.stab(2.0).unwrap(), Vec::<u32>::new());
        assert_eq!(st.stab(3.0).unwrap(), vec![1]);

        // Open intervals (1, 3) and (3, 5) leave pinhole at x=3 -> 2 components, measure=4.
        let mut st_open = SegmentTree::from_intervals(
            &[[1.0, 3.0], [3.0, 5.0]],
            IntervalBoundary::Open,
            None,
            SegmentOp::Sum,
        )
        .expect("open intervals");
        assert!(st_open.stab(3.0).unwrap().is_empty());
        assert_eq!(st_open.n_components(), 2);
        assert!((st_open.measure(None).unwrap() - 4.0).abs() <= 1e-12);
        assert!(
            (st_open
                .query_coord(1.5, 4.5, IntervalBoundary::Closed)
                .unwrap()
                .value
                - 3.0)
                .abs()
                <= 1e-12
        );

        // 2. Tree-descent O(log n) search: find_first_ge & prefix_lower_bound.
        let vals = [1.0, 3.0, 2.0, 7.0, 4.0, 9.0, 0.0, 5.0];
        let mut arr = SegmentTree::build(&vals, SegmentOp::Sum).expect("build");
        arr.range_add(1, 5, 2.0).unwrap(); // [1, 5, 4, 9, 6, 9, 0, 5]
        let mat = arr.to_vec();
        for l in 0..mat.len() {
            for r in l..=mat.len() {
                for &thr in &[0.0, 4.5, 6.0, 9.0, 10.0] {
                    let expected = (l..r).find(|&i| mat[i] >= thr);
                    assert_eq!(arr.find_first_ge(l, r, thr).unwrap(), expected);
                }
            }
        }
        for target in [0.0, 0.5, 1.0, 6.0, 10.0, 19.0, 39.0, 40.0] {
            let mut acc = 0.0;
            let expected = (0..mat.len()).find(|&i| {
                acc += mat[i];
                acc >= target
            });
            assert_eq!(arr.prefix_lower_bound(target).unwrap(), expected);
        }

        // 3. Klee 2D union area & perimeter vs exact coordinate-grid oracle.
        let rects = [
            [0.0, 0.0, 2.0, 2.0],
            [1.0, 1.0, 3.0, 3.0],
            [3.0, 1.0, 4.0, 3.0], // touches vertically at x=3
            [0.0, 2.0, 2.0, 3.0], // touches horizontally at y=2
            [5.0, 0.0, 6.0, 1.0], // disjoint
            [6.0, 1.0, 7.0, 2.0], // corner-touching at (6, 1)
        ];
        // Grid oracle over unit integer grid [0..7] x [0..3].
        let mut grid = [[false; 3]; 7];
        for &[x0, y0, x1, y1] in &rects {
            for col in &mut grid[(x0 as usize)..(x1 as usize)] {
                for cell in &mut col[(y0 as usize)..(y1 as usize)] {
                    *cell = true;
                }
            }
        }
        let mut oracle_area = 0.0;
        let mut oracle_perim = 0.0;
        for x in 0..7 {
            for y in 0..3 {
                if !grid[x][y] {
                    continue;
                }
                oracle_area += 1.0;
                if x == 0 || !grid[x - 1][y] {
                    oracle_perim += 1.0;
                }
                if x == 6 || !grid[x + 1][y] {
                    oracle_perim += 1.0;
                }
                if y == 0 || !grid[x][y - 1] {
                    oracle_perim += 1.0;
                }
                if y == 2 || !grid[x][y + 1] {
                    oracle_perim += 1.0;
                }
            }
        }
        assert!((union_area_2d(&rects).unwrap() - oracle_area).abs() <= 1e-12);
        assert!((union_perimeter_2d(&rects).unwrap() - oracle_perim).abs() <= 1e-12);
    }
}
