//! Pluggable dual-tree traversers (`DepthFirst`, `BestFirst`, and `BreadthFirst`).

use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};

use crate::dual_tree::{DualTreeRule, TraversalConfig, TraversalOrder, TraversalStats};
use crate::tree::MetricTree;
use crate::types::{Distance, NULL_NODE, NodeId};

/// Executes a dual-tree traversal over `(q_tree, r_tree)` using `rule` and `config`.
pub fn traverse_dual<Q, R, Rule>(
    q_tree: &Q,
    r_tree: &R,
    rule: &mut Rule,
    config: TraversalConfig,
) -> TraversalStats
where
    Q: MetricTree,
    R: MetricTree,
    Rule: DualTreeRule,
{
    let q_root = q_tree.root();
    let r_root = r_tree.root();
    if q_root == NULL_NODE || r_root == NULL_NODE {
        return TraversalStats {
            rounds: 1,
            ..TraversalStats::default()
        };
    }
    let mut ctx = DualCtx::new(q_tree, r_tree, rule, config.pruning);
    match config.order {
        TraversalOrder::DepthFirst => ctx.run_dfs(),
        TraversalOrder::BestFirst => ctx.run_best_first(),
        TraversalOrder::BreadthFirst => ctx.run_bfs(),
    }
    ctx.stats
}

#[inline]
fn should_expand_query<Q: MetricTree, R: MetricTree>(
    q_tree: &Q,
    q_node: NodeId,
    r_tree: &R,
    r_node: NodeId,
) -> bool {
    let q_rad = q_tree.furthest_descendant_dist(q_node);
    let r_rad = r_tree.furthest_descendant_dist(r_node);
    if q_rad > r_rad {
        return true;
    }
    if r_rad > q_rad {
        return false;
    }
    q_tree.num_descendants(q_node) > r_tree.num_descendants(r_node)
}

struct DualCtx<'a, Q, R, Rule> {
    q_tree: &'a Q,
    r_tree: &'a R,
    rule: &'a mut Rule,
    pruning: bool,
    stats: TraversalStats,
    children_buf: Vec<NodeId>,
    r_children_buf: Vec<NodeId>,
    scored_buf: Vec<(Distance, NodeId, NodeId)>,
}

impl<'a, Q: MetricTree, R: MetricTree, Rule: DualTreeRule> DualCtx<'a, Q, R, Rule> {
    fn new(q_tree: &'a Q, r_tree: &'a R, rule: &'a mut Rule, pruning: bool) -> Self {
        Self {
            q_tree,
            r_tree,
            rule,
            pruning,
            stats: TraversalStats {
                rounds: 1,
                ..TraversalStats::default()
            },
            children_buf: Vec::with_capacity(8),
            r_children_buf: Vec::with_capacity(8),
            scored_buf: Vec::with_capacity(8),
        }
    }

    #[inline]
    fn eval_score(&mut self, q_node: NodeId, r_node: NodeId) -> Option<Distance> {
        self.stats.node_scores += 1;
        let s = self.rule.score(q_node, r_node);
        if self.pruning && s.is_infinite() {
            self.stats.prunes += 1;
            return None;
        }
        Some(if s.is_infinite() { 0.0 } else { s })
    }

    /// Processes a popped pair. Returns `true` if the pair still needs child expansion.
    #[inline]
    fn process_popped(&mut self, old_score: Distance, q_node: NodeId, r_node: NodeId) -> bool {
        if self.pruning && self.rule.rescore(q_node, r_node, old_score).is_infinite() {
            self.stats.prunes += 1;
            return false;
        }
        if self.pruning
            && let Some(bc) = self.rule.try_accept(q_node, r_node)
        {
            self.stats.base_cases += bc;
            self.stats.prunes += 1;
            return false;
        }
        if self.q_tree.is_leaf(q_node) && self.r_tree.is_leaf(r_node) {
            self.stats.base_cases += self.rule.eval_leaf_pair(q_node, r_node);
            return false;
        }
        true
    }

    fn expand_pair(&mut self, q_node: NodeId, r_node: NodeId) {
        self.children_buf.clear();
        self.scored_buf.clear();
        let q_leaf = self.q_tree.is_leaf(q_node);
        let r_leaf = self.r_tree.is_leaf(r_node);

        if !q_leaf && !r_leaf && q_node == r_node {
            self.q_tree.children(q_node, &mut self.children_buf);
            self.r_children_buf.clear();
            self.r_tree.children(r_node, &mut self.r_children_buf);
            if self.children_buf.len() <= 8 && self.r_children_buf.len() <= 8 {
                let n_q = self.children_buf.len();
                let n_r = self.r_children_buf.len();
                for i in 0..n_q {
                    let qc = self.children_buf[i];
                    for j in 0..n_r {
                        let rc = self.r_children_buf[j];
                        if let Some(s) = self.eval_score(qc, rc) {
                            self.scored_buf.push((s, qc, rc));
                        }
                    }
                }
                return;
            }
            self.children_buf.clear();
        }

        let expand_q = if r_leaf {
            true
        } else if q_leaf {
            false
        } else {
            should_expand_query(self.q_tree, q_node, self.r_tree, r_node)
        };

        if expand_q {
            self.q_tree.children(q_node, &mut self.children_buf);
            for i in 0..self.children_buf.len() {
                let qc = self.children_buf[i];
                if let Some(s) = self.eval_score(qc, r_node) {
                    self.scored_buf.push((s, qc, r_node));
                }
            }
        } else {
            self.r_tree.children(r_node, &mut self.children_buf);
            for i in 0..self.children_buf.len() {
                let rc = self.children_buf[i];
                if let Some(s) = self.eval_score(q_node, rc) {
                    self.scored_buf.push((s, q_node, rc));
                }
            }
        }
    }

    fn run_dfs(&mut self) {
        let (q_root, r_root) = (self.q_tree.root(), self.r_tree.root());
        let Some(root_score) = self.eval_score(q_root, r_root) else {
            return;
        };
        let mut stack: Vec<(Distance, NodeId, NodeId)> = Vec::with_capacity(128);
        stack.push((root_score, q_root, r_root));

        while let Some((old_score, q_node, r_node)) = stack.pop() {
            if !self.process_popped(old_score, q_node, r_node) {
                continue;
            }
            self.expand_pair(q_node, r_node);
            // Push off-diagonal and higher-scored pairs first so self-pairs and nearer pairs run first.
            self.scored_buf.sort_unstable_by(|a, b| {
                let a_off = a.1 != a.2;
                let b_off = b.1 != b.2;
                b.0.total_cmp(&a.0).then_with(|| b_off.cmp(&a_off))
            });
            stack.extend(self.scored_buf.iter().copied());
        }
    }

    fn run_best_first(&mut self) {
        let (q_root, r_root) = (self.q_tree.root(), self.r_tree.root());
        let Some(root_score) = self.eval_score(q_root, r_root) else {
            return;
        };
        let mut heap: BinaryHeap<MinQueueItem> = BinaryHeap::with_capacity(128);
        heap.push(MinQueueItem {
            score: root_score,
            q_node: q_root,
            r_node: r_root,
        });

        while let Some(item) = heap.pop() {
            if !self.process_popped(item.score, item.q_node, item.r_node) {
                continue;
            }
            self.expand_pair(item.q_node, item.r_node);
            for &(score, q_node, r_node) in &self.scored_buf {
                heap.push(MinQueueItem {
                    score,
                    q_node,
                    r_node,
                });
            }
        }
    }

    fn run_bfs(&mut self) {
        let (q_root, r_root) = (self.q_tree.root(), self.r_tree.root());
        let Some(root_score) = self.eval_score(q_root, r_root) else {
            return;
        };
        let mut queue: VecDeque<(Distance, NodeId, NodeId)> = VecDeque::with_capacity(128);
        queue.push_back((root_score, q_root, r_root));

        while let Some((old_score, q_node, r_node)) = queue.pop_front() {
            if !self.process_popped(old_score, q_node, r_node) {
                continue;
            }
            self.expand_pair(q_node, r_node);
            self.scored_buf.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            queue.extend(self.scored_buf.iter().copied());
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct MinQueueItem {
    score: Distance,
    q_node: NodeId,
    r_node: NodeId,
}

impl PartialEq for MinQueueItem {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits()
            && self.q_node == other.q_node
            && self.r_node == other.r_node
    }
}

impl Eq for MinQueueItem {}

impl PartialOrd for MinQueueItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MinQueueItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| other.q_node.cmp(&self.q_node))
            .then_with(|| other.r_node.cmp(&self.r_node))
    }
}
