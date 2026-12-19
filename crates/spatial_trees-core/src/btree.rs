//! Cache-conscious arena-allocated order-statistic B-tree and space-filling curve keys.
//!
//! This module implements:
//! - [`BTree<K>`]: an arena-allocated B-tree with configurable branching factor $B = 2t$,
//!   $O(n)$ sorted bulk-loading, dynamic insertion/deletion with occupancy invariants,
//!   and subtree-size augmentation for $O(\log_B n)$ `rank`, `select`, `predecessor`,
//!   `successor`, and range scans.
//! - Morton (Z-order) and Hilbert 2D/3D space-filling curve encoders/decoders.
//! - [`SpatialBTree`]: a dynamic 2D/3D spatial point index backed by `BTree<u64>` over
//!   Morton keys supporting streaming insertion, removal, and exact axis-aligned box queries.

use std::cmp::Ordering;
use std::collections::VecDeque;

use crate::inspect::BTreeStructure;
use crate::types::{NULL_NODE, NodeId, TreeError};

/// Trait for ordered 1D indexes supporting order statistics and range scans.
pub trait OrderedIndex<K> {
    /// Number of stored `(key, value)` entries.
    fn len(&self) -> usize;

    /// Returns `true` when the index is empty.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` if any stored entry equals `key`.
    fn contains(&self, key: K) -> bool;

    /// Returns the number of entries strictly less than `key`.
    fn rank(&self, key: K) -> usize;

    /// Returns the `index`-th smallest `(key, value)` entry ($0 \le \text{index} < n$).
    fn select(&self, index: usize) -> Result<(K, u32), TreeError>;

    /// Returns the largest entry strictly less than `key`, if any.
    fn predecessor(&self, key: K) -> Option<(K, u32)>;

    /// Returns the smallest entry strictly greater than `key`, if any.
    fn successor(&self, key: K) -> Option<(K, u32)>;

    /// Returns all entries with `low <= key <= high` in non-decreasing key order.
    fn range_scan(&self, low: K, high: K) -> Result<Vec<(K, u32)>, TreeError>;
}

/// Total-ordered wrapper around finite `f64` keys (normalizing `-0.0` to `+0.0`).
#[derive(Debug, Clone, Copy)]
pub struct OrderedF64(pub f64);

impl OrderedF64 {
    #[inline]
    fn norm(self) -> f64 {
        if self.0 == 0.0 { 0.0 } else { self.0 }
    }
}

impl PartialEq for OrderedF64 {
    fn eq(&self, other: &Self) -> bool {
        self.norm().to_bits() == other.norm().to_bits()
    }
}

impl Eq for OrderedF64 {}

impl PartialOrd for OrderedF64 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrderedF64 {
    fn cmp(&self, other: &Self) -> Ordering {
        self.norm().total_cmp(&other.norm())
    }
}

#[derive(Debug, Clone)]
struct BTreeNode<K: Copy + Ord> {
    is_leaf: bool,
    keys: Vec<K>,
    values: Vec<u32>,
    children: Vec<NodeId>,
    subtree_size: u32,
}

impl<K: Copy + Ord> BTreeNode<K> {
    fn new_leaf(cap: usize) -> Self {
        Self {
            is_leaf: true,
            keys: Vec::with_capacity(cap),
            values: Vec::with_capacity(cap),
            children: Vec::new(),
            subtree_size: 0,
        }
    }

    fn new_internal(cap: usize) -> Self {
        Self {
            is_leaf: false,
            keys: Vec::with_capacity(cap),
            values: Vec::with_capacity(cap),
            children: Vec::with_capacity(cap + 1),
            subtree_size: 0,
        }
    }
}

/// Arena-allocated order-statistic B-tree with branching order $B = 2t$ ($t \ge 2$).
///
/// Every non-root node stores between $t - 1$ and $2t - 1$ sorted `(key, value)` entries,
/// every leaf lies at the same depth, and every node maintains its exact `subtree_size`
/// for $O(\log_B n)$ `rank` and `select` queries.
#[derive(Debug, Clone)]
pub struct BTree<K: Copy + Ord> {
    min_degree: usize,
    root: NodeId,
    nodes: Vec<BTreeNode<K>>,
    free_list: Vec<NodeId>,
}

impl<K: Copy + Ord> BTree<K> {
    /// Creates an empty B-tree with branching order `order` (must be even and $\ge 4$,
    /// or rounded down to the nearest even $2t \ge 4$).
    pub fn new(order: usize) -> Result<Self, TreeError> {
        if order < 4 {
            return Err(TreeError::InvalidParameter(format!(
                "BTree order must be at least 4, got {order}"
            )));
        }
        let min_degree = order / 2;
        Ok(Self {
            min_degree,
            root: NULL_NODE,
            nodes: Vec::new(),
            free_list: Vec::new(),
        })
    }

    /// Bulk-loads a B-tree in $O(n \log n)$ time ($O(n)$ when already sorted) with
    /// near-full node occupancy and optimal height.
    pub fn bulk_load(entries: &[(K, u32)], order: usize) -> Result<Self, TreeError> {
        let mut tree = Self::new(order)?;
        if entries.is_empty() {
            return Ok(tree);
        }
        let mut sorted = entries.to_vec();
        sorted.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let max_keys = tree.max_keys();
        if sorted.len() <= max_keys {
            let mut root = BTreeNode::new_leaf(max_keys);
            for &(k, v) in &sorted {
                root.keys.push(k);
                root.values.push(v);
            }
            root.subtree_size = sorted.len() as u32;
            tree.root = tree.alloc_node(root);
            return Ok(tree);
        }

        // Build bottom leaf level with exact balanced chunking.
        let (mut level_nodes, mut separators) = tree.build_leaf_level(&sorted);
        while separators.len() > max_keys {
            let (next_nodes, next_seps) = tree.build_internal_level(&separators, &level_nodes);
            level_nodes = next_nodes;
            separators = next_seps;
        }

        // Assemble final root holding remaining separators and level_nodes as children.
        let mut root = BTreeNode::new_internal(max_keys);
        let mut total = separators.len() as u32;
        for &(k, v) in &separators {
            root.keys.push(k);
            root.values.push(v);
        }
        for &cid in &level_nodes {
            total += tree.nodes[cid as usize].subtree_size;
            root.children.push(cid);
        }
        root.subtree_size = total;
        tree.root = tree.alloc_node(root);
        Ok(tree)
    }

    /// Configured branching factor $B = 2t$.
    pub fn order(&self) -> usize {
        self.min_degree * 2
    }

    /// Minimum number of keys in any non-root node ($t - 1$).
    pub fn min_keys(&self) -> usize {
        self.min_degree - 1
    }

    /// Maximum number of keys in any node ($2t - 1$).
    pub fn max_keys(&self) -> usize {
        2 * self.min_degree - 1
    }

    /// Height of the tree (0 when empty or containing a single leaf root).
    pub fn height(&self) -> u32 {
        if self.root == NULL_NODE {
            return 0;
        }
        let mut h = 0u32;
        let mut cur = self.root;
        while !self.nodes[cur as usize].is_leaf {
            cur = self.nodes[cur as usize].children[0];
            h += 1;
        }
        h
    }

    /// Number of active nodes currently reachable in the arena.
    pub fn num_nodes(&self) -> usize {
        self.nodes.len() - self.free_list.len()
    }

    /// Returns `(min_key, max_key)` in $O(\log_B n)$ time, or `None` when empty.
    pub fn bounds(&self) -> Option<(K, K)> {
        if self.root == NULL_NODE {
            None
        } else {
            Some((self.min_entry(self.root).0, self.max_entry(self.root).0))
        }
    }

    /// Returns the number of stored entries less than or equal to `key` in $O(\log_B n)$ time.
    pub fn rank_upper(&self, key: K) -> usize {
        let mut count = 0usize;
        let mut cur = self.root;
        while cur != NULL_NODE {
            let node = &self.nodes[cur as usize];
            let pos = node.keys.partition_point(|&k| k <= key);
            count += pos;
            if !node.is_leaf {
                for &cid in &node.children[..pos] {
                    count += self.nodes[cid as usize].subtree_size as usize;
                }
                cur = node.children[pos];
            } else {
                break;
            }
        }
        count
    }

    /// Counts entries satisfying `low <= key <= high` in $O(\log_B n)$ time without scanning leaves.
    pub fn count_range(&self, low: K, high: K) -> Result<usize, TreeError> {
        if low > high {
            return Err(TreeError::InvalidParameter(
                "range lower bound exceeds upper bound".to_string(),
            ));
        }
        Ok(self.rank_upper(high).saturating_sub(self.rank(low)))
    }

    /// Returns stored `(key, value)` entries at sorted ranks `[start, end)` in $O(\log_B n + k)$ time.
    pub fn slice(&self, start: usize, end: usize) -> Vec<(K, u32)> {
        let n = self.len();
        let lo = start.min(n);
        let hi = end.min(n);
        if lo >= hi || self.root == NULL_NODE {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(hi - lo);
        self.collect_rank_slice(self.root, 0, lo, hi, &mut out);
        out
    }

    /// Inserts one or more `(key, value)` entries in order.
    pub fn insert(&mut self, entries: &[(K, u32)]) {
        for &(k, v) in entries {
            self.insert_one(k, v);
        }
    }

    /// Removes one or more `(key, optional_value)` targets, returning a per-item removal mask.
    pub fn remove(&mut self, targets: &[(K, Option<u32>)]) -> Vec<bool> {
        targets
            .iter()
            .map(|&(k, v)| self.remove_one(k, v))
            .collect()
    }

    fn collect_rank_slice(
        &self,
        nid: NodeId,
        mut base: usize,
        lo: usize,
        hi: usize,
        out: &mut Vec<(K, u32)>,
    ) {
        let node = &self.nodes[nid as usize];
        for i in 0..node.keys.len() {
            if !node.is_leaf {
                let cid = node.children[i];
                let csize = self.nodes[cid as usize].subtree_size as usize;
                if base < hi && base + csize > lo {
                    self.collect_rank_slice(cid, base, lo, hi, out);
                }
                base += csize;
            }
            if base >= lo && base < hi {
                out.push((node.keys[i], node.values[i]));
            }
            base += 1;
            if base >= hi {
                return;
            }
        }
        if !node.is_leaf {
            let cid = *node.children.last().expect("last child");
            let csize = self.nodes[cid as usize].subtree_size as usize;
            if base < hi && base + csize > lo {
                self.collect_rank_slice(cid, base, lo, hi, out);
            }
        }
    }

    fn alloc_node(&mut self, node: BTreeNode<K>) -> NodeId {
        if let Some(id) = self.free_list.pop() {
            self.nodes[id as usize] = node;
            id
        } else {
            let id = self.nodes.len() as NodeId;
            self.nodes.push(node);
            id
        }
    }

    fn free_node(&mut self, id: NodeId) {
        self.nodes[id as usize].keys.clear();
        self.nodes[id as usize].values.clear();
        self.nodes[id as usize].children.clear();
        self.nodes[id as usize].subtree_size = 0;
        self.free_list.push(id);
    }

    fn recompute_size(&mut self, nid: NodeId) {
        let node = &self.nodes[nid as usize];
        let mut total = node.keys.len() as u32;
        if !node.is_leaf {
            let children = node.children.clone();
            for cid in children {
                total += self.nodes[cid as usize].subtree_size;
            }
        }
        self.nodes[nid as usize].subtree_size = total;
    }

    fn build_leaf_level(&mut self, sorted: &[(K, u32)]) -> (Vec<NodeId>, Vec<(K, u32)>) {
        let max_keys = self.max_keys();
        let n = sorted.len();
        let groups = (n + 1).div_ceil(max_keys + 1);
        let leaf_total = n - (groups - 1);
        let base = leaf_total / groups;
        let rem = leaf_total % groups;

        let mut leaf_ids = Vec::with_capacity(groups);
        let mut separators = Vec::with_capacity(groups - 1);
        let mut pos = 0usize;
        for g in 0..groups {
            let sz = base + usize::from(g < rem);
            let mut leaf = BTreeNode::new_leaf(max_keys);
            for &(k, v) in &sorted[pos..pos + sz] {
                leaf.keys.push(k);
                leaf.values.push(v);
            }
            leaf.subtree_size = sz as u32;
            leaf_ids.push(self.alloc_node(leaf));
            pos += sz;
            if g + 1 < groups {
                separators.push(sorted[pos]);
                pos += 1;
            }
        }
        (leaf_ids, separators)
    }

    fn build_internal_level(
        &mut self,
        seps: &[(K, u32)],
        children: &[NodeId],
    ) -> (Vec<NodeId>, Vec<(K, u32)>) {
        let max_keys = self.max_keys();
        let m = seps.len();
        let groups = (m + 1).div_ceil(max_keys + 1);
        let key_total = m - (groups - 1);
        let base = key_total / groups;
        let rem = key_total % groups;

        let mut node_ids = Vec::with_capacity(groups);
        let mut next_seps = Vec::with_capacity(groups - 1);
        let mut kpos = 0usize;
        let mut cpos = 0usize;
        for g in 0..groups {
            let sz = base + usize::from(g < rem);
            let mut node = BTreeNode::new_internal(max_keys);
            let mut sub_size = sz as u32;
            for &(k, v) in &seps[kpos..kpos + sz] {
                node.keys.push(k);
                node.values.push(v);
            }
            for &cid in &children[cpos..cpos + sz + 1] {
                sub_size += self.nodes[cid as usize].subtree_size;
                node.children.push(cid);
            }
            node.subtree_size = sub_size;
            node_ids.push(self.alloc_node(node));
            kpos += sz;
            cpos += sz + 1;
            if g + 1 < groups {
                next_seps.push(seps[kpos]);
                kpos += 1;
            }
        }
        (node_ids, next_seps)
    }

    fn insert_one(&mut self, key: K, value: u32) {
        let max_keys = self.max_keys();
        if self.root == NULL_NODE {
            let mut root = BTreeNode::new_leaf(max_keys);
            root.keys.push(key);
            root.values.push(value);
            root.subtree_size = 1;
            self.root = self.alloc_node(root);
            return;
        }
        if self.nodes[self.root as usize].keys.len() == max_keys {
            let old_root = self.root;
            let mut new_root = BTreeNode::new_internal(max_keys);
            new_root.children.push(old_root);
            new_root.subtree_size = self.nodes[old_root as usize].subtree_size;
            let new_root_id = self.alloc_node(new_root);
            self.root = new_root_id;
            self.split_child(new_root_id, 0);
        }
        self.insert_nonfull(self.root, key, value);
    }

    fn split_child(&mut self, parent_id: NodeId, child_idx: usize) {
        let t = self.min_degree;
        let max_keys = self.max_keys();
        let left_id = self.nodes[parent_id as usize].children[child_idx];
        let is_leaf = self.nodes[left_id as usize].is_leaf;

        let mut right = if is_leaf {
            BTreeNode::new_leaf(max_keys)
        } else {
            BTreeNode::new_internal(max_keys)
        };

        let (mid_key, mid_val) = {
            let left = &mut self.nodes[left_id as usize];
            right.keys.extend_from_slice(&left.keys[t..]);
            right.values.extend_from_slice(&left.values[t..]);
            let mk = left.keys[t - 1];
            let mv = left.values[t - 1];
            left.keys.truncate(t - 1);
            left.values.truncate(t - 1);
            if !is_leaf {
                right.children.extend_from_slice(&left.children[t..]);
                left.children.truncate(t);
            }
            (mk, mv)
        };

        let right_id = self.alloc_node(right);
        self.recompute_size(left_id);
        self.recompute_size(right_id);

        let parent = &mut self.nodes[parent_id as usize];
        parent.keys.insert(child_idx, mid_key);
        parent.values.insert(child_idx, mid_val);
        parent.children.insert(child_idx + 1, right_id);
    }

    fn insert_nonfull(&mut self, mut nid: NodeId, key: K, value: u32) {
        let max_keys = self.max_keys();
        loop {
            self.nodes[nid as usize].subtree_size += 1;
            let is_leaf = self.nodes[nid as usize].is_leaf;
            let pos = entry_insert_pos(&self.nodes[nid as usize], key, value);
            if is_leaf {
                let node = &mut self.nodes[nid as usize];
                node.keys.insert(pos, key);
                node.values.insert(pos, value);
                return;
            }
            let mut child_idx = pos;
            let child_id = self.nodes[nid as usize].children[child_idx];
            if self.nodes[child_id as usize].keys.len() == max_keys {
                self.split_child(nid, child_idx);
                let sep = (
                    self.nodes[nid as usize].keys[child_idx],
                    self.nodes[nid as usize].values[child_idx],
                );
                if (key, value) > sep {
                    child_idx += 1;
                }
            }
            nid = self.nodes[nid as usize].children[child_idx];
        }
    }

    fn remove_one(&mut self, key: K, value: Option<u32>) -> bool {
        if self.root == NULL_NODE {
            return false;
        }
        let target_val = match value {
            Some(v) => v,
            None => match self.find_first_value(key) {
                Some(v) => v,
                None => return false,
            },
        };
        let removed = self.remove_from(self.root, key, target_val);
        if removed {
            let root = &self.nodes[self.root as usize];
            if root.keys.is_empty() {
                let old_root = self.root;
                self.root = if root.is_leaf {
                    NULL_NODE
                } else {
                    root.children[0]
                };
                self.free_node(old_root);
            }
        }
        removed
    }

    fn find_first_value(&self, key: K) -> Option<u32> {
        let mut nid = self.root;
        let mut best: Option<u32> = None;
        while nid != NULL_NODE {
            let node = &self.nodes[nid as usize];
            let pos = node.keys.partition_point(|&k| k < key);
            if pos < node.keys.len() && node.keys[pos] == key {
                best = Some(node.values[pos]);
            }
            if node.is_leaf {
                break;
            }
            nid = node.children[pos];
        }
        best
    }

    fn remove_from(&mut self, nid: NodeId, key: K, value: u32) -> bool {
        let pos = entry_lower_bound(&self.nodes[nid as usize], key, value);
        let found_here = pos < self.nodes[nid as usize].keys.len()
            && self.nodes[nid as usize].keys[pos] == key
            && self.nodes[nid as usize].values[pos] == value;

        if found_here {
            if self.nodes[nid as usize].is_leaf {
                let node = &mut self.nodes[nid as usize];
                node.keys.remove(pos);
                node.values.remove(pos);
                node.subtree_size -= 1;
                return true;
            }
            return self.remove_from_internal(nid, pos, key, value);
        }

        if self.nodes[nid as usize].is_leaf {
            return false;
        }

        let mut child_idx = pos;
        let child_id = self.nodes[nid as usize].children[child_idx];
        if self.nodes[child_id as usize].keys.len() < self.min_degree {
            child_idx = self.ensure_child_has_t_keys(nid, child_idx);
        }
        let target_child = self.nodes[nid as usize].children[child_idx];
        let removed = self.remove_from(target_child, key, value);
        if removed {
            self.nodes[nid as usize].subtree_size -= 1;
        }
        removed
    }

    fn remove_from_internal(&mut self, nid: NodeId, idx: usize, key: K, value: u32) -> bool {
        let left_id = self.nodes[nid as usize].children[idx];
        let right_id = self.nodes[nid as usize].children[idx + 1];
        if self.nodes[left_id as usize].keys.len() >= self.min_degree {
            let (pk, pv) = self.max_entry(left_id);
            self.nodes[nid as usize].keys[idx] = pk;
            self.nodes[nid as usize].values[idx] = pv;
            let removed = self.remove_from(left_id, pk, pv);
            if removed {
                self.nodes[nid as usize].subtree_size -= 1;
            }
            return removed;
        }
        if self.nodes[right_id as usize].keys.len() >= self.min_degree {
            let (sk, sv) = self.min_entry(right_id);
            self.nodes[nid as usize].keys[idx] = sk;
            self.nodes[nid as usize].values[idx] = sv;
            let removed = self.remove_from(right_id, sk, sv);
            if removed {
                self.nodes[nid as usize].subtree_size -= 1;
            }
            return removed;
        }
        self.merge_children(nid, idx);
        let merged_id = self.nodes[nid as usize].children[idx];
        let removed = self.remove_from(merged_id, key, value);
        if removed {
            self.nodes[nid as usize].subtree_size -= 1;
        }
        removed
    }

    fn ensure_child_has_t_keys(&mut self, nid: NodeId, idx: usize) -> usize {
        let num_children = self.nodes[nid as usize].children.len();
        if idx > 0 {
            let left_sib = self.nodes[nid as usize].children[idx - 1];
            if self.nodes[left_sib as usize].keys.len() >= self.min_degree {
                self.borrow_from_prev(nid, idx);
                return idx;
            }
        }
        if idx + 1 < num_children {
            let right_sib = self.nodes[nid as usize].children[idx + 1];
            if self.nodes[right_sib as usize].keys.len() >= self.min_degree {
                self.borrow_from_next(nid, idx);
                return idx;
            }
        }
        if idx + 1 < num_children {
            self.merge_children(nid, idx);
            idx
        } else {
            self.merge_children(nid, idx - 1);
            idx - 1
        }
    }

    fn borrow_from_prev(&mut self, nid: NodeId, idx: usize) {
        let child_id = self.nodes[nid as usize].children[idx];
        let sib_id = self.nodes[nid as usize].children[idx - 1];
        let sep_k = self.nodes[nid as usize].keys[idx - 1];
        let sep_v = self.nodes[nid as usize].values[idx - 1];

        let (moved_k, moved_v, moved_child) = {
            let sib = &mut self.nodes[sib_id as usize];
            let mk = sib.keys.pop().expect("non-empty sibling");
            let mv = sib.values.pop().expect("non-empty sibling");
            let mc = if sib.is_leaf {
                None
            } else {
                Some(sib.children.pop().expect("non-empty children"))
            };
            (mk, mv, mc)
        };
        let moved_sub = moved_child
            .map(|c| self.nodes[c as usize].subtree_size)
            .unwrap_or(0);
        self.nodes[sib_id as usize].subtree_size -= 1 + moved_sub;

        self.nodes[nid as usize].keys[idx - 1] = moved_k;
        self.nodes[nid as usize].values[idx - 1] = moved_v;

        let child = &mut self.nodes[child_id as usize];
        child.keys.insert(0, sep_k);
        child.values.insert(0, sep_v);
        if let Some(mc) = moved_child {
            child.children.insert(0, mc);
        }
        child.subtree_size += 1 + moved_sub;
    }

    fn borrow_from_next(&mut self, nid: NodeId, idx: usize) {
        let child_id = self.nodes[nid as usize].children[idx];
        let sib_id = self.nodes[nid as usize].children[idx + 1];
        let sep_k = self.nodes[nid as usize].keys[idx];
        let sep_v = self.nodes[nid as usize].values[idx];

        let (moved_k, moved_v, moved_child) = {
            let sib = &mut self.nodes[sib_id as usize];
            let mk = sib.keys.remove(0);
            let mv = sib.values.remove(0);
            let mc = if sib.is_leaf {
                None
            } else {
                Some(sib.children.remove(0))
            };
            (mk, mv, mc)
        };
        let moved_sub = moved_child
            .map(|c| self.nodes[c as usize].subtree_size)
            .unwrap_or(0);
        self.nodes[sib_id as usize].subtree_size -= 1 + moved_sub;

        self.nodes[nid as usize].keys[idx] = moved_k;
        self.nodes[nid as usize].values[idx] = moved_v;

        let child = &mut self.nodes[child_id as usize];
        child.keys.push(sep_k);
        child.values.push(sep_v);
        if let Some(mc) = moved_child {
            child.children.push(mc);
        }
        child.subtree_size += 1 + moved_sub;
    }

    fn merge_children(&mut self, nid: NodeId, idx: usize) {
        let left_id = self.nodes[nid as usize].children[idx];
        let right_id = self.nodes[nid as usize].children.remove(idx + 1);
        let sep_k = self.nodes[nid as usize].keys.remove(idx);
        let sep_v = self.nodes[nid as usize].values.remove(idx);

        let right_keys = self.nodes[right_id as usize].keys.clone();
        let right_vals = self.nodes[right_id as usize].values.clone();
        let right_children = self.nodes[right_id as usize].children.clone();
        let right_sub = self.nodes[right_id as usize].subtree_size;

        let left = &mut self.nodes[left_id as usize];
        left.keys.push(sep_k);
        left.values.push(sep_v);
        left.keys.extend_from_slice(&right_keys);
        left.values.extend_from_slice(&right_vals);
        if !left.is_leaf {
            left.children.extend_from_slice(&right_children);
        }
        left.subtree_size += 1 + right_sub;
        self.free_node(right_id);
    }

    fn min_entry(&self, mut nid: NodeId) -> (K, u32) {
        while !self.nodes[nid as usize].is_leaf {
            nid = self.nodes[nid as usize].children[0];
        }
        let node = &self.nodes[nid as usize];
        (node.keys[0], node.values[0])
    }

    fn max_entry(&self, mut nid: NodeId) -> (K, u32) {
        while !self.nodes[nid as usize].is_leaf {
            nid = *self.nodes[nid as usize].children.last().expect("child");
        }
        let node = &self.nodes[nid as usize];
        let last = node.keys.len() - 1;
        (node.keys[last], node.values[last])
    }

    /// Returns all `(key, value)` entries in sorted order.
    pub fn entries(&self) -> Vec<(K, u32)> {
        let mut out = Vec::with_capacity(self.len());
        if self.root != NULL_NODE {
            self.collect_inorder(self.root, &mut out);
        }
        out
    }

    fn collect_inorder(&self, nid: NodeId, out: &mut Vec<(K, u32)>) {
        let node = &self.nodes[nid as usize];
        for i in 0..node.keys.len() {
            if !node.is_leaf {
                self.collect_inorder(node.children[i], out);
            }
            out.push((node.keys[i], node.values[i]));
        }
        if !node.is_leaf {
            self.collect_inorder(*node.children.last().expect("last child"), out);
        }
    }

    fn collect_range(&self, nid: NodeId, low: K, high: K, out: &mut Vec<(K, u32)>) {
        let node = &self.nodes[nid as usize];
        let start = node.keys.partition_point(|&k| k < low);
        for i in start..node.keys.len() {
            if !node.is_leaf {
                self.collect_range(node.children[i], low, high, out);
            }
            let k = node.keys[i];
            if k > high {
                return;
            }
            out.push((k, node.values[i]));
        }
        if !node.is_leaf {
            self.collect_range(*node.children.last().expect("last child"), low, high, out);
        }
    }

    /// Verifies sorted order, node occupancy bounds, uniform leaf depth, and exact `subtree_size`.
    pub fn verify_invariants(&self) -> Result<(), TreeError> {
        if self.root == NULL_NODE {
            return Ok(());
        }
        let mut leaf_depth: Option<u32> = None;
        let mut prev: Option<(K, u32)> = None;
        let _ = self.check_node(self.root, 0, true, &mut leaf_depth, &mut prev)?;
        Ok(())
    }

    fn check_node(
        &self,
        nid: NodeId,
        depth: u32,
        is_root: bool,
        leaf_depth: &mut Option<u32>,
        prev: &mut Option<(K, u32)>,
    ) -> Result<u32, TreeError> {
        let node = &self.nodes[nid as usize];
        let klen = node.keys.len();
        if klen > self.max_keys() || (!is_root && klen < self.min_keys()) {
            return Err(TreeError::InvalidParameter(format!(
                "BTree occupancy violation at node {nid}: {klen} keys (allowed {}..={})",
                if is_root { 0 } else { self.min_keys() },
                self.max_keys()
            )));
        }
        if node.is_leaf {
            if let Some(ld) = *leaf_depth {
                if ld != depth {
                    return Err(TreeError::InvalidParameter(
                        "BTree leaf depth mismatch".to_string(),
                    ));
                }
            } else {
                *leaf_depth = Some(depth);
            }
        } else if node.children.len() != klen + 1 {
            return Err(TreeError::InvalidParameter(
                "BTree internal child count mismatch".to_string(),
            ));
        }
        let mut total = klen as u32;
        for i in 0..klen {
            if !node.is_leaf {
                total += self.check_node(node.children[i], depth + 1, false, leaf_depth, prev)?;
            }
            let cur = (node.keys[i], node.values[i]);
            if let Some(p) = *prev
                && cur < p
            {
                return Err(TreeError::InvalidParameter(
                    "BTree sort-order violation".to_string(),
                ));
            }
            *prev = Some(cur);
        }
        if !node.is_leaf {
            let last_c = *node.children.last().expect("child");
            total += self.check_node(last_c, depth + 1, false, leaf_depth, prev)?;
        }
        if total != node.subtree_size {
            return Err(TreeError::InvalidParameter(format!(
                "BTree subtree_size mismatch at node {nid}: stored {} vs computed {total}",
                node.subtree_size
            )));
        }
        Ok(total)
    }
}

impl<K: Copy + Ord> OrderedIndex<K> for BTree<K> {
    fn len(&self) -> usize {
        if self.root == NULL_NODE {
            0
        } else {
            self.nodes[self.root as usize].subtree_size as usize
        }
    }

    fn contains(&self, key: K) -> bool {
        let mut nid = self.root;
        while nid != NULL_NODE {
            let node = &self.nodes[nid as usize];
            let pos = node.keys.partition_point(|&k| k < key);
            if pos < node.keys.len() && node.keys[pos] == key {
                return true;
            }
            if node.is_leaf {
                return false;
            }
            nid = node.children[pos];
        }
        false
    }

    fn rank(&self, key: K) -> usize {
        let mut nid = self.root;
        let mut total = 0usize;
        while nid != NULL_NODE {
            let node = &self.nodes[nid as usize];
            let pos = node.keys.partition_point(|&k| k < key);
            total += pos;
            if node.is_leaf {
                break;
            }
            for &cid in &node.children[..pos] {
                total += self.nodes[cid as usize].subtree_size as usize;
            }
            nid = node.children[pos];
        }
        total
    }

    fn select(&self, mut index: usize) -> Result<(K, u32), TreeError> {
        let n = self.len();
        if index >= n {
            return Err(TreeError::InvalidParameter(format!(
                "select index {index} out of range for length {n}"
            )));
        }
        let mut nid = self.root;
        loop {
            let node = &self.nodes[nid as usize];
            if node.is_leaf {
                return Ok((node.keys[index], node.values[index]));
            }
            let mut descended = false;
            for i in 0..node.keys.len() {
                let left_sz = self.nodes[node.children[i] as usize].subtree_size as usize;
                if index < left_sz {
                    nid = node.children[i];
                    descended = true;
                    break;
                }
                index -= left_sz;
                if index == 0 {
                    return Ok((node.keys[i], node.values[i]));
                }
                index -= 1;
            }
            if !descended {
                nid = *node.children.last().expect("last child");
            }
        }
    }

    fn predecessor(&self, key: K) -> Option<(K, u32)> {
        let r = self.rank(key);
        if r == 0 {
            None
        } else {
            self.select(r - 1).ok()
        }
    }

    fn successor(&self, key: K) -> Option<(K, u32)> {
        let mut nid = self.root;
        let mut best: Option<(K, u32)> = None;
        while nid != NULL_NODE {
            let node = &self.nodes[nid as usize];
            let pos = node.keys.partition_point(|&k| k <= key);
            if pos < node.keys.len() {
                best = Some((node.keys[pos], node.values[pos]));
            }
            if node.is_leaf {
                break;
            }
            nid = node.children[pos];
        }
        best
    }

    fn range_scan(&self, low: K, high: K) -> Result<Vec<(K, u32)>, TreeError> {
        if low > high {
            return Err(TreeError::InvalidParameter(
                "range_scan lower bound exceeds upper bound".to_string(),
            ));
        }
        let mut out = Vec::new();
        if self.root != NULL_NODE {
            self.collect_range(self.root, low, high, &mut out);
        }
        Ok(out)
    }
}

impl BTree<OrderedF64> {
    /// Exports a breadth-first structural snapshot of this float-keyed B-tree.
    pub fn structure(&self) -> BTreeStructure {
        if self.root == NULL_NODE {
            return BTreeStructure {
                n_entries: 0,
                n_nodes: 0,
                order: self.order(),
                height: 0,
                parent: Vec::new(),
                depth: Vec::new(),
                key_counts: Vec::new(),
                subtree_sizes: Vec::new(),
                min_keys: Vec::new(),
                max_keys: Vec::new(),
            };
        }
        let mut queue = VecDeque::new();
        queue.push_back((self.root, NULL_NODE, 0u32));
        let mut parent = Vec::new();
        let mut depth = Vec::new();
        let mut key_counts = Vec::new();
        let mut subtree_sizes = Vec::new();
        let mut min_keys = Vec::new();
        let mut max_keys = Vec::new();

        while let Some((nid, par_bfs, d)) = queue.pop_front() {
            let bfs_id = parent.len() as NodeId;
            let node = &self.nodes[nid as usize];
            parent.push(par_bfs);
            depth.push(d);
            key_counts.push(node.keys.len() as u32);
            subtree_sizes.push(node.subtree_size);
            if let (Some(lo), Some(hi)) = (node.keys.first(), node.keys.last()) {
                min_keys.push(lo.0);
                max_keys.push(hi.0);
            } else {
                min_keys.push(f64::NAN);
                max_keys.push(f64::NAN);
            }
            if !node.is_leaf {
                for &cid in &node.children {
                    queue.push_back((cid, bfs_id, d + 1));
                }
            }
        }
        BTreeStructure {
            n_entries: self.len(),
            n_nodes: parent.len(),
            order: self.order(),
            height: self.height(),
            parent,
            depth,
            key_counts,
            subtree_sizes,
            min_keys,
            max_keys,
        }
    }
}

fn entry_insert_pos<K: Copy + Ord>(node: &BTreeNode<K>, key: K, value: u32) -> usize {
    let mut lo = 0usize;
    let mut hi = node.keys.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if (node.keys[mid], node.values[mid]) <= (key, value) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

fn entry_lower_bound<K: Copy + Ord>(node: &BTreeNode<K>, key: K, value: u32) -> usize {
    let mut lo = 0usize;
    let mut hi = node.keys.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if (node.keys[mid], node.values[mid]) < (key, value) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

// ---------------------------------------------------------------------------
// Morton (Z-order) and Hilbert space-filling curve keys + dynamic SpatialBTree
// ---------------------------------------------------------------------------

fn part1by1(x: u32) -> u64 {
    let mut v = u64::from(x);
    v = (v | (v << 16)) & 0x0000_FFFF_0000_FFFF;
    v = (v | (v << 8)) & 0x00FF_00FF_00FF_00FF;
    v = (v | (v << 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    v = (v | (v << 2)) & 0x3333_3333_3333_3333;
    (v | (v << 1)) & 0x5555_5555_5555_5555
}

fn compact1by1(mut v: u64) -> u32 {
    v &= 0x5555_5555_5555_5555;
    v = (v ^ (v >> 1)) & 0x3333_3333_3333_3333;
    v = (v ^ (v >> 2)) & 0x0F0F_0F0F_0F0F_0F0F;
    v = (v ^ (v >> 4)) & 0x00FF_00FF_00FF_00FF;
    v = (v ^ (v >> 8)) & 0x0000_FFFF_0000_FFFF;
    ((v ^ (v >> 16)) & 0x0000_0000_FFFF_FFFF) as u32
}

fn part1by2(x: u32) -> u64 {
    let mut v = u64::from(x & 0x001F_FFFF);
    v = (v | (v << 32)) & 0x001F_0000_0000_FFFF;
    v = (v | (v << 16)) & 0x001F_0000_FF00_00FF;
    v = (v | (v << 8)) & 0x100F_00F0_0F00_F00F;
    v = (v | (v << 4)) & 0x10C3_0C30_C30C_30C3;
    (v | (v << 2)) & 0x1249_2492_4924_9249
}

fn compact1by2(mut v: u64) -> u32 {
    v &= 0x1249_2492_4924_9249;
    v = (v ^ (v >> 2)) & 0x10C3_0C30_C30C_30C3;
    v = (v ^ (v >> 4)) & 0x100F_00F0_0F00_F00F;
    v = (v ^ (v >> 8)) & 0x001F_0000_FF00_00FF;
    v = (v ^ (v >> 16)) & 0x001F_0000_0000_FFFF;
    ((v ^ (v >> 32)) & 0x001F_FFFF) as u32
}

/// Encodes 2D unsigned 32-bit grid coordinates `(x, y)` into a 64-bit Morton (Z-order) key.
#[inline]
pub fn morton_encode_2d(x: u32, y: u32) -> u64 {
    part1by1(x) | (part1by1(y) << 1)
}

/// Decodes a 64-bit 2D Morton key back into `(x, y)` grid coordinates.
#[inline]
pub fn morton_decode_2d(code: u64) -> (u32, u32) {
    (compact1by1(code), compact1by1(code >> 1))
}

/// Encodes 3D 21-bit unsigned grid coordinates `(x, y, z)` into a 63-bit Morton (Z-order) key.
#[inline]
pub fn morton_encode_3d(x: u32, y: u32, z: u32) -> u64 {
    part1by2(x) | (part1by2(y) << 1) | (part1by2(z) << 2)
}

/// Decodes a 3D Morton key back into 21-bit `(x, y, z)` grid coordinates.
#[inline]
pub fn morton_decode_3d(code: u64) -> (u32, u32, u32) {
    (
        compact1by2(code),
        compact1by2(code >> 1),
        compact1by2(code >> 2),
    )
}

fn hilbert_rot(n: u32, x: &mut u32, y: &mut u32, rx: u32, ry: u32) {
    if ry == 0 {
        if rx == 1 {
            *x = n - 1 - *x;
            *y = n - 1 - *y;
        }
        std::mem::swap(x, y);
    }
}

/// Encodes 2D grid coordinates `(x, y)` in $[0, 2^{\text{bits}})$ to a Hilbert curve index.
pub fn hilbert_encode_2d(mut x: u32, mut y: u32, bits: u32) -> Result<u64, TreeError> {
    if bits == 0 || bits > 31 {
        return Err(TreeError::InvalidParameter(format!(
            "hilbert bits must be in 1..=31, got {bits}"
        )));
    }
    let limit = 1u32 << bits;
    if x >= limit || y >= limit {
        return Err(TreeError::InvalidParameter(format!(
            "coordinates ({x}, {y}) out of range for {bits}-bit Hilbert grid"
        )));
    }
    let mut d = 0u64;
    let mut s = limit >> 1;
    while s > 0 {
        let rx = u32::from((x & s) != 0);
        let ry = u32::from((y & s) != 0);
        d += u64::from(s) * u64::from(s) * u64::from((3 * rx) ^ ry);
        hilbert_rot(limit, &mut x, &mut y, rx, ry);
        s >>= 1;
    }
    Ok(d)
}

/// Decodes a 2D Hilbert curve index back into `(x, y)` in $[0, 2^{\text{bits}})$.
pub fn hilbert_decode_2d(code: u64, bits: u32) -> Result<(u32, u32), TreeError> {
    if bits == 0 || bits > 31 {
        return Err(TreeError::InvalidParameter(format!(
            "hilbert bits must be in 1..=31, got {bits}"
        )));
    }
    let max_code = 1u64 << (2 * bits);
    if code >= max_code {
        return Err(TreeError::InvalidParameter(format!(
            "Hilbert code {code} out of range for {bits}-bit grid"
        )));
    }
    let mut t = code;
    let mut x = 0u32;
    let mut y = 0u32;
    let mut s = 1u32;
    let limit = 1u32 << bits;
    while s < limit {
        let rx = ((t >> 1) & 1) as u32;
        let ry = ((t ^ u64::from(rx)) & 1) as u32;
        hilbert_rot(s, &mut x, &mut y, rx, ry);
        x += s * rx;
        y += s * ry;
        t >>= 2;
        s <<= 1;
    }
    Ok((x, y))
}

fn quantize_coord(val: f64, lo: f64, hi: f64, max_grid: u32) -> u32 {
    if hi <= lo {
        return 0;
    }
    let frac = ((val - lo) / (hi - lo)).clamp(0.0, 1.0);
    (frac * f64::from(max_grid)).round() as u32
}

/// Dynamic 2D spatial index backed by a Morton-keyed arena [`BTree<u64>`].
///
/// Maps planar points within a fixed domain box `[min, max]` to 64-bit Morton (Z-order)
/// keys, supporting streaming `insert`, `remove`, and exact axis-aligned `query_box`
/// searches via Morton bounding-interval scans and exact coordinate filtering.
#[derive(Debug, Clone)]
pub struct SpatialBTree {
    bounds_min: [f64; 2],
    bounds_max: [f64; 2],
    tree: BTree<u64>,
    coords: Vec<Option<[f64; 2]>>,
    keys: Vec<u64>,
}

impl SpatialBTree {
    /// Builds a dynamic 2D Morton-keyed spatial B-tree over initial points.
    pub fn build(
        points: &[[f64; 2]],
        bounds: Option<([f64; 2], [f64; 2])>,
        order: usize,
    ) -> Result<Self, TreeError> {
        for &[x, y] in points {
            if !x.is_finite() || !y.is_finite() {
                return Err(TreeError::NonFiniteValue(
                    "coordinates must be finite".to_string(),
                ));
            }
        }
        let (bmin, bmax) = match bounds {
            Some((lo, hi)) => {
                if !lo[0].is_finite()
                    || !lo[1].is_finite()
                    || !hi[0].is_finite()
                    || !hi[1].is_finite()
                    || lo[0] > hi[0]
                    || lo[1] > hi[1]
                {
                    return Err(TreeError::InvalidParameter(
                        "invalid spatial domain bounds".to_string(),
                    ));
                }
                (lo, hi)
            }
            None => infer_bounds_2d(points),
        };
        let mut entries = Vec::with_capacity(points.len());
        let mut coords = Vec::with_capacity(points.len());
        let mut keys = Vec::with_capacity(points.len());
        for (i, &pt) in points.iter().enumerate() {
            let code = encode_point_2d(pt, bmin, bmax);
            entries.push((code, i as u32));
            coords.push(Some(pt));
            keys.push(code);
        }
        let tree = BTree::bulk_load(&entries, order)?;
        Ok(Self {
            bounds_min: bmin,
            bounds_max: bmax,
            tree,
            coords,
            keys,
        })
    }

    /// Number of active points stored in the index.
    pub fn len(&self) -> usize {
        self.tree.len()
    }

    /// Returns `true` when zero active points remain.
    pub fn is_empty(&self) -> bool {
        self.tree.is_empty()
    }

    /// Configured B-tree branching order.
    pub fn order(&self) -> usize {
        self.tree.order()
    }

    /// Domain bounds `(min, max)` used for Morton quantization.
    pub fn bounds(&self) -> ([f64; 2], [f64; 2]) {
        (self.bounds_min, self.bounds_max)
    }

    /// Number of active nodes in the backing B-tree arena.
    pub fn num_nodes(&self) -> usize {
        self.tree.num_nodes()
    }

    /// Height of the backing B-tree.
    pub fn height(&self) -> u32 {
        self.tree.height()
    }

    /// Returns `(active_ids, active_coords)` in ascending point-ID order.
    pub fn active_points(&self) -> (Vec<u32>, Vec<[f64; 2]>) {
        let mut ids = Vec::with_capacity(self.len());
        let mut pts = Vec::with_capacity(self.len());
        for (i, slot) in self.coords.iter().enumerate() {
            if let Some(pt) = *slot {
                ids.push(i as u32);
                pts.push(pt);
            }
        }
        (ids, pts)
    }

    /// Atomically validates and inserts one or more planar points, returning assigned IDs.
    pub fn insert(&mut self, points: &[[f64; 2]]) -> Result<Vec<u32>, TreeError> {
        for &[x, y] in points {
            if !x.is_finite() || !y.is_finite() {
                return Err(TreeError::NonFiniteValue(
                    "coordinates must be finite".to_string(),
                ));
            }
        }
        let mut ids = Vec::with_capacity(points.len());
        for &pt in points {
            let id = self.coords.len() as u32;
            let code = encode_point_2d(pt, self.bounds_min, self.bounds_max);
            self.tree.insert(&[(code, id)]);
            self.coords.push(Some(pt));
            self.keys.push(code);
            ids.push(id);
        }
        Ok(ids)
    }

    /// Removes one or more point identifiers, returning a per-item removal mask.
    pub fn remove(&mut self, point_ids: &[u32]) -> Vec<bool> {
        point_ids
            .iter()
            .map(|&pid| {
                let idx = pid as usize;
                if idx >= self.coords.len() || self.coords[idx].is_none() {
                    return false;
                }
                let code = self.keys[idx];
                let removed = self.tree.remove(&[(code, Some(pid))])[0];
                if removed {
                    self.coords[idx] = None;
                }
                removed
            })
            .collect()
    }

    /// Evaluates one or more closed rectangular range queries, returning CSR `(indptr, indices)`.
    pub fn query_box(
        &self,
        lows: &[[f64; 2]],
        highs: &[[f64; 2]],
    ) -> Result<(Vec<usize>, Vec<u32>), TreeError> {
        if lows.len() != highs.len() {
            return Err(TreeError::InvalidParameter(
                "lows and highs must have equal length".to_string(),
            ));
        }
        let mut indptr = Vec::with_capacity(lows.len() + 1);
        indptr.push(0);
        let mut indices = Vec::new();
        for (&lo, &hi) in lows.iter().zip(highs.iter()) {
            let hits = self.query_box_one(lo, hi)?;
            indices.extend_from_slice(&hits);
            indptr.push(indices.len());
        }
        Ok((indptr, indices))
    }

    fn query_box_one(&self, low: [f64; 2], high: [f64; 2]) -> Result<Vec<u32>, TreeError> {
        if !low[0].is_finite()
            || !low[1].is_finite()
            || !high[0].is_finite()
            || !high[1].is_finite()
        {
            return Err(TreeError::NonFiniteValue(
                "coordinates must be finite".to_string(),
            ));
        }
        if low[0] > high[0] || low[1] > high[1] {
            return Err(TreeError::InvalidParameter(
                "box lower corner exceeds upper corner".to_string(),
            ));
        }
        let qx0 = quantize_coord(low[0], self.bounds_min[0], self.bounds_max[0], u32::MAX);
        let qy0 = quantize_coord(low[1], self.bounds_min[1], self.bounds_max[1], u32::MAX);
        let qx1 = quantize_coord(high[0], self.bounds_min[0], self.bounds_max[0], u32::MAX);
        let qy1 = quantize_coord(high[1], self.bounds_min[1], self.bounds_max[1], u32::MAX);
        let mut z_ranges = Vec::new();
        decompose_morton_box(qx0, qy0, qx1, qy1, 4, &mut z_ranges);
        let mut hits = Vec::new();
        for (c_lo, c_hi) in z_ranges {
            let candidates = self.tree.range_scan(c_lo, c_hi)?;
            for (_, pid) in candidates {
                if let Some([x, y]) = self.coords[pid as usize]
                    && x >= low[0]
                    && x <= high[0]
                    && y >= low[1]
                    && y <= high[1]
                {
                    hits.push(pid);
                }
            }
        }
        hits.sort_unstable();
        Ok(hits)
    }
}

fn infer_bounds_2d(points: &[[f64; 2]]) -> ([f64; 2], [f64; 2]) {
    if points.is_empty() {
        return ([0.0, 0.0], [1.0, 1.0]);
    }
    let mut lo = points[0];
    let mut hi = points[0];
    for &[x, y] in &points[1..] {
        lo[0] = lo[0].min(x);
        lo[1] = lo[1].min(y);
        hi[0] = hi[0].max(x);
        hi[1] = hi[1].max(y);
    }
    // Pad slightly so streaming insertions near the boundary remain distinct.
    let dx = (hi[0] - lo[0]).max(1.0) * 0.05;
    let dy = (hi[1] - lo[1]).max(1.0) * 0.05;
    ([lo[0] - dx, lo[1] - dy], [hi[0] + dx, hi[1] + dy])
}

fn encode_point_2d(pt: [f64; 2], lo: [f64; 2], hi: [f64; 2]) -> u64 {
    let qx = quantize_coord(pt[0], lo[0], hi[0], u32::MAX);
    let qy = quantize_coord(pt[1], lo[1], hi[1], u32::MAX);
    morton_encode_2d(qx, qy)
}

/// Decomposes an integer grid rectangle into up to `2^depth` disjoint Morton Z-order intervals
/// by splitting along the highest differing coordinate bit (Eliminating large Z-order jumps).
fn decompose_morton_box(x0: u32, y0: u32, x1: u32, y1: u32, depth: u32, out: &mut Vec<(u64, u64)>) {
    let diff_x = x0 ^ x1;
    let diff_y = y0 ^ y1;
    if depth == 0 || (diff_x == 0 && diff_y == 0) {
        out.push((morton_encode_2d(x0, y0), morton_encode_2d(x1, y1)));
        return;
    }
    let bx = if diff_x == 0 {
        0
    } else {
        32 - diff_x.leading_zeros()
    };
    let by = if diff_y == 0 {
        0
    } else {
        32 - diff_y.leading_zeros()
    };
    if by >= bx {
        let bit = 1u32 << (by - 1);
        let mid = y1 & !(bit - 1);
        decompose_morton_box(x0, y0, x1, mid - 1, depth - 1, out);
        decompose_morton_box(x0, mid, x1, y1, depth - 1, out);
    } else {
        let bit = 1u32 << (bx - 1);
        let mid = x1 & !(bit - 1);
        decompose_morton_box(x0, y0, mid - 1, y1, depth - 1, out);
        decompose_morton_box(mid, y0, x1, y1, depth - 1, out);
    }
}
