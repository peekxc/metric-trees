//! Cache-oblivious van Emde Boas (vEB) and breadth-first tree arena compaction layouts.
//!
//! Given any static rooted tree stored in a contiguous arena, these $O(n)$ layout passes
//! compute a permutation mapping old node IDs to new contiguous arena slots while keeping
//! the root at index `0`. The recursive vEB layout (Prokop 1999; Bender, Demaine, &
//! Farach-Colton 2000) minimizes cache misses along root-to-leaf paths for any unknown
//! cache-line size $B$.

use std::collections::VecDeque;

use crate::types::{NULL_NODE, NodeId, TreeError};

/// Contiguous node ordering strategy for static tree arenas.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TreeLayout {
    /// Standard depth-first preorder layout produced during top-down construction.
    #[default]
    Dfs,
    /// Breadth-first (level-order) contiguous layout.
    Bfs,
    /// Recursive cache-oblivious van Emde Boas (vEB) contiguous layout.
    Veb,
}

impl TreeLayout {
    /// Parses a canonical layout name (`"dfs"`, `"bfs"`, or `"veb"`).
    pub fn from_name(name: &str) -> Result<Self, TreeError> {
        match name {
            "dfs" => Ok(Self::Dfs),
            "bfs" => Ok(Self::Bfs),
            "veb" => Ok(Self::Veb),
            other => Err(TreeError::InvalidParameter(format!(
                "layout must be 'dfs', 'bfs', or 'veb', got '{other}'"
            ))),
        }
    }

    /// Returns the canonical lowercase layout identifier.
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Dfs => "dfs",
            Self::Bfs => "bfs",
            Self::Veb => "veb",
        }
    }
}

/// Computes a breadth-first permutation `new_to_old` starting at `root` (mapped to `0`).
pub fn compute_bfs_order<F>(root: NodeId, n_nodes: usize, mut push_children: F) -> Vec<NodeId>
where
    F: FnMut(NodeId, &mut Vec<NodeId>),
{
    if root == NULL_NODE || n_nodes == 0 {
        return Vec::new();
    }
    let mut order = Vec::with_capacity(n_nodes);
    let mut queue = VecDeque::with_capacity(n_nodes);
    let mut child_buf = Vec::with_capacity(4);
    queue.push_back(root);
    while let Some(u) = queue.pop_front() {
        order.push(u);
        child_buf.clear();
        push_children(u, &mut child_buf);
        for &c in &child_buf {
            if c != NULL_NODE {
                queue.push_back(c);
            }
        }
    }
    order
}

/// Computes a cache-oblivious recursive van Emde Boas permutation `new_to_old` in $O(n)$ time.
///
/// For any subtree of height $h > 0$, splits at relative depth $\lfloor h / 2 \rfloor$,
/// recursively packing the top subtree contiguously followed by each bottom subtree.
pub fn compute_veb_order<F>(root: NodeId, n_nodes: usize, mut push_children: F) -> Vec<NodeId>
where
    F: FnMut(NodeId, &mut Vec<NodeId>),
{
    if root == NULL_NODE || n_nodes == 0 {
        return Vec::new();
    }
    // Collect adjacency lists once so height computation and recursive splits stay O(n).
    let mut children: Vec<Vec<NodeId>> = vec![Vec::new(); n_nodes];
    let mut postorder = Vec::with_capacity(n_nodes);
    let mut stack = vec![(root, false)];
    let mut child_buf = Vec::with_capacity(4);
    while let Some((u, expanded)) = stack.pop() {
        if expanded {
            postorder.push(u);
            continue;
        }
        stack.push((u, true));
        child_buf.clear();
        push_children(u, &mut child_buf);
        let u_idx = u as usize;
        children[u_idx].clear();
        for &c in &child_buf {
            if c != NULL_NODE {
                children[u_idx].push(c);
            }
        }
        for &c in children[u_idx].iter().rev() {
            stack.push((c, false));
        }
    }

    let mut heights = vec![0u32; n_nodes];
    for &u in &postorder {
        let mut h = 0u32;
        for &c in &children[u as usize] {
            h = h.max(heights[c as usize] + 1);
        }
        heights[u as usize] = h;
    }

    let mut order = Vec::with_capacity(n_nodes);
    veb_emit(
        root,
        heights[root as usize],
        &children,
        &heights,
        &mut order,
    );
    order
}

fn veb_emit(
    root: NodeId,
    max_rel_depth: u32,
    children: &[Vec<NodeId>],
    heights: &[u32],
    order: &mut Vec<NodeId>,
) {
    if max_rel_depth == 0 || children[root as usize].is_empty() {
        order.push(root);
        return;
    }
    let top_depth = max_rel_depth / 2;
    // Emit top subtree (relative depth 0..=top_depth) recursively in vEB order.
    veb_emit(root, top_depth, children, heights, order);

    // Collect roots of bottom subtrees (children of nodes at relative depth `top_depth`).
    let mut bottom_roots = Vec::new();
    collect_at_depth(root, 0, top_depth, children, &mut bottom_roots);

    let rem_depth = max_rel_depth - top_depth - 1;
    for b_root in bottom_roots {
        let h_sub = heights[b_root as usize].min(rem_depth);
        veb_emit(b_root, h_sub, children, heights, order);
    }
}

fn collect_at_depth(
    u: NodeId,
    cur_depth: u32,
    target_depth: u32,
    children: &[Vec<NodeId>],
    out: &mut Vec<NodeId>,
) {
    if cur_depth == target_depth {
        out.extend_from_slice(&children[u as usize]);
        return;
    }
    for &c in &children[u as usize] {
        collect_at_depth(c, cur_depth + 1, target_depth, children, out);
    }
}
