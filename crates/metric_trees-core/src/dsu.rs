//! Flat disjoint-set union (Union-Find) structure for Dual-Tree Borůvka EMST.

use crate::types::PointId;

/// Arena-backed Union-Find over elements `0..n` using path halving and union by size.
#[derive(Debug, Clone)]
pub struct DisjointSet {
    parent: Vec<PointId>,
    size: Vec<u32>,
    components: usize,
}

impl DisjointSet {
    /// Creates a disjoint-set forest with `n` singleton components `0..n`.
    #[must_use]
    pub fn new(n: usize) -> Self {
        let parent = (0..n as u32).collect();
        let size = vec![1; n];
        Self {
            parent,
            size,
            components: n,
        }
    }

    /// Resets all `n` elements back to singleton components without reallocating.
    pub fn reset(&mut self) {
        for (i, p) in self.parent.iter_mut().enumerate() {
            *p = i as u32;
        }
        self.size.fill(1);
        self.components = self.parent.len();
    }

    /// Returns the total number of elements managed by the structure.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.parent.len()
    }

    /// Returns `true` when the structure manages zero elements.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.parent.is_empty()
    }

    /// Returns the current number of disjoint components.
    #[inline]
    #[must_use]
    pub fn num_components(&self) -> usize {
        self.components
    }

    /// Returns the canonical representative of `x`, applying path halving.
    #[inline]
    pub fn find(&mut self, mut x: PointId) -> PointId {
        while self.parent[x as usize] != x {
            let grand = self.parent[self.parent[x as usize] as usize];
            self.parent[x as usize] = grand;
            x = grand;
        }
        x
    }

    /// Returns the canonical representative of `x` without mutating parent pointers.
    #[inline]
    #[must_use]
    pub fn find_const(&self, mut x: PointId) -> PointId {
        while self.parent[x as usize] != x {
            x = self.parent[x as usize];
        }
        x
    }

    /// Returns the cardinality of the component containing `x`.
    #[inline]
    pub fn component_size(&mut self, x: PointId) -> u32 {
        let root = self.find(x);
        self.size[root as usize]
    }

    /// Merges the components containing `a` and `b`.
    ///
    /// Returns `true` if `a` and `b` belonged to distinct components and were merged,
    /// or `false` if they were already connected.
    #[inline]
    pub fn union(&mut self, a: PointId, b: PointId) -> bool {
        let mut ra = self.find(a);
        let mut rb = self.find(b);
        if ra == rb {
            return false;
        }
        if self.size[ra as usize] < self.size[rb as usize] {
            std::mem::swap(&mut ra, &mut rb);
        }
        self.parent[rb as usize] = ra;
        self.size[ra as usize] += self.size[rb as usize];
        self.components -= 1;
        true
    }

    /// Returns `true` if `a` and `b` currently reside in the same component.
    #[inline]
    pub fn connected(&mut self, a: PointId, b: PointId) -> bool {
        self.find(a) == self.find(b)
    }
}
