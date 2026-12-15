"""Contains the top-level public API for `metric_trees`."""

from __future__ import annotations

import importlib.metadata
import sys

try:
    __version__ = importlib.metadata.version("metric_trees")
except importlib.metadata.PackageNotFoundError:
    __version__ = "0.1.0"

from .btree import (
    BTree,
    SpatialBTree,
    hilbert_decode,
    hilbert_encode,
    morton_decode,
    morton_encode,
)
from .covertree import CoverTree
from .display import register_ipython_display, to_html, to_svg
from .dual_tree import dual_knn, dual_radius_graph
from .emst import emst, mutual_reachability_emst, prim_emst
from .greedy_tree import GreedyTree, greedy_permutation
from .kdtree import KdTree
from .metrics import Minkowski, MutualReachability
from .quadtree import (
    Cauchy,
    Gaussian,
    InverseDistance,
    InverseSquare,
    Logarithmic,
    QuadTree,
)
from .segment_tree import IntervalTree, SegmentTree
from .types import (
    BarnesHutResult,
    BTreeStructure,
    CoverTreeStructure,
    EmstResult,
    GreedyPermutation,
    GreedyTreeStructure,
    IntervalTreeStructure,
    KdTreeStructure,
    KnnResult,
    QuadTreeStructure,
    RadiusGraph,
    SegmentTreeStructure,
    TraversalStats,
)
from .utility import ensure

if "IPython" in sys.modules:
    register_ipython_display()

__all__ = [
    "__version__",
    "BTree",
    "BTreeStructure",
    "BarnesHutResult",
    "Cauchy",
    "CoverTree",
    "CoverTreeStructure",
    "EmstResult",
    "Gaussian",
    "GreedyPermutation",
    "GreedyTree",
    "GreedyTreeStructure",
    "IntervalTree",
    "IntervalTreeStructure",
    "InverseDistance",
    "InverseSquare",
    "KdTree",
    "KdTreeStructure",
    "KnnResult",
    "Logarithmic",
    "Minkowski",
    "MutualReachability",
    "QuadTree",
    "QuadTreeStructure",
    "RadiusGraph",
    "SegmentTree",
    "SegmentTreeStructure",
    "SpatialBTree",
    "TraversalStats",
    "dual_knn",
    "dual_radius_graph",
    "emst",
    "ensure",
    "greedy_permutation",
    "hilbert_decode",
    "hilbert_encode",
    "morton_decode",
    "morton_encode",
    "mutual_reachability_emst",
    "prim_emst",
    "to_html",
    "to_svg",
]
