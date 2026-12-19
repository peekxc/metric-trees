"""Contains the top-level public API for `spatial_trees`."""

from __future__ import annotations

import importlib.metadata
import sys

try:
    __version__ = importlib.metadata.version("spatial-trees")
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
from .greedy_tree import GreedyTree, greedy_permutation
from .kdtree import KdTree
from .metrics import Minkowski, MutualReachability
from .mst import mst, prim_mst
from .quadtree import (
    Cauchy,
    Gaussian,
    InverseDistance,
    InverseSquare,
    Laplace,
    Logarithmic,
    Matern32,
    QuadTree,
    ScalarCauchy,
)
from .segment_tree import IntervalTree, SegmentTree, union_area_2d, union_perimeter_2d
from .split_tree import SplitTree
from .types import (
    BarnesHutResult,
    BTreeStructure,
    ClosestPairsResult,
    CoverTreeStructure,
    DiameterResult,
    GreedyPermutation,
    GreedyTreeStructure,
    IntervalTreeStructure,
    KdTreeStructure,
    KnnResult,
    MstResult,
    QuadTreeStructure,
    RadiusGraph,
    SegmentTreeStructure,
    SpannerResult,
    SplitTreeStructure,
    TraversalStats,
)
from .utility import ensure
from .wspd import (
    Wspd,
    approx_diameter,
    approx_mst,
    closest_pair,
    k_closest_pairs,
    t_spanner,
)

if "IPython" in sys.modules:
    register_ipython_display()

__all__ = [
    "__version__",
    "BTree",
    "BTreeStructure",
    "BarnesHutResult",
    "Cauchy",
    "ClosestPairsResult",
    "CoverTree",
    "CoverTreeStructure",
    "DiameterResult",
    "MstResult",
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
    "Laplace",
    "Logarithmic",
    "Matern32",
    "Minkowski",
    "MutualReachability",
    "QuadTree",
    "QuadTreeStructure",
    "RadiusGraph",
    "ScalarCauchy",
    "SegmentTree",
    "SegmentTreeStructure",
    "SpannerResult",
    "SpatialBTree",
    "SplitTree",
    "SplitTreeStructure",
    "TraversalStats",
    "Wspd",
    "approx_diameter",
    "approx_mst",
    "closest_pair",
    "dual_knn",
    "dual_radius_graph",
    "mst",
    "ensure",
    "greedy_permutation",
    "hilbert_decode",
    "hilbert_encode",
    "k_closest_pairs",
    "morton_decode",
    "morton_encode",
    "prim_mst",
    "t_spanner",
    "to_html",
    "to_svg",
    "union_area_2d",
    "union_perimeter_2d",
]
