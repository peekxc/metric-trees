"""Type stubs for the compiled Rust extension `metric_trees._core`."""

import numpy as np
from numpy.typing import NDArray

type KdMetaTuple = tuple[int, int, int, int]
type KdArrayTuple = tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]
type KdStructureTuple = tuple[KdMetaTuple, KdArrayTuple]

type CoverMetaTuple = tuple[int, int, int, float]
type CoverArrayTuple = tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.int64],
    NDArray[np.float64],
]
type CoverStructureTuple = tuple[CoverMetaTuple, CoverArrayTuple]

type QuadMetaTuple = tuple[int, int, int]
type QuadArrayTuple = tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]
type QuadStructureTuple = tuple[QuadMetaTuple, QuadArrayTuple]
type BhStats = tuple[int, int]
type BhConfig = tuple[str, int, float, float]

type SegStructureTuple = tuple[
    tuple[int, int, str],
    tuple[NDArray[np.float64], NDArray[np.float64]],
]
type IntervalStructureTuple = tuple[
    int,
    tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.int64],
        NDArray[np.float64],
    ],
]
type BTreeStructureTuple = tuple[
    tuple[int, int, int, int],
    tuple[
        NDArray[np.int64],
        NDArray[np.int64],
        NDArray[np.int64],
        NDArray[np.int64],
        NDArray[np.float64],
        NDArray[np.float64],
    ],
]

type GreedyMetaTuple = tuple[int, int, int, int]
type GreedyArrayTuple = tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.float64],
]
type GreedyStructureTuple = tuple[GreedyMetaTuple, GreedyArrayTuple]

type StatsTuple = tuple[int, int, int, int]
type ConfigTuple = tuple[str, bool, float, bool]

class _KdTree:
    def __init__(
        self,
        points: NDArray[np.float64],
        metric: str = "euclidean",
        p: float | None = None,
        leaf_size: int = 16,
        split_rule: str = "sliding_midpoint",
    ) -> None: ...
    @property
    def n_points(self) -> int: ...
    @property
    def dim(self) -> int: ...
    @property
    def n_nodes(self) -> int: ...
    @property
    def height(self) -> int: ...
    @property
    def leaf_size(self) -> int: ...
    @property
    def metric(self) -> str: ...
    @property
    def split_rule(self) -> str: ...
    def query_knn(
        self,
        queries: NDArray[np.float64],
        k: int,
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]: ...
    def query_radius(
        self,
        queries: NDArray[np.float64],
        radius: float,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]: ...
    def compact(self, layout: str = "veb") -> None: ...
    def structure(self) -> KdStructureTuple: ...

class _CoverTree:
    def __init__(
        self,
        points: NDArray[np.float64],
        metric: str = "euclidean",
        p: float | None = None,
        base: float = 1.3,
    ) -> None: ...
    @staticmethod
    def from_square(
        matrix: NDArray[np.float64],
        base: float = 1.3,
    ) -> _CoverTree: ...
    @staticmethod
    def from_condensed(
        n_points: int,
        condensed: NDArray[np.float64],
        base: float = 1.3,
    ) -> _CoverTree: ...
    @property
    def n_points(self) -> int: ...
    @property
    def dim(self) -> int: ...
    @property
    def n_nodes(self) -> int: ...
    @property
    def n_arena_nodes(self) -> int: ...
    @property
    def base(self) -> float: ...
    @property
    def metric(self) -> str: ...
    def insert(self, point: NDArray[np.float64]) -> int: ...
    def remove(self, point_id: int) -> None: ...
    def compact(self) -> None: ...
    def verify_invariants(self) -> None: ...
    def query_knn(
        self,
        queries: NDArray[np.float64],
        k: int,
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]: ...
    def query_radius(
        self,
        queries: NDArray[np.float64],
        radius: float,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]: ...
    def structure(self) -> CoverStructureTuple: ...

class _QuadTree:
    def __init__(
        self,
        points: NDArray[np.float64],
        weights: NDArray[np.float64] | None = None,
        leaf_size: int = 8,
        max_depth: int = 32,
    ) -> None: ...
    @property
    def n_points(self) -> int: ...
    @property
    def dim(self) -> int: ...
    @property
    def n_nodes(self) -> int: ...
    @property
    def height(self) -> int: ...
    @property
    def leaf_size(self) -> int: ...
    @property
    def max_depth(self) -> int: ...
    @property
    def metric(self) -> str: ...
    def query_box(
        self,
        min_x: float,
        min_y: float,
        max_x: float,
        max_y: float,
    ) -> NDArray[np.int64]: ...
    def query_knn(
        self,
        queries: NDArray[np.float64],
        k: int,
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]: ...
    def query_radius(
        self,
        queries: NDArray[np.float64],
        radius: float,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]: ...
    def barnes_hut_vector(
        self,
        targets: NDArray[np.float64],
        sources: NDArray[np.float64],
        config: BhConfig,
        self_ids: NDArray[np.int64] | None,
    ) -> tuple[NDArray[np.float64], BhStats]: ...
    def barnes_hut_scalar(
        self,
        targets: NDArray[np.float64],
        sources: NDArray[np.float64],
        config: BhConfig,
        self_ids: NDArray[np.int64] | None,
    ) -> tuple[NDArray[np.float64], BhStats]: ...
    def structure(self) -> QuadStructureTuple: ...

def dual_kdtree_knn(
    query_tree: _KdTree,
    ref_tree: _KdTree,
    k: int,
    config: ConfigTuple,
) -> tuple[NDArray[np.int64], NDArray[np.float64], StatsTuple]: ...
def dual_kdtree_radius(
    query_tree: _KdTree,
    ref_tree: _KdTree,
    radius: float,
    config: ConfigTuple,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], StatsTuple]: ...
def dual_kdtree_emst(
    tree: _KdTree,
    config: ConfigTuple,
) -> tuple[NDArray[np.int64], NDArray[np.float64], StatsTuple]: ...
def dual_kdtree_mutual_reachability_emst(
    tree: _KdTree,
    core_distances: NDArray[np.float64],
    config: ConfigTuple,
) -> tuple[NDArray[np.int64], NDArray[np.float64], StatsTuple]: ...
def dual_covertree_knn(
    query_tree: _CoverTree,
    ref_tree: _CoverTree,
    k: int,
    config: ConfigTuple,
) -> tuple[NDArray[np.int64], NDArray[np.float64], StatsTuple]: ...
def dual_covertree_radius(
    query_tree: _CoverTree,
    ref_tree: _CoverTree,
    radius: float,
    config: ConfigTuple,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], StatsTuple]: ...
def dual_covertree_emst(
    tree: _CoverTree,
    config: ConfigTuple,
) -> tuple[NDArray[np.int64], NDArray[np.float64], StatsTuple]: ...
def dual_covertree_mutual_reachability_emst(
    tree: _CoverTree,
    core_distances: NDArray[np.float64],
    config: ConfigTuple,
) -> tuple[NDArray[np.int64], NDArray[np.float64], StatsTuple]: ...
def dual_quadtree_knn(
    query_tree: _QuadTree,
    ref_tree: _QuadTree,
    k: int,
    config: ConfigTuple,
) -> tuple[NDArray[np.int64], NDArray[np.float64], StatsTuple]: ...
def dual_quadtree_radius(
    query_tree: _QuadTree,
    ref_tree: _QuadTree,
    radius: float,
    config: ConfigTuple,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], StatsTuple]: ...
def dual_quadtree_emst(
    tree: _QuadTree,
    config: ConfigTuple,
) -> tuple[NDArray[np.int64], NDArray[np.float64], StatsTuple]: ...
def dual_quadtree_mutual_reachability_emst(
    tree: _QuadTree,
    core_distances: NDArray[np.float64],
    config: ConfigTuple,
) -> tuple[NDArray[np.int64], NDArray[np.float64], StatsTuple]: ...

class _GreedyTree:
    def __init__(
        self,
        points: NDArray[np.float64],
        metric: str = "euclidean",
        p: float | None = None,
        start: int = 0,
        layout: str = "dfs",
    ) -> None: ...
    @staticmethod
    def from_square(
        matrix: NDArray[np.float64],
        start: int = 0,
        layout: str = "dfs",
    ) -> _GreedyTree: ...
    @staticmethod
    def from_condensed(
        n_points: int,
        condensed: NDArray[np.float64],
        start: int = 0,
        layout: str = "dfs",
    ) -> _GreedyTree: ...
    @property
    def n_points(self) -> int: ...
    @property
    def dim(self) -> int: ...
    @property
    def n_nodes(self) -> int: ...
    @property
    def height(self) -> int: ...
    @property
    def metric(self) -> str: ...
    def compact(self, layout: str = "veb") -> None: ...
    def permutation(
        self,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]: ...
    def prefix_net(self, k: int) -> NDArray[np.int64]: ...
    def net_at_radius(self, radius: float) -> NDArray[np.int64]: ...
    def query_knn(
        self,
        queries: NDArray[np.float64],
        k: int = 1,
        eps: float = 0.0,
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]: ...
    def query_radius(
        self,
        queries: NDArray[np.float64],
        radius: float,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]: ...
    def verify_invariants(self) -> None: ...
    def structure(self) -> GreedyStructureTuple: ...

def dual_greedytree_knn(
    query_tree: _GreedyTree,
    ref_tree: _GreedyTree,
    k: int,
    config: ConfigTuple,
) -> tuple[NDArray[np.int64], NDArray[np.float64], StatsTuple]: ...
def dual_greedytree_radius(
    query_tree: _GreedyTree,
    ref_tree: _GreedyTree,
    radius: float,
    config: ConfigTuple,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], StatsTuple]: ...
def dual_greedytree_emst(
    tree: _GreedyTree,
    config: ConfigTuple,
) -> tuple[NDArray[np.int64], NDArray[np.float64], StatsTuple]: ...
def dual_greedytree_mutual_reachability_emst(
    tree: _GreedyTree,
    core_distances: NDArray[np.float64],
    config: ConfigTuple,
) -> tuple[NDArray[np.int64], NDArray[np.float64], StatsTuple]: ...
def prim_coords_emst(
    points: NDArray[np.float64],
    metric: str = "euclidean",
    p: float | None = None,
) -> tuple[NDArray[np.int64], NDArray[np.float64], StatsTuple]: ...
def prim_square_emst(
    matrix: NDArray[np.float64],
) -> tuple[NDArray[np.int64], NDArray[np.float64], StatsTuple]: ...
def prim_condensed_emst(
    n_points: int,
    condensed: NDArray[np.float64],
) -> tuple[NDArray[np.int64], NDArray[np.float64], StatsTuple]: ...

class _SegmentTree:
    def __init__(self, values: NDArray[np.float64], op: str = "sum") -> None: ...
    @property
    def n(self) -> int: ...
    @property
    def op(self) -> str: ...
    def query(self, start: int, end: int) -> tuple[float, int | None]: ...
    def query_batch(
        self,
        ranges: NDArray[np.int64],
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]: ...
    def update_point(self, index: int, value: float) -> None: ...
    def range_add(self, start: int, end: int, delta: float) -> None: ...
    def range_assign(self, start: int, end: int, value: float) -> None: ...
    def to_array(self) -> NDArray[np.float64]: ...
    def structure(self) -> SegStructureTuple: ...

class _IntervalTree:
    def __init__(
        self,
        intervals: NDArray[np.float64],
        points: NDArray[np.float64] | None = None,
    ) -> None: ...
    @property
    def n_intervals(self) -> int: ...
    @property
    def n_points(self) -> int: ...
    def endpoints(self) -> NDArray[np.float64]: ...
    def stab(self, x: float) -> NDArray[np.int64]: ...
    def stab_batch(
        self,
        xs: NDArray[np.float64],
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]: ...
    def query_overlap(self, low: float, high: float) -> NDArray[np.int64]: ...
    def query_points(self, low: float, high: float) -> NDArray[np.int64]: ...
    def interval_points(self, interval_id: int) -> NDArray[np.int64]: ...
    def structure(self) -> IntervalStructureTuple: ...

class _BTree:
    def __init__(
        self,
        keys: NDArray[np.float64] | None = None,
        values: NDArray[np.int64] | None = None,
        order: int = 16,
    ) -> None: ...
    @property
    def n_entries(self) -> int: ...
    @property
    def order(self) -> int: ...
    @property
    def n_nodes(self) -> int: ...
    @property
    def height(self) -> int: ...
    def insert(self, key: float, value: int) -> None: ...
    def remove(self, key: float, value: int | None = None) -> bool: ...
    def contains(self, key: float) -> bool: ...
    def rank(self, key: float) -> int: ...
    def select(self, index: int) -> tuple[float, int]: ...
    def predecessor(self, key: float) -> tuple[float, int] | None: ...
    def successor(self, key: float) -> tuple[float, int] | None: ...
    def range_scan(
        self,
        low: float,
        high: float,
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]: ...
    def batch_range_scan(
        self,
        lows: NDArray[np.float64],
        highs: NDArray[np.float64],
    ) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.int64]]: ...
    def entries(self) -> tuple[NDArray[np.float64], NDArray[np.int64]]: ...
    def verify_invariants(self) -> None: ...
    def structure(self) -> BTreeStructureTuple: ...

class _SpatialBTree:
    def __init__(
        self,
        points: NDArray[np.float64],
        bounds: tuple[float, float, float, float] | None = None,
        order: int = 16,
    ) -> None: ...
    @property
    def n_points(self) -> int: ...
    @property
    def order(self) -> int: ...
    @property
    def bounds(self) -> tuple[float, float, float, float]: ...
    def insert(self, x: float, y: float) -> int: ...
    def remove(self, point_id: int) -> bool: ...
    def query_box(
        self,
        min_x: float,
        min_y: float,
        max_x: float,
        max_y: float,
    ) -> NDArray[np.int64]: ...

def py_morton_encode_2d(
    xs: NDArray[np.uint32],
    ys: NDArray[np.uint32],
) -> NDArray[np.uint64]: ...
def py_morton_decode_2d(
    codes: NDArray[np.uint64],
) -> tuple[NDArray[np.uint32], NDArray[np.uint32]]: ...
def py_morton_encode_3d(
    xs: NDArray[np.uint32],
    ys: NDArray[np.uint32],
    zs: NDArray[np.uint32],
) -> NDArray[np.uint64]: ...
def py_morton_decode_3d(
    codes: NDArray[np.uint64],
) -> tuple[NDArray[np.uint32], NDArray[np.uint32], NDArray[np.uint32]]: ...
def py_hilbert_encode_2d(
    xs: NDArray[np.uint32],
    ys: NDArray[np.uint32],
    bits: int,
) -> NDArray[np.uint64]: ...
def py_hilbert_decode_2d(
    codes: NDArray[np.uint64],
    bits: int,
) -> tuple[NDArray[np.uint32], NDArray[np.uint32]]: ...
