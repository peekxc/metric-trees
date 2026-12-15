"""Contains metric descriptors and validation helpers for spatial and metric trees."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from numpy.typing import ArrayLike

from .utility import ensure

type LpMetricName = Literal["euclidean", "manhattan", "chebyshev", "minkowski"]
"""Canonical string identifiers for coordinate-separable $L_p$ metrics."""

type MetricName = Literal[
    "euclidean",
    "manhattan",
    "chebyshev",
    "minkowski",
    "cosine",
    "precomputed",
]
"""Canonical string identifiers for supported metrics."""


@dataclass(frozen=True)
class Minkowski:
    """Parameter descriptor for a Minkowski ($L_p$) metric with order $p \\ge 1$.

    This descriptor pairs the Minkowski norm identifier with a validated finite order
    exponent so callers can configure $L_p$ trees cleanly without separate keyword flags.

    Attributes:
        p: Norm exponent satisfying $1 \\le p < \\infty$ (or ``math.inf`` for Chebyshev).

    ??? question "Formal definition"
        For coordinate vectors $x, y \\in \\mathbb{R}^d$ and finite order $p \\ge 1$,

        $$
        d_p(x, y) = \\left( \\sum_{j=0}^{d-1} \\lvert x_j - y_j \\rvert^p \\right)^{1/p}.
        $$
    """

    p: float = 2.0

    def __post_init__(self) -> None:
        valid = (not math.isnan(self.p)) and self.p >= 1.0
        ensure(valid, f"Minkowski order p must satisfy p >= 1.0, got {self.p}")

    @property
    def name(self) -> str:
        """Return the canonical string name corresponding to this Minkowski order."""
        if math.isinf(self.p):
            return "chebyshev"
        if self.p == 1.0:
            return "manhattan"
        if self.p == 2.0:
            return "euclidean"
        return f"minkowski({self.p})"


type MetricSpec = str | Minkowski
"""Accepted metric name or [Minkowski][metric_trees.metrics.Minkowski] descriptor."""


@dataclass(frozen=True)
class MutualReachability:
    """Density-adjusted mutual-reachability metric wrapper over a base metric.

    This descriptor configures mutual-reachability distance so spanning-tree routines
    accept mutual reachability through the same ``metric=`` parameter as standard
    metrics rather than treating it as a separate hard-coded algorithm.

    Attributes:
        k: Core neighborhood size (counting self) used when ``core_distances`` is omitted.
        core_distances: Optional ``(n,)`` non-negative core distances overriding ``k``.
        base: Underlying metric specification (default ``"euclidean"``).
        p: Optional Minkowski order when ``base="minkowski"``.

    ??? question "Formal definition"
        For base distance $d$ and per-point core distances $c_k(x)$,

        $$
        d_{\\text{mreach}, k}(x, y) = \\max\\{ c_k(x),\\; c_k(y),\\; d(x, y) \\}.
        $$
    """

    k: int = 5
    core_distances: ArrayLike | None = None
    base: MetricSpec = "euclidean"
    p: float | None = None

    def __post_init__(self) -> None:
        if self.core_distances is None:
            ensure(self.k >= 1, f"k must be at least 1, got {self.k}")


type SpanningMetricSpec = MetricSpec | MutualReachability
"""Accepted metric specification for spanning-tree computation."""

_LP_ALIASES: dict[str, str] = {
    "euclidean": "euclidean",
    "l2": "euclidean",
    "manhattan": "manhattan",
    "cityblock": "manhattan",
    "l1": "manhattan",
    "chebyshev": "chebyshev",
    "linf": "chebyshev",
    "max": "chebyshev",
    "minkowski": "minkowski",
    "lp": "minkowski",
}


def normalize_lp_metric(
    metric: MetricSpec,
    *,
    p: float | None = None,
) -> tuple[str, float | None]:
    """Resolve a metric specification into canonical $L_p$ kernel arguments.

    This function maps metric names, aliases, and [Minkowski][metric_trees.metrics.Minkowski]
    descriptors into a canonical ``(name, p)`` pair validated for axis-aligned spatial trees.

    Args:
        metric: Canonical $L_p$ name or [Minkowski][metric_trees.metrics.Minkowski] descriptor.
        p: Optional norm exponent used when ``metric`` is ``"minkowski"``.

    Returns:
        Tuple ``(canonical_name, order)`` accepted by the Rust extension.
    """
    if isinstance(metric, Minkowski):
        ensure(p is None, "specify p either on Minkowski(p) or via the p keyword, not both")
        if math.isinf(metric.p):
            return "chebyshev", None
        return "minkowski", float(metric.p)

    key = metric.strip().lower()
    msg = (
        f"unsupported Lp metric {metric!r}; "
        "expected one of euclidean, manhattan, chebyshev, minkowski"
    )
    ensure(key in _LP_ALIASES, msg)
    canonical = _LP_ALIASES[key]
    if canonical != "minkowski":
        ensure(p is None, f"parameter p is only valid for minkowski metric, not {canonical!r}")
        return canonical, None

    order = 2.0 if p is None else float(p)
    valid = (not math.isnan(order)) and order >= 1.0
    ensure(valid, f"Minkowski order p must satisfy p >= 1.0, got {order}")
    if math.isinf(order):
        return "chebyshev", None
    return "minkowski", order


_COVER_ALIASES: dict[str, str] = {
    **_LP_ALIASES,
    "cosine": "cosine",
    "angular": "cosine",
}


def normalize_cover_metric(
    metric: MetricSpec,
    *,
    p: float | None = None,
) -> tuple[str, float | None]:
    """Resolve a metric specification into canonical general-metric kernel arguments.

    This function validates $L_p$ metrics as well as angular (cosine) distance for
    metric-space trees that rely only on the triangle inequality.

    Args:
        metric: Metric name, alias, or [Minkowski][metric_trees.metrics.Minkowski] descriptor.
        p: Optional norm exponent used when ``metric`` is ``"minkowski"``.

    Returns:
        Tuple ``(canonical_name, order)`` accepted by the Rust cover-tree kernel.
    """
    if isinstance(metric, Minkowski):
        return normalize_lp_metric(metric, p=p)

    key = metric.strip().lower()
    msg = (
        f"unsupported metric {metric!r}; "
        "expected one of euclidean, manhattan, chebyshev, minkowski, cosine"
    )
    ensure(key in _COVER_ALIASES, msg)
    canonical = _COVER_ALIASES[key]
    if canonical == "cosine":
        ensure(p is None, "parameter p is not valid for cosine metric")
        return "cosine", None
    return normalize_lp_metric(canonical, p=p)
