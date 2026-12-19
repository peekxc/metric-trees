"""Contains shared validation utilities for spatial_trees."""

from __future__ import annotations

import math


def ensure(
    condition: bool,
    message: str,
    *,
    exc: type[Exception] = ValueError,
) -> None:
    """Raise ``exc(message)`` when ``condition`` is false.

    This helper centralizes precondition checks so callers validate invariants
    without multi-line branches.

    Args:
        condition: Boolean invariant that must hold.
        message: Error message passed to ``exc`` on failure.
        exc: Exception class raised when ``condition`` is false.
    """
    if not condition:
        raise exc(message)


def infer_condensed_size(length: int) -> int:
    """Infer point count ``n`` from a condensed upper-triangular distance vector length.

    Args:
        length: Number of stored pairwise entries ($n(n - 1) / 2$).

    Returns:
        Non-negative integer vertex count ``n``.
    """
    if length == 0:
        return 0
    disc = 1 + 8 * length
    root = math.isqrt(disc)
    valid = root * root == disc and (1 + root) % 2 == 0
    ensure(valid, f"condensed distance vector length {length} is not a valid n*(n-1)/2")
    return (1 + root) // 2
