"""Contains shared validation utilities for metric_trees."""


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
