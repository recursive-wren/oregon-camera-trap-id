"""Small numeric helpers shared across the package.

A guarded division that returns 0.0 instead of raising on a zero denominator (so
empty-support metrics read as 0.0), and a numerically-stable row-wise softmax. softmax
imports numpy lazily (an optional extra); safe_div is pure Python.
"""

from __future__ import annotations

from typing import Any


def safe_div(numerator: float, denominator: float) -> float:
    """numerator / denominator, or 0.0 when the denominator is zero."""
    return numerator / denominator if denominator else 0.0


def softmax(scaled: Any) -> Any:
    """Row-wise softmax of an already-scaled (n, k) array, stabilized by the row max.

    Subtracts each row's max before exponentiating, which cancels in the normalization
    but avoids overflow. Returns a fresh array and does not mutate the input.
    """
    import numpy as np

    shifted = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)
