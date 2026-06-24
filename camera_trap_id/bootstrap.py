"""Cluster bootstrap confidence intervals for the evaluation metrics.

Frames at one camera are not independent: the same animal recurs across a burst and
a site has its own species mix. Resampling individual images would treat those as
independent and report intervals that are too narrow. So the bootstrap resamples
whole sites with replacement (a cluster bootstrap), which respects that dependence,
and reports a percentile interval. The point estimate is the statistic on the real
data.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

T = TypeVar("T")


@dataclass
class Interval:
    point: float
    low: float
    high: float


def _percentile_bounds(estimates: list[float], alpha: float) -> tuple[float, float]:
    """The (low, high) two-sided percentile bounds of `estimates` at level `alpha`.

    Pulled out as a pure function so the index math (the subtle part) can be tested on a
    known distribution without running the resampling loop.
    """
    ordered = sorted(estimates)
    n = len(ordered)
    return ordered[int(alpha / 2 * n)], ordered[max(0, int((1 - alpha / 2) * n) - 1)]


def cluster_bootstrap_interval(
    clusters: list[list[T]],
    statistic: Callable[[list[T]], float],
    n_resamples: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> Interval:
    """Percentile bootstrap CI for a statistic, resampling whole clusters."""
    flat = [item for cluster in clusters for item in cluster]
    point = statistic(flat)
    n_clusters = len(clusters)
    if n_clusters == 0:
        return Interval(point, point, point)

    rng = random.Random(seed)
    estimates: list[float] = []
    for _ in range(n_resamples):
        sample: list[T] = []
        for _ in range(n_clusters):
            sample.extend(clusters[rng.randrange(n_clusters)])
        estimates.append(statistic(sample))
    low, high = _percentile_bounds(estimates, alpha)
    return Interval(point=point, low=low, high=high)
