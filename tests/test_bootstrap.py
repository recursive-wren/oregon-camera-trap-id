"""Tests for the cluster bootstrap confidence interval."""

from camera_trap_id.bootstrap import _percentile_bounds, cluster_bootstrap_interval


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def test_point_is_the_statistic_on_all_items():
    clusters = [[1.0, 1.0], [3.0], [5.0]]
    ci = cluster_bootstrap_interval(clusters, _mean, n_resamples=200, seed=0)
    assert ci.point == _mean([1.0, 1.0, 3.0, 5.0])  # 2.5
    assert ci.low <= ci.point <= ci.high
    assert ci.low >= 1.0 and ci.high <= 5.0


def test_reproducible_with_seed():
    clusters = [[1.0], [2.0], [3.0], [4.0]]
    first = cluster_bootstrap_interval(clusters, _mean, n_resamples=200, seed=7)
    second = cluster_bootstrap_interval(clusters, _mean, n_resamples=200, seed=7)
    assert (first.low, first.high) == (second.low, second.high)


def test_zero_variance_collapses_to_point():
    clusters = [[2.0], [2.0], [2.0]]
    ci = cluster_bootstrap_interval(clusters, _mean, n_resamples=50, seed=0)
    assert ci.low == ci.high == 2.0


def test_empty_is_safe():
    ci = cluster_bootstrap_interval([], _mean, n_resamples=10, seed=0)
    assert ci.point == ci.low == ci.high == 0.0


def test_percentile_bounds_pins_the_index_math():
    # 100 sorted estimates 0..99: the 95% interval excludes the extremes. A min/max
    # implementation would return (0, 99) and fail this, which is the whole point.
    assert _percentile_bounds(list(range(100)), 0.05) == (2, 96)


def test_percentile_bounds_widen_as_alpha_shrinks():
    estimates = list(range(100))
    wide = _percentile_bounds(estimates, 0.05)
    narrow = _percentile_bounds(estimates, 0.5)
    assert wide == (2, 96) and narrow == (25, 74)
    assert (wide[1] - wide[0]) > (narrow[1] - narrow[0])  # smaller alpha -> wider interval
