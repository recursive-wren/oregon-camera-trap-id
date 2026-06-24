"""Tests for confidence calibration: reliability bins, ECE, and MCE."""

from camera_trap_id.calibration import calibration


def test_perfectly_calibrated_has_zero_error():
    # Confidence 0.5 with exactly half correct: no gap.
    report = calibration([(True, 0.5), (False, 0.5)])
    assert report.ece == 0.0
    assert report.mce == 0.0


def test_overconfident_bin_reports_the_gap():
    # Confidence 0.9 but only half correct: gap 0.4.
    report = calibration([(True, 0.9), (False, 0.9)])
    assert abs(report.ece - 0.4) < 1e-9
    assert abs(report.mce - 0.4) < 1e-9
    last = report.bins[9]
    assert last.count == 2
    assert abs(last.confidence - 0.9) < 1e-9
    assert last.accuracy == 0.5


def test_ece_weights_by_bin_count():
    # One calibrated bin (0.5, two items) and one off bin (0.9, gap 0.9, one item).
    report = calibration([(True, 0.5), (False, 0.5), (False, 0.9)])
    assert abs(report.ece - 0.3) < 1e-9  # (1/3) * 0.9
    assert abs(report.mce - 0.9) < 1e-9


def test_score_endpoints_land_in_first_and_last_bins():
    report = calibration([(True, 0.05), (True, 1.0)], n_bins=10)
    assert len(report.bins) == 10
    assert report.bins[0].count == 1  # 0.05 -> first bin
    assert report.bins[9].count == 1  # 1.0 -> last bin


def test_empty_is_safe():
    report = calibration([])
    assert report.n == 0
    assert report.ece == 0.0
    assert report.mce == 0.0
    assert all(b.count == 0 for b in report.bins)
