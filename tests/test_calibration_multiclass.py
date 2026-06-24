"""Tests for the multi-class calibration helpers: classwise-ECE and temperature scaling.

Skipped where numpy is not installed (these operate on probability matrices).
"""

import pytest

np = pytest.importorskip("numpy")

from camera_trap_id.calibration import (  # noqa: E402
    apply_temperature,
    classwise_ece,
    fit_temperature,
)


def test_classwise_ece_is_zero_when_each_class_score_matches_its_frequency():
    # Both classes scored 0.5 and right half the time: no gap on either.
    proba = np.array([[0.5, 0.5], [0.5, 0.5]])
    assert classwise_ece(proba, ["a", "b"], ["a", "b"]) == 0.0


def test_classwise_ece_reports_the_overconfident_gap():
    # Always 0.9 on "a" but only 7 of 10 are "a": each class is off by 0.2.
    proba = np.array([[0.9, 0.1]] * 10)
    labels = ["a"] * 7 + ["b"] * 3
    assert abs(classwise_ece(proba, ["a", "b"], labels) - 0.2) < 1e-9


def test_classwise_ece_ignores_classes_absent_from_the_labels():
    # "c" is never a true label but carries a miscalibrated score column (0.4 against a
    # 0 true rate). It must be excluded from the average; if it counted, the result
    # would be ~0.13 instead of 0.0, so this catches a missing skip.
    proba = np.array([[0.5, 0.5, 0.4], [0.5, 0.5, 0.4]])
    assert classwise_ece(proba, ["a", "b", "c"], ["a", "b"]) == 0.0


def test_fit_temperature_softens_overconfidence_and_lowers_ece():
    proba = np.array([[0.9, 0.1]] * 10)
    labels = ["a"] * 7 + ["b"] * 3  # the 0.9 confidence is only right 70% of the time
    temperature = fit_temperature(proba, ["a", "b"], labels)
    assert 1.0 < temperature <= 4.0  # softens, within the search range

    calibrated = apply_temperature(proba, temperature)
    assert calibrated[0, 0] < 0.9  # the softened score is pulled toward the true rate
    before = classwise_ece(proba, ["a", "b"], labels)
    after = classwise_ece(calibrated, ["a", "b"], labels)
    assert after < before


def test_fit_temperature_returns_identity_with_too_little_data():
    assert fit_temperature(np.array([[0.6, 0.4]]), ["a", "b"], ["a"]) == 1.0


def test_apply_temperature_is_identity_at_one_and_keeps_rows_normalized():
    proba = np.array([[0.7, 0.2, 0.1], [0.2, 0.3, 0.5]])
    identity = apply_temperature(proba, 1.0)
    assert np.allclose(identity, proba)
    assert identity is not proba  # a fresh array, not an alias of the input
    identity[0, 0] = 0.0  # so mutating the result cannot reach back into the caller's data
    assert proba[0, 0] == 0.7

    softened = apply_temperature(proba, 2.0)
    assert np.allclose(softened.sum(axis=1), 1.0)  # still a probability distribution
    assert list(softened.argmax(axis=1)) == list(proba.argmax(axis=1))  # argmax unchanged
