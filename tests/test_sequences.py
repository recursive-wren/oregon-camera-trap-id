"""Tests for sequence (burst) aggregation of the head's per-crop predictions."""

import pytest

np = pytest.importorskip("numpy")

from camera_trap_id.sequences import aggregate_sequences  # noqa: E402


def test_burst_outvotes_one_wrong_crop():
    # A three-frame burst of species "a": two crops favor a, one is wrong. The averaged
    # probability still favors a, so the sequence call is correct where one crop was not.
    classes = ["a", "b"]
    proba = np.array([[0.9, 0.1], [0.8, 0.2], [0.3, 0.7]])
    truth, predicted = aggregate_sequences(proba, classes, ["s1", "s1", "s1"], ["a", "a", "a"])
    assert truth == ["a"]
    assert predicted == ["a"]


def test_each_sequence_gets_one_call():
    classes = ["a", "b"]
    proba = np.array([[0.9, 0.1], [0.2, 0.8]])
    truth, predicted = aggregate_sequences(proba, classes, ["s1", "s2"], ["a", "b"])
    assert sorted(zip(truth, predicted, strict=True)) == [("a", "a"), ("b", "b")]


def test_singleton_sequences_match_per_crop():
    # When every crop is its own sequence, aggregation is a no-op: the per-sequence
    # predictions equal the per-crop argmax.
    classes = ["a", "b", "c"]
    proba = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8], [0.2, 0.6, 0.2]])
    truth, predicted = aggregate_sequences(proba, classes, ["s0", "s1", "s2"], ["a", "c", "b"])
    assert predicted == ["a", "c", "b"]
    assert truth == ["a", "c", "b"]
