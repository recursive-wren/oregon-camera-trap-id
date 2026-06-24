"""Tests for the chart functions. Skipped where matplotlib is not installed (CI)."""

import pytest

pytest.importorskip("matplotlib")

from camera_trap_id.plots import (  # noqa: E402
    plot_confusion_matrix,
    plot_precision_recall,
    plot_species_counts,
)


def test_species_counts_writes_png(tmp_path):
    path = plot_species_counts({"deer": 10, "elk": 3, "bear": 1}, tmp_path / "rs.png", "Test")
    assert path.exists()
    assert path.stat().st_size > 0


def test_confusion_matrix_writes_png(tmp_path):
    true = ["deer", "deer", "elk", "elk", "bear"]
    pred = ["deer", "elk", "elk", "elk", "bear"]
    labels = ["bear", "deer", "elk"]
    path = plot_confusion_matrix(true, pred, labels, tmp_path / "cm.png", "Test")
    assert path.exists()
    assert path.stat().st_size > 0


def test_precision_recall_writes_png(tmp_path):
    pytest.importorskip("sklearn")
    np = pytest.importorskip("numpy")
    classes = ["deer", "elk"]
    proba = np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4], [0.3, 0.7]])
    true = ["deer", "elk", "deer", "elk"]
    path = plot_precision_recall(proba, classes, true, ["deer", "elk"], tmp_path / "pr.png", "Test")
    assert path.exists()
    assert path.stat().st_size > 0
