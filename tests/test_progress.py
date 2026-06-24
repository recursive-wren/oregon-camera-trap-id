"""Tests for the progress wrapper."""

import sys

from camera_trap_id.progress import progress


def test_progress_yields_all_items():
    assert list(progress([1, 2, 3], "work")) == [1, 2, 3]


def test_progress_fallback_without_tqdm(monkeypatch):
    # Hide tqdm so the periodic-count fallback path runs instead of the bar.
    monkeypatch.setitem(sys.modules, "tqdm", None)
    assert list(progress(["a", "b", "c"], "work", every=1)) == ["a", "b", "c"]


def test_progress_tolerates_nonpositive_every(monkeypatch):
    # every=0 would divide by zero in the fallback's `index % every`; it must be guarded.
    monkeypatch.setitem(sys.modules, "tqdm", None)
    assert list(progress([1, 2, 3], "work", every=0)) == [1, 2, 3]
