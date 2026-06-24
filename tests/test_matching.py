"""Tests for matching prediction file paths to dataset entries."""

from camera_trap_id.dataset import ImageEntry
from camera_trap_id.matching import RecordMatcher, relative_key


def _entry(file_name: str) -> ImageEntry:
    return ImageEntry("id", file_name, "L1", None, None, 0)


def test_relative_key_strips_root_when_under_it():
    assert relative_key("root/L1/A.jpg", "root") == "L1/A.jpg"
    assert relative_key("L1/A.jpg", None) == "L1/A.jpg"
    assert relative_key("/abs/B.jpg", "root") == "/abs/B.jpg"


def test_match_by_relative_path():
    matcher = RecordMatcher([_entry("L1/A.jpg")], images_root="root")
    assert matcher.match("root/L1/A.jpg").file_name == "L1/A.jpg"


def test_match_falls_back_to_basename():
    matcher = RecordMatcher([_entry("L1/A.jpg")])
    assert matcher.match("/elsewhere/A.jpg").file_name == "L1/A.jpg"


def test_no_match_returns_none():
    matcher = RecordMatcher([_entry("L1/A.jpg")])
    assert matcher.match("L9/Z.jpg") is None


def test_ambiguous_basename_is_not_guessed():
    # The same file name under two locations must not match by basename, or we
    # would silently attach the wrong location and ground-truth label.
    matcher = RecordMatcher([_entry("L1/IMG_0001.jpg"), _entry("L2/IMG_0001.jpg")])
    assert matcher.match("/somewhere/IMG_0001.jpg") is None
    # An exact relative path still resolves even when the basename is ambiguous.
    assert matcher.match("L2/IMG_0001.jpg").file_name == "L2/IMG_0001.jpg"


def test_unique_basename_still_falls_back():
    matcher = RecordMatcher([_entry("L1/A.jpg"), _entry("L2/IMG_0001.jpg")])
    assert matcher.match("/elsewhere/A.jpg").file_name == "L1/A.jpg"
