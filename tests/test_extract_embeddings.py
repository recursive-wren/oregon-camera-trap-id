"""Tests for the crop open-and-skip step in scripts/extract_embeddings.py.

_open_crop is Pillow-only (no torch), so the skip-on-missing/corrupt decision is testable without
a GPU. Skipped where Pillow is not installed (the train extra).
"""

import pytest

Image = pytest.importorskip("PIL.Image")

import extract_embeddings  # noqa: E402  (scripts/ is on sys.path via conftest)


def _write_jpeg(path, size=(40, 40)):
    Image.new("RGB", size, (120, 60, 30)).save(path, "JPEG")


def test_open_crop_returns_none_for_a_missing_file(tmp_path):
    assert extract_embeddings._open_crop(tmp_path / "nope.jpg", 1.0) is None


def test_open_crop_returns_none_for_a_corrupt_file(tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not a real jpeg")
    assert extract_embeddings._open_crop(bad, 1.0) is None


def test_open_crop_reads_a_valid_image_as_rgb(tmp_path):
    good = tmp_path / "good.jpg"
    _write_jpeg(good, (40, 40))
    image = extract_embeddings._open_crop(good, 1.0)
    assert image is not None
    assert image.mode == "RGB"
    assert image.size == (40, 40)


def test_open_crop_applies_the_center_framing(tmp_path):
    good = tmp_path / "good.jpg"
    _write_jpeg(good, (100, 100))
    framed = extract_embeddings._open_crop(good, 0.5)
    assert framed is not None
    assert framed.size == (50, 50)  # frame_box keeps the centered half
