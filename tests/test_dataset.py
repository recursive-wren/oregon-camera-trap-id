"""Tests for parsing COCO Camera Traps metadata into an index and summary."""

from pathlib import Path

import pytest

from camera_trap_id.dataset import build_index, find_coco, load_coco

FIXTURE = Path(__file__).parent / "fixtures" / "coco_sample.json"


def _index():
    return build_index(load_coco(FIXTURE))


def test_index_size():
    assert len(_index()) == 5


def test_multi_species_image():
    by_id = {e.image_id: e for e in _index()}
    d = by_id["D"]
    assert d.species == ["deer", "elk"]
    assert not d.is_empty
    assert d.n_boxes == 2


def test_empty_category_image():
    by_id = {e.image_id: e for e in _index()}
    assert by_id["C"].is_empty


def test_image_without_annotations_is_empty():
    by_id = {e.image_id: e for e in _index()}
    e = by_id["E"]
    assert e.categories == []
    assert e.is_empty


def test_find_coco_returns_the_explicit_path():
    assert find_coco(str(FIXTURE)) == FIXTURE


def test_find_coco_exits_when_no_default_is_present(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no data/oregon under here
    with pytest.raises(SystemExit, match="no COCO json"):
        find_coco(None)
