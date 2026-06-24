"""Integration test: scripts/export_crops.py skips a corrupt image instead of crashing the run.

The image I/O lives in the export script (outside the package), so this drives main() end to end
on a tiny dataset with one good image and one corrupt file. Skipped without Pillow (the train
extra).
"""

import json
import sys

import pytest

Image = pytest.importorskip("PIL.Image")

import export_crops  # noqa: E402  (scripts/ is on sys.path via conftest)


def _coco():
    return {
        "categories": [{"id": 1, "name": "deer"}],
        "images": [
            {"id": "img_ok", "file_name": "ok.jpg", "location": "L1"},
            {"id": "img_bad", "file_name": "bad.jpg", "location": "L1"},
        ],
        "annotations": [
            {"image_id": "img_ok", "category_id": 1, "bbox": [5, 5, 20, 20], "id": "a_ok"},
            {"image_id": "img_bad", "category_id": 1, "bbox": [5, 5, 20, 20], "id": "a_bad"},
        ],
    }


def test_export_crops_skips_a_corrupt_image_and_still_writes_the_manifest(tmp_path, monkeypatch):
    meta = tmp_path / "coco.json"
    meta.write_text(json.dumps(_coco()))
    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (60, 60), (90, 90, 90)).save(images / "ok.jpg", "JPEG")
    (images / "bad.jpg").write_bytes(b"not a real jpeg")  # corrupt: must be skipped, not fatal

    out = tmp_path / "crops"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "export_crops",
            "--metadata",
            str(meta),
            "--images-root",
            str(images),
            "--out-dir",
            str(out),
        ],
    )
    export_crops.main()  # must not raise on the corrupt file

    manifest = out / "manifest.csv"
    assert manifest.exists()
    rows = manifest.read_text().splitlines()
    assert rows[0].startswith("path,split,category")  # header
    assert len(rows) == 2  # header + the one good crop; the corrupt image was skipped
    assert "deer" in rows[1]
