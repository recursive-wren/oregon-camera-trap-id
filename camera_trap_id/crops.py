"""Cut labeled animal crops from the dataset's ground-truth boxes.

Training a regional classifier needs crops of single animals with their species
label. The COCO Camera Traps annotations give exactly that: a bounding box and a
category per animal. This module turns the annotations into crop specs (which box,
which label, which image) and computes the pixel rectangle to cut, with optional
padding. The image I/O lives in the export script; these functions are pure so they
can be tested without images.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from camera_trap_id.dataset import EMPTY_CATEGORY_NAMES, CocoData, category_names


@dataclass
class CropSpec:
    image_id: str
    file_name: str
    location: str | None
    category: str
    bbox: list[float]  # COCO [x, y, w, h] in absolute pixels
    ann_id: str


def crop_specs(coco: CocoData) -> list[CropSpec]:
    """One crop spec per annotation that has a box and a non-empty category."""
    cat_name = category_names(coco)
    images = {img["id"]: img for img in coco.get("images", [])}
    specs: list[CropSpec] = []
    for ann in coco.get("annotations", []):
        bbox = ann.get("bbox")
        category = cat_name.get(ann["category_id"], "unknown")
        if not bbox or category.lower() in EMPTY_CATEGORY_NAMES:
            continue
        img = images.get(ann["image_id"])
        if img is None:
            continue
        location = img.get("location")
        specs.append(
            CropSpec(
                image_id=str(ann["image_id"]),
                file_name=img.get("file_name", ""),
                location=None if location is None else str(location),
                category=category,
                bbox=[float(v) for v in bbox],
                ann_id=str(ann.get("id", "")),
            )
        )
    return specs


def slug(name: str, default: str = "unknown") -> str:
    """A filesystem-safe lowercase tag for a label: 'black-tailed deer' -> 'black_tailed_deer'."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or default


def crop_filename(image_id: str, ann_id: str) -> str:
    """A short, flat, unique name for a crop.

    COCO image and annotation ids are long paths on some datasets, and some
    filesystems cap a filename near 143 bytes (encrypted home directories), so the
    name has to stay short no matter how long the ids are. A 16-hex hash of the full
    id pair guarantees uniqueness; a short tail of the image id is prefixed only as a
    human-readable hint. The result is at most ~61 characters.
    """
    digest = hashlib.md5(f"{image_id}|{ann_id}".encode()).hexdigest()[:16]
    hint = re.sub(r"[^A-Za-z0-9]+", "_", image_id).strip("_")[-40:]
    return f"{hint}_{digest}.jpg"


def square_box(
    bbox: list[float], width: int, height: int, pad: float = 0.0
) -> tuple[int, int, int, int]:
    """A square crop around the box center, side = longest box edge times (1 + 2*pad).

    Saving a square superset crop, rather than the tight box, means the downstream
    resize never chops the animal off an elongated box, and a tighter framing can be
    derived later by center-cropping it (see frame_box) without re-reading the source
    image. Clamped to the image, so it can be non-square right at an edge.
    """
    x, y, w, h = bbox
    center_x, center_y = x + w / 2, y + h / 2
    half = max(w, h) * (1 + 2 * pad) / 2
    left = max(0, int(round(center_x - half)))
    top = max(0, int(round(center_y - half)))
    right = min(width, int(round(center_x + half)))
    bottom = min(height, int(round(center_y + half)))
    return left, top, right, bottom


def frame_box(width: int, height: int, frac: float) -> tuple[int, int, int, int]:
    """The centered (left, top, right, bottom) covering `frac` of a saved crop.

    frac=1.0 uses the whole superset crop (most context); a smaller frac zooms in on
    the central animal. This is how a framing is derived from the superset at embed
    time, so a different framing is a re-embed rather than a re-crop.
    """
    keep_w, keep_h = width * frac, height * frac
    left = int(round((width - keep_w) / 2))
    top = int(round((height - keep_h) / 2))
    return left, top, left + int(round(keep_w)), top + int(round(keep_h))
