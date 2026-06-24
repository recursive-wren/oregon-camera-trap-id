"""Parse LILA COCO Camera Traps metadata into a clean index and a summary.

The COCO Camera Traps format lists images, categories, and annotations. An image's
ground-truth labels come from its annotations' categories; empty images carry an
"empty" category (or no annotation). Some datasets, including the Oregon set, also
carry bounding boxes, which this module reports as the label granularity.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import NotRequired, TypedDict

EMPTY_CATEGORY_NAMES = {"empty"}


class CocoCategory(TypedDict):
    """A label class, e.g. {"id": 1, "name": "coyote"}."""

    id: int
    name: str


class CocoImage(TypedDict):
    """One image. Camera-trap sets add location, time, and sequence fields."""

    id: str
    file_name: NotRequired[str]
    location: NotRequired[str | int]
    datetime: NotRequired[str]
    seq_id: NotRequired[str | int]
    frame_num: NotRequired[int]


class CocoAnnotation(TypedDict):
    """One label on one image, optionally with a bounding box."""

    image_id: str
    category_id: int
    id: NotRequired[str]
    bbox: NotRequired[list[float]]


class CocoData(TypedDict, total=False):
    """The top-level shape of a COCO Camera Traps file."""

    categories: list[CocoCategory]
    images: list[CocoImage]
    annotations: list[CocoAnnotation]


def _as_str(value: object) -> str | None:
    return None if value is None else str(value)


@dataclass
class ImageEntry:
    image_id: str
    file_name: str
    location: str | None
    datetime: str | None
    seq_id: str | None
    frame_num: int | None
    categories: list[str] = field(default_factory=list)
    n_boxes: int = 0

    @property
    def species(self) -> list[str]:
        return [c for c in self.categories if c.lower() not in EMPTY_CATEGORY_NAMES]

    @property
    def is_empty(self) -> bool:
        return len(self.species) == 0


def load_coco(path: str | Path) -> CocoData:
    """Read a COCO Camera Traps JSON file."""
    data: CocoData = json.loads(Path(path).read_text())
    return data


def find_coco(explicit: str | None) -> Path:
    """The COCO json to read: `explicit` if given, else the largest one under data/oregon.

    The inspection scripts default to the dataset's own COCO file; this locates it (or exits
    with a clear message) so each one does not re-implement the search.
    """
    if explicit:
        return Path(explicit)
    candidates = sorted(Path("data/oregon").glob("*.json"))
    if not candidates:
        raise SystemExit(
            "error: no COCO json in data/oregon; pass --coco path/to/oregon_critters.json"
        )
    return max(candidates, key=lambda p: p.stat().st_size)


def category_names(coco: CocoData) -> dict[int, str]:
    """Map each COCO category id to its name."""
    return {c["id"]: c["name"] for c in coco.get("categories", [])}


def build_index(coco: CocoData) -> list[ImageEntry]:
    """One ImageEntry per image, carrying its category set and box count."""
    cat_name = category_names(coco)
    anns_by_image: dict[str, list[CocoAnnotation]] = defaultdict(list)
    for ann in coco.get("annotations", []):
        anns_by_image[ann["image_id"]].append(ann)
    index: list[ImageEntry] = []
    for img in coco.get("images", []):
        anns = anns_by_image.get(img["id"], [])
        categories = sorted({cat_name.get(a["category_id"], "unknown") for a in anns})
        n_boxes = sum(1 for a in anns if a.get("bbox"))
        index.append(
            ImageEntry(
                image_id=str(img["id"]),
                file_name=img.get("file_name", ""),
                location=_as_str(img.get("location")),
                datetime=img.get("datetime"),
                seq_id=_as_str(img.get("seq_id")),
                frame_num=img.get("frame_num"),
                categories=categories,
                n_boxes=n_boxes,
            )
        )
    return index
