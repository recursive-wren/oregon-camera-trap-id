"""Normalize SpeciesNet predictions into flat records.

SpeciesNet writes a JSON file with a top-level "predictions" array, one entry per
image. Each entry has a final "prediction" label, a "prediction_score", a list of
"detections" with boxes, and an optional "failures" list. This module turns those
into flat DetectionRecord objects that the evaluation and reporting steps use.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import NotRequired, TypedDict

from camera_trap_id.config import PipelineConfig, default_config
from camera_trap_id.labels import SpeciesLabel, parse_species_label

# SpeciesNet and MegaDetector detection categories: 1=animal, 2=person, 3=vehicle.
ANIMAL_CATEGORY = "1"


class Detection(TypedDict):
    """One MegaDetector box: category id, confidence, and [x, y, w, h] in [0, 1]."""

    category: str
    conf: float
    bbox: list[float]
    label: NotRequired[str]


class Prediction(TypedDict, total=False):
    """One image's SpeciesNet result. A failed image carries only failures."""

    filepath: str
    prediction: str
    prediction_score: float
    detections: list[Detection]
    failures: list[str]


class PredictionFile(TypedDict):
    """The top-level shape of a SpeciesNet output file."""

    predictions: list[Prediction]


@dataclass
class DetectionRecord:
    filepath: str
    is_empty: bool
    is_failure: bool
    failures: list[str] = field(default_factory=list)
    common_name: str | None = None
    rank: str | None = None
    score: float | None = None
    label: SpeciesLabel | None = None
    n_detections: int = 0
    boxes: list[list[float]] = field(default_factory=list)


def normalize_prediction(pred: Prediction, cfg: PipelineConfig | None = None) -> DetectionRecord:
    """Turn one SpeciesNet prediction into a DetectionRecord, applying the detector threshold."""
    cfg = cfg or default_config()
    failures = list(pred.get("failures") or [])
    detections = pred.get("detections") or []
    animal_boxes = [
        d["bbox"]
        for d in detections
        if d["category"] == ANIMAL_CATEGORY and d["conf"] >= cfg.detector_threshold
    ]
    label = None
    raw_label = pred.get("prediction")
    if raw_label:
        label = parse_species_label(raw_label)
    return DetectionRecord(
        filepath=pred.get("filepath", ""),
        is_empty=bool(label and label.is_blank),
        is_failure=bool(failures),
        failures=failures,
        common_name=label.common_name if label else None,
        rank=label.rank if label else None,
        score=pred.get("prediction_score"),
        label=label,
        n_detections=len(detections),
        boxes=animal_boxes,
    )


def load_predictions(path: str | Path, cfg: PipelineConfig | None = None) -> list[DetectionRecord]:
    """Load and normalize every prediction in a SpeciesNet output file."""
    cfg = cfg or default_config()
    data: PredictionFile = json.loads(Path(path).read_text())
    return [normalize_prediction(p, cfg) for p in data.get("predictions", [])]
