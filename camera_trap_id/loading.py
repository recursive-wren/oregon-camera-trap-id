"""Load a predictions file and its dataset metadata together.

The evaluation and reporting steps start by loading the normalized predictions
and the parsed dataset index, so that two-step load lives here in one place.
"""

from __future__ import annotations

from pathlib import Path

from camera_trap_id.config import PipelineConfig
from camera_trap_id.dataset import ImageEntry, build_index, load_coco
from camera_trap_id.records import DetectionRecord, load_predictions


def load_records_and_index(
    predictions_path: str | Path,
    metadata_path: str | Path,
    cfg: PipelineConfig | None = None,
) -> tuple[list[DetectionRecord], list[ImageEntry]]:
    for kind, path in (("predictions", predictions_path), ("metadata", metadata_path)):
        if not Path(path).exists():
            raise FileNotFoundError(f"{kind} file not found: {path}")
    records = load_predictions(predictions_path, cfg)
    index = build_index(load_coco(metadata_path))
    return records, index


def load_records_and_index_or_exit(
    predictions_path: str | Path,
    metadata_path: str | Path,
    cfg: PipelineConfig | None = None,
) -> tuple[list[DetectionRecord], list[ImageEntry]]:
    """load_records_and_index, but turn a missing file into a clean CLI error.

    Every script wants the same thing on a bad path: print "error: ..." and exit, not a
    traceback. Wrapping it here keeps that behavior identical across the entry points.
    """
    try:
        return load_records_and_index(predictions_path, metadata_path, cfg)
    except FileNotFoundError as exc:
        raise SystemExit(f"error: {exc}") from None


def require_existing(**paths: str | Path | None) -> None:
    """Exit with a clean "error: <kind> file not found" if any given path is missing.

    The eval scripts that read metadata/predictions directly (not through load_records_and_index,
    because they also need the raw COCO) call this so a bad path prints an error instead of a
    traceback, matching the other entry points. Each keyword is the label in the message
    (require_existing(metadata=..., predictions=...)). A None path is skipped (optional input).
    """
    for kind, path in paths.items():
        if path is not None and not Path(path).exists():
            raise SystemExit(f"error: {kind} file not found: {path}")
