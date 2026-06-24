"""Match a prediction's detector boxes to the held-out ground-truth animal boxes.

The detector-box evaluation (eval_detector_boxes) and the animal-stream end-to-end number
(eval_end_to_end) need the same join: for each prediction, find which ground-truth test boxes
its MegaDetector boxes overlap by IoU, so the head's call on that animal can be scored. The
end-to-end number is defined to reuse the detector-box matching, so the two must agree exactly;
sharing the loop here is what guarantees that, rather than two copies that can drift.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

from camera_trap_id.boxes import match_boxes
from camera_trap_id.crops import CropSpec
from camera_trap_id.matching import RecordMatcher
from camera_trap_id.records import DetectionRecord


def match_predictions_to_gt(
    records: Iterable[DetectionRecord],
    gt_by_image: dict[str, list[CropSpec]],
    size_by_image: dict[str, tuple[int | None, int | None]],
    matcher: RecordMatcher,
    iou: float = 0.5,
) -> Iterator[tuple[CropSpec, list[float]]]:
    """Yield (ground-truth spec, detector box in pixels) for each matched detector box.

    Each prediction is joined to its dataset image, its normalized detector boxes are scaled
    to pixels with the image size, and each is greedily paired by IoU with a ground-truth box
    from gt_by_image (keyed by image id). Empty or boxless predictions, predictions that match
    no image, and images absent from size_by_image (no recorded width/height, so the boxes
    cannot be placed in pixels) are skipped; resolve those sizes upstream if they must score.
    """
    for record in records:
        if record.is_empty or not record.boxes:
            continue
        entry = matcher.match(record.filepath)
        if entry is None:
            continue
        specs = gt_by_image.get(entry.image_id)
        if not specs:
            continue
        width, height = size_by_image.get(entry.image_id, (None, None))
        if not width or not height:
            continue
        det_boxes = [[x * width, y * height, w * width, h * height] for x, y, w, h in record.boxes]
        for gi, di in match_boxes([s.bbox for s in specs], det_boxes, iou):
            yield specs[gi], det_boxes[di]


def aligned_cache_rows(
    items: Iterable[tuple[str, str]],
    gt_by_name: dict[str, Any],
    det_by_name: dict[str, Any],
) -> tuple[list[str], list[Any], list[Any]]:
    """For (crop_name, label) items, the rows that have both a ground-truth and a detector vector.

    eval_detector_boxes caches the detector-box embeddings keyed by crop name so the deployment
    number reruns on CPU. This rebuilds the row-aligned (labels, gt_vectors, det_vectors) for the
    matched crops the cache covers, dropping any the detector cache or the ground-truth cache miss,
    so the three lists stay in step for scoring.
    """
    labels: list[str] = []
    gt_vectors: list[Any] = []
    det_vectors: list[Any] = []
    for name, label in items:
        gt = gt_by_name.get(name)
        det = det_by_name.get(name)
        if gt is not None and det is not None:
            labels.append(label)
            gt_vectors.append(gt)
            det_vectors.append(det)
    return labels, gt_vectors, det_vectors
