"""Tests for matching prediction detector boxes to ground-truth boxes."""

from camera_trap_id.crops import CropSpec
from camera_trap_id.dataset import ImageEntry
from camera_trap_id.detection_match import aligned_cache_rows, match_predictions_to_gt
from camera_trap_id.matching import RecordMatcher
from camera_trap_id.records import DetectionRecord


def _spec(image_id, ann_id, bbox):
    return CropSpec(
        image_id=image_id,
        file_name="L1/a.jpg",
        location="L1",
        category="deer",
        bbox=bbox,
        ann_id=ann_id,
    )


def _record(filepath, boxes, is_empty=False):
    return DetectionRecord(filepath=filepath, is_empty=is_empty, is_failure=False, boxes=boxes)


def _matcher():
    return RecordMatcher([ImageEntry("img1", "L1/a.jpg", "L1", None, None, None, ["deer"], 1)])


def test_matches_overlapping_box_and_scales_to_pixels():
    spec = _spec("img1", "ann1", [10.0, 10.0, 20.0, 20.0])
    gt_by_image = {"img1": [spec]}
    size_by_image = {"img1": (100, 100)}
    # normalized [0.1, 0.1, 0.2, 0.2] -> pixels [10, 10, 20, 20], an exact overlap with the GT box
    record = _record("L1/a.jpg", [[0.1, 0.1, 0.2, 0.2]])
    pairs = list(match_predictions_to_gt([record], gt_by_image, size_by_image, _matcher()))
    assert len(pairs) == 1
    matched_spec, det_box = pairs[0]
    assert matched_spec is spec
    assert det_box == [10.0, 10.0, 20.0, 20.0]


def test_skips_empty_unmatched_and_sizeless():
    gt_by_image = {"img1": [_spec("img1", "ann1", [10.0, 10.0, 20.0, 20.0])]}
    box = [[0.1, 0.1, 0.2, 0.2]]
    sized = {"img1": (100, 100)}
    m = _matcher()

    def matches(record, size_by_image):
        return list(match_predictions_to_gt([record], gt_by_image, size_by_image, m))

    assert matches(_record("L1/a.jpg", box, is_empty=True), sized) == []  # empty prediction
    assert matches(_record("L9/x.jpg", box), sized) == []  # path matches no image
    assert matches(_record("L1/a.jpg", box), {}) == []  # image has no recorded size


def test_no_box_clearing_the_threshold_yields_nothing():
    gt_by_image = {"img1": [_spec("img1", "ann1", [10.0, 10.0, 20.0, 20.0])]}
    size_by_image = {"img1": (100, 100)}
    # a detector box far from the GT box: no overlap, no match
    record = _record("L1/a.jpg", [[0.8, 0.8, 0.1, 0.1]])
    assert list(match_predictions_to_gt([record], gt_by_image, size_by_image, _matcher())) == []


def test_aligned_cache_rows_keeps_only_crops_with_both_vectors():
    # The ground-truth cache and the detector cache need not cover the same crops; only those in
    # both can be scored, and the three returned lists must stay row-aligned for the eval.
    gt = {"a.jpg": [1.0], "b.jpg": [2.0], "c.jpg": [3.0]}
    det = {"a.jpg": [10.0], "b.jpg": [20.0]}  # c.jpg is missing from the detector cache
    items = [("a.jpg", "elk"), ("b.jpg", "deer"), ("c.jpg", "bear"), ("d.jpg", "fox")]
    labels, gt_vectors, det_vectors = aligned_cache_rows(items, gt, det)
    # c.jpg (no detector vector) and d.jpg (in neither cache) drop; a.jpg and b.jpg survive aligned.
    assert labels == ["elk", "deer"]
    assert gt_vectors == [[1.0], [2.0]]
    assert det_vectors == [[10.0], [20.0]]
