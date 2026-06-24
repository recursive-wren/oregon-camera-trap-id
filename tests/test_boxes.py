"""Tests for the IoU box matcher used by the detector-box evaluation."""

from camera_trap_id.boxes import iou, match_boxes


def test_iou_identical_is_one():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0


def test_iou_disjoint_is_zero():
    assert iou([0, 0, 10, 10], [20, 20, 10, 10]) == 0.0


def test_iou_half_offset_overlap():
    # [0,0,10,10] and [5,0,10,10] share a 5x10 area; union is 100 + 100 - 50 = 150.
    assert abs(iou([0, 0, 10, 10], [5, 0, 10, 10]) - 50 / 150) < 1e-9


def test_iou_of_a_degenerate_box_is_zero_not_a_crash():
    # A zero-area (degenerate) box shares no area, so IoU is 0; safe_div guards the zero union,
    # so even degenerate-vs-degenerate does not divide by zero.
    assert iou([0, 0, 0, 0], [0, 0, 10, 10]) == 0.0
    assert iou([5, 5, 10, 0], [0, 0, 10, 10]) == 0.0
    assert iou([0, 0, 0, 0], [0, 0, 0, 0]) == 0.0


def test_match_pairs_each_box_once_by_best_iou():
    gt = [[0, 0, 10, 10], [100, 100, 10, 10]]
    det = [[1, 1, 10, 10], [101, 101, 10, 10], [0, 0, 3, 3]]  # third is a near-miss on gt0
    pairs = match_boxes(gt, det, threshold=0.3)
    assert set(pairs) == {(0, 0), (1, 1)}  # gt0->det0 and gt1->det1; the near-miss is dropped


def test_match_respects_threshold():
    # A small corner overlap is below 0.5 IoU, so nothing matches.
    assert match_boxes([[0, 0, 10, 10]], [[8, 8, 10, 10]], threshold=0.5) == []
