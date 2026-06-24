"""Box geometry for matching detector boxes to ground-truth boxes.

The detector-box evaluation needs to decide which MegaDetector box corresponds to which
ground-truth animal box, so it can borrow the ground-truth label. These are pure
functions on absolute [x, y, w, h] pixel boxes, so the matching can be tested without
images.
"""

from __future__ import annotations

from camera_trap_id.numeric import safe_div


def iou(a: list[float], b: list[float]) -> float:
    """Intersection-over-union of two absolute [x, y, w, h] boxes."""
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return safe_div(inter, union)


def match_boxes(
    gt_boxes: list[list[float]], det_boxes: list[list[float]], threshold: float = 0.5
) -> list[tuple[int, int]]:
    """Greedily pair ground-truth and detector boxes by IoU, highest first.

    Returns (gt_index, det_index) pairs. Each box is used at most once, and only pairs
    with IoU at or above the threshold are kept, so a detector box with no good
    ground-truth overlap (a false positive) is left unmatched.
    """
    candidates = sorted(
        (
            (score, gi, di)
            for gi, gt in enumerate(gt_boxes)
            for di, det in enumerate(det_boxes)
            if (score := iou(gt, det)) >= threshold
        ),
        reverse=True,
    )
    used_gt: set[int] = set()
    used_det: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for _, gi, di in candidates:
        if gi in used_gt or di in used_det:
            continue
        used_gt.add(gi)
        used_det.add(di)
        pairs.append((gi, di))
    return pairs
