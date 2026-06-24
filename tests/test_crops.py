"""Tests for the crop specs and the box geometry."""

from collections import Counter
from pathlib import Path

from camera_trap_id.crops import crop_filename, crop_specs, frame_box, slug, square_box
from camera_trap_id.dataset import load_coco

FIXTURE = Path(__file__).parent / "fixtures" / "coco_sample.json"


def test_crop_specs_skip_empty_and_boxless():
    specs = crop_specs(load_coco(FIXTURE))
    # a1, a2 (deer) and a4 (deer), a5 (elk) have boxes; a3 is empty with no box.
    assert len(specs) == 4
    assert Counter(s.category for s in specs) == {"deer": 3, "elk": 1}


def test_crop_specs_carry_location_for_the_split():
    specs = crop_specs(load_coco(FIXTURE))
    deer = [s for s in specs if s.category == "deer"]
    assert {s.location for s in deer} == {"L1", "L2"}


def test_crop_filename_is_flat_unique_and_deterministic():
    # COCO image ids are paths; the crop filename must not carry the slashes.
    a = crop_filename("COA_2019/site/img(1)", "a1")
    assert "/" not in a and "(" not in a and a.endswith(".jpg")
    assert a == crop_filename("COA_2019/site/img(1)", "a1")  # deterministic
    assert a != crop_filename("COA_2019/site/img(2)", "a1")  # distinct id -> distinct name
    assert a != crop_filename("COA_2019/site/img(1)", "a2")  # distinct box -> distinct name


def test_crop_filename_stays_short_for_very_long_ids():
    # Some filesystems cap a filename near 143 bytes, so it must stay short even
    # when the COCO ids are long paths.
    name = crop_filename("COA_2021/" + "x" * 300 + "/img.JPG", "ann_" + "y" * 300)
    assert len(name) <= 80
    assert "/" not in name and name.endswith(".jpg")


def test_square_box_is_square_and_centered():
    left, top, right, bottom = square_box([50, 100, 40, 20], 1000, 1000, pad=0.0)
    assert right - left == bottom - top == 40  # side is the longest box edge
    assert (left + right) // 2 == 70 and (top + bottom) // 2 == 110  # centered on the box


def test_square_box_pad_expands_and_clamps_at_edges():
    assert square_box([50, 100, 40, 20], 1000, 1000, pad=0.5) == (30, 70, 110, 150)  # side 80
    left, top, _, _ = square_box([0, 0, 40, 20], 1000, 1000, pad=0.0)
    assert left == 0 and top == 0  # clamped to the image at the corner


def test_square_box_of_a_zero_area_box_is_degenerate_not_crashing():
    # A zero-area annotation box yields a zero-area crop rect (left==right, top==bottom), which the
    # export script detects and skips; square_box itself must not crash or divide by zero.
    left, top, right, bottom = square_box([10, 10, 0, 0], 100, 100, pad=0.0)
    assert right == left and bottom == top


def test_frame_box_takes_the_centered_fraction():
    assert frame_box(100, 100, 1.0) == (0, 0, 100, 100)
    assert frame_box(100, 100, 0.5) == (25, 25, 75, 75)


def test_slug_lowercases_and_sanitizes():
    assert slug("Black-Tailed Deer") == "black_tailed_deer"
    assert slug("catharus species") == "catharus_species"
    assert slug("!!!") == "unknown"
    assert slug("!!!", default="x") == "x"
