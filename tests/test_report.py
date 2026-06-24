"""Tests for rendering an evaluation result as JSON and as markdown."""

import json

from camera_trap_id.dataset import ImageEntry
from camera_trap_id.evaluation import run_evaluation
from camera_trap_id.labels import parse_species_label
from camera_trap_id.records import DetectionRecord
from camera_trap_id.report import (
    detection_to_markdown,
    end_to_end_markdown,
    sequences_markdown,
    split_variance_markdown,
    to_json,
    to_markdown,
    write_report,
)

DEER = "u;mammalia;artiodactyla;cervidae;odocoileus;hemionus;mule deer"
BLANK = "u;;;;;;blank"
SHREW = "u;mammalia;eulipotyphla;soricidae;sorex;vagrans;vagrant shrew"


def _result(n_bootstrap=0):
    entries = [
        ImageEntry("1", "L1/A.jpg", "L1", "2019-06-01 05:00:00", "s1", 0, ["black-tailed deer"], 1),
        ImageEntry("2", "L2/C.jpg", "L2", "2019-06-02 22:00:00", "s2", 0, ["empty"], 0),
        ImageEntry("3", "L3/D.jpg", "L3", "2019-06-03 18:00:00", "s3", 0, ["small mammal"], 1),
    ]
    records = [
        DetectionRecord(
            filepath="root/L1/A.jpg",
            is_empty=False,
            is_failure=False,
            common_name="mule deer",
            rank="species",
            score=0.9,
            label=parse_species_label(DEER),
            n_detections=1,
            boxes=[[0, 0, 1, 1]],
        ),
        DetectionRecord(
            filepath="root/L2/C.jpg",
            is_empty=True,
            is_failure=False,
            common_name="blank",
            rank="blank",
            score=0.99,
            label=parse_species_label(BLANK),
            n_detections=0,
            boxes=[],
        ),
        DetectionRecord(
            filepath="root/L3/D.jpg",
            is_empty=False,
            is_failure=False,
            common_name="shrew",
            rank="species",
            score=0.5,
            label=parse_species_label(SHREW),
            n_detections=1,
            boxes=[[0, 0, 1, 1]],
        ),
    ]
    return run_evaluation(records, entries, split=None, images_root="root", n_bootstrap=n_bootstrap)


def _animal_only_result():
    """A result whose split holds no empty frames, to exercise the no-empties report branch."""
    entries = [
        ImageEntry("1", "L1/A.jpg", "L1", "2019-06-01 05:00:00", "s1", 0, ["black-tailed deer"], 1),
        ImageEntry("3", "L3/D.jpg", "L3", "2019-06-03 18:00:00", "s3", 0, ["small mammal"], 1),
    ]
    records = [
        DetectionRecord(
            filepath="root/L1/A.jpg",
            is_empty=False,
            is_failure=False,
            common_name="mule deer",
            rank="species",
            score=0.9,
            label=parse_species_label(DEER),
            n_detections=1,
            boxes=[[0, 0, 1, 1]],
        ),
        DetectionRecord(
            filepath="root/L3/D.jpg",
            is_empty=False,
            is_failure=False,
            common_name="shrew",
            rank="species",
            score=0.5,
            label=parse_species_label(SHREW),
            n_detections=1,
            boxes=[[0, 0, 1, 1]],
        ),
    ]
    return run_evaluation(records, entries, split=None, images_root="root")


def _species_table_rows(md: str) -> int:
    """Count the data rows in the per-class species table."""
    lines = md.splitlines()
    start = lines.index("| category | precision | recall | f1 | support |")
    count = 0
    for line in lines[start + 2 :]:  # skip the header and the separator row
        if not line.startswith("|"):
            break
        count += 1
    return count


def test_to_json_is_serializable_and_carries_the_metrics():
    result = _result()
    data = to_json(result)

    assert json.loads(json.dumps(data)) == data  # round-trips as JSON
    assert data["n_evaluated"] == result.n_evaluated
    assert data["classification"]["accuracy"] == result.classification.accuracy
    assert data["detection"]["tp"] == result.detection.tp
    assert data["n_multi_species"] == result.n_multi_species
    assert data["single_species_accuracy"] == result.single_species_accuracy
    assert data["calibration"]["ece"] == result.calibration.ece
    assert len(data["calibration"]["bins"]) == 10
    assert data["accuracy_ci"] is None  # not requested by default
    # The shrew is not in the mapping, so it shows up as an unmapped label.
    assert data["unmapped_labels"]["vagrant shrew"] == 1
    curve = data["confidence_curve"]
    assert curve and set(curve[0]) == {"threshold", "coverage", "accuracy", "n"}
    # The tuple-keyed confusion dict must serialize to [true, pred, count] rows
    # whose counts sum to the number of evaluated images.
    confusion = data["classification"]["confusion"]
    assert all(len(row) == 3 for row in confusion)
    assert sum(row[2] for row in confusion) == result.n_evaluated
    per_class_labels = {row["label"] for row in data["classification"]["per_class"]}
    assert {"black-tailed deer", "empty", "small mammal"} <= per_class_labels


def test_to_json_carries_bootstrap_cis_when_requested():
    data = to_json(_result(n_bootstrap=100))
    ci = data["accuracy_ci"]
    assert ci["low"] <= ci["point"] <= ci["high"]


def test_to_markdown_shows_ci_line_when_bootstrapped():
    assert "95% CI (site bootstrap)" in to_markdown(_result(n_bootstrap=100))


def test_to_markdown_has_the_expected_sections():
    md = to_markdown(_result())

    assert md.startswith("# Evaluation")
    for heading in (
        "## Species classification",
        "## Confidence and coverage",
        "## Empty vs animal detection",
        "## Top unmapped predictions",
        "## Calibration",
    ):
        assert heading in md
    assert "vagrant shrew" in md
    assert "per-frame species accuracy" in md  # the no-multi-species branch (fixture has none)


def test_to_markdown_top_limits_per_class_rows():
    result = _result()
    assert _species_table_rows(to_markdown(result, top=1)) == 1
    assert _species_table_rows(to_markdown(result, top=50)) > 1


def test_to_markdown_omits_the_empty_lift_note_when_split_has_no_empties():
    # The site-disjoint split is animal-only; the report must not claim empties lifted the
    # accuracy when the same report states there are none (the #4 self-contradiction).
    md = to_markdown(_animal_only_result())
    assert "this split holds no empty frames" in md
    assert "empty frames included" not in md
    assert "the easy class, which lifts it" not in md


def test_detection_to_markdown_reports_the_full_set_block_with_its_caveat():
    md = detection_to_markdown(_result())
    assert md.startswith("# Empty vs animal detection (full set)")
    # the caveat is baked into the artifact so the number cannot be read without it
    assert "within-camera" in md
    assert "MegaDetector is used as-is" in md
    # fixture: 2 animals both detected, 1 empty correctly called empty
    assert "Precision 1.000, recall 1.000, f1 1.000." in md
    assert "tp=2 fp=0 fn=0 tn=1." in md


def test_end_to_end_markdown_folds_detector_recall_into_the_head():
    md = end_to_end_markdown(
        100, 86, 79, 0.65, by_support=[("many", 90, 80, 75), ("few", 10, 6, 4)]
    )
    assert md.startswith("# End-to-end species ID on the animal stream")
    assert "recall 0.860" in md  # 86 of 100 localized
    assert "0.790 of test animals" in md  # 79 of 100 end to end, detector misses counted
    assert "macro-F1 0.650" in md  # end-to-end macro-F1 reported alongside accuracy
    # the scope limit (empties unmeasurable here) is baked into the artifact
    assert "Within-camera empty rejection" in md and "results/detection.md" in md
    assert "many" in md and "few" in md  # by-support table renders


def test_sequences_markdown_shows_both_units_and_the_lift_from_the_passed_numbers():
    md = sequences_markdown(
        n_crops=100,
        n_events=30,
        crops_per_event=3.33,
        timed=100,
        gap_minutes=30,
        per_crop_accuracy=0.892,
        per_crop_macro_f1=0.712,
        per_event_accuracy=0.907,
        per_event_macro_f1=0.736,
    )
    assert md.startswith("# Sequence (burst) aggregation")
    assert "100 crops" in md and "30 bursts" in md
    assert "0.892" in md and "0.907" in md
    assert "+1.5 points" in md  # accuracy lift, computed from the passed numbers
    assert "calibrated" in md  # states the burst votes on the temperature-scaled surface


def test_split_variance_markdown_reads_the_headline_from_the_cell_sweep():
    cell_acc = [0.830, 0.850, 0.860, 0.860, 0.867, 0.873, 0.880, 0.885]
    cell_f1 = [0.640, 0.650, 0.660, 0.670, 0.677, 0.678, 0.700, 0.710]
    station_acc = [0.850, 0.871, 0.900]
    station_f1 = [0.660, 0.695, 0.730]
    md = split_variance_markdown(
        cell_acc, cell_f1, station_acc, station_f1, headline_seed=5, test_fraction=0.2
    )
    assert "## The headline band: cell-level draws" in md
    assert "## The finer by-station sweep" in md
    assert "seed 5" in md
    assert "0.873" in md  # cell_acc[5], the headline accuracy read straight from the sweep
    assert "0.678" in md  # cell_f1[5], the headline macro-F1


def test_band_uses_a_true_median_for_an_even_number_of_draws():
    # The cell-level sweep has an even number of draws (8). The band's median must average the
    # two middle draws, not return the upper-middle order statistic, so the headline is not
    # compared against a "median" biased one rank high. Odd counts (the 25-draw by-station
    # sweep) are unaffected.
    from camera_trap_id.report import _band

    assert _band([1.0, 2.0, 3.0, 4.0]) == (2.5, 1.0, 4.0)  # even: averaged middle, not 3.0
    assert _band([1.0, 2.0, 3.0]) == (2.0, 1.0, 3.0)  # odd: the middle draw


def test_write_report_creates_parents_and_writes(tmp_path):
    out = write_report(tmp_path / "nested" / "r.md", "hello")
    assert out == tmp_path / "nested" / "r.md"
    assert out.read_text() == "hello"
