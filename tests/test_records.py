"""Tests for normalizing SpeciesNet predictions into records."""

from pathlib import Path

from camera_trap_id.config import PipelineConfig
from camera_trap_id.records import load_predictions, normalize_prediction

FIXTURE = Path(__file__).parent / "fixtures" / "sample_predictions.json"


def _by_path():
    return {r.filepath: r for r in load_predictions(FIXTURE, PipelineConfig())}


def test_loads_all():
    assert len(load_predictions(FIXTURE, PipelineConfig())) == 6


def test_species_record():
    r = _by_path()["/data/oregon/img001.jpg"]
    assert not r.is_empty
    assert r.rank == "species"
    assert r.common_name == "mule deer"
    assert r.score == 0.93
    assert r.n_detections == 1
    assert len(r.boxes) == 1


def test_blank_record_is_empty():
    assert _by_path()["/data/oregon/img003.jpg"].is_empty


def test_failure_record():
    r = _by_path()["/data/oregon/img004.jpg"]
    assert r.is_failure
    assert "CLASSIFIER" in r.failures


def test_low_confidence_box_filtered():
    r = _by_path()["/data/oregon/img006.jpg"]
    # The single detection sits at conf 0.10, below the 0.2 threshold, so it is
    # not kept as an animal box, but it still counts toward n_detections.
    assert r.boxes == []
    assert r.n_detections == 1


def test_multi_detection_boxes():
    r = _by_path()["/data/oregon/img005.jpg"]
    assert len(r.boxes) == 2


def test_detector_threshold_filters_boxes_not_the_empty_decision():
    # An animal label with one box at conf 0.30.
    pred = {
        "filepath": "x.jpg",
        "prediction": "u;mammalia;artiodactyla;cervidae;odocoileus;hemionus;mule deer",
        "prediction_score": 0.9,
        "detections": [{"category": "1", "label": "animal", "conf": 0.30, "bbox": [0, 0, 1, 1]}],
    }
    strict = normalize_prediction(pred, PipelineConfig(detector_threshold=0.5))
    loose = normalize_prediction(pred, PipelineConfig(detector_threshold=0.1))
    # The threshold only filters the kept boxes.
    assert strict.boxes == []
    assert len(loose.boxes) == 1
    # It does not change the empty-vs-animal decision, which follows the blank label.
    assert strict.is_empty is False
    assert loose.is_empty is False
    assert strict.n_detections == loose.n_detections == 1
