"""Golden end-to-end test: real JSON in, pinned metrics out.

Most other tests hand-build DetectionRecords, which skips the parse -> map ->
match -> score chain where the real bugs live (the genus+epithet binomial bug
was exactly here). This runs the actual fixtures through load_records_and_index
and run_evaluation and pins the resulting numbers, all hand-verifiable from the
four images in the fixtures.
"""

from pathlib import Path

from camera_trap_id.evaluation import run_evaluation
from camera_trap_id.loading import load_records_and_index

FIXTURES = Path(__file__).parent / "fixtures"


def _run():
    records, index = load_records_and_index(
        FIXTURES / "e2e_predictions.json", FIXTURES / "e2e_coco.json"
    )
    # split=None scores every matched image; images_root strips the prediction prefix.
    return run_evaluation(records, index, split=None, images_root="imgs")


def test_end_to_end_classification_metrics():
    result = _run()
    assert result.n_evaluated == 4
    assert result.n_unmatched == 0
    assert result.n_unmapped == 0
    assert result.n_abstained == 0
    # A deer right, a coyote right, an empty right, a deer called coyote: 3/4.
    assert result.classification.accuracy == 0.75
    # Per-class F1s are 2/3 (deer), 2/3 (coyote), 1 (empty); macro mean is 7/9.
    assert abs(result.classification.macro_f1 - 7 / 9) < 1e-9
    # All four fixture frames are single-species, so none are multi-species and the
    # single-species accuracy covers the three animals (deer, coyote right; deer wrong).
    assert result.n_multi_species == 0
    assert abs(result.single_species_accuracy - 2 / 3) < 1e-9


def test_end_to_end_commit_and_confusion():
    result = _run()
    assert result.n_committed == 4
    assert result.committed_accuracy == 0.75
    # The one error is a black-tailed deer classified as a coyote.
    assert result.classification.confusion[("black-tailed deer", "coyote")] == 1
    total = sum(result.classification.confusion.values())
    assert total == result.n_evaluated


def test_end_to_end_detection_metrics():
    result = _run()
    d = result.detection
    # Three animals and one empty, all called correctly empty-vs-animal.
    assert (d.tp, d.fp, d.fn, d.tn) == (3, 0, 0, 1)
    assert d.precision == 1.0
    assert d.recall == 1.0
    assert d.f1 == 1.0
