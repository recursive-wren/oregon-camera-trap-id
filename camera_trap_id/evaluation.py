"""Run the held-out evaluation: join predictions to labels, map, and score.

Joins normalized predictions to the dataset metadata, restricts to the test split,
maps each prediction to an Oregon category, and reports classification metrics
(overall and per class), the empty-vs-animal detection metrics, the abstention rate
(non-empty predictions the model did not resolve to a species rank), and how many
predictions could not be mapped.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from camera_trap_id.bootstrap import Interval
from camera_trap_id.calibration import CalibrationReport, calibration
from camera_trap_id.dataset import ImageEntry
from camera_trap_id.mapping import UNMAPPED, map_label
from camera_trap_id.matching import RecordMatcher
from camera_trap_id.metrics import (
    COVERAGE_THRESHOLDS,
    ClassificationReport,
    CoveragePoint,
    DetectionReport,
    accuracy_vs_coverage,
    cluster_bootstrap_classification,
    evaluate_classification,
    evaluate_detection,
)
from camera_trap_id.records import DetectionRecord
from camera_trap_id.splits import Split, site_stem


@dataclass
class EvaluationResult:
    classification: ClassificationReport
    detection: DetectionReport
    n_evaluated: int
    n_unmatched: int
    n_unmapped: int
    n_abstained: int
    # Of the evaluated frames, how many got a usable Oregon label (were not
    # unmapped), and the accuracy on just those. This separates "SpeciesNet would
    # not commit" from "SpeciesNet committed and was wrong".
    n_committed: int = 0
    committed_accuracy: float = 0.0
    # Accuracy vs coverage as the prediction-score cutoff rises: the share
    # auto-accepted at a given confidence, and how accurate that slice is.
    confidence_curve: list[CoveragePoint] = field(default_factory=list)
    # SpeciesNet common name -> count, for predictions that did not map. Tells us
    # what to add to the mapping (taxa) versus genuine abstentions (animal, etc.).
    unmapped_labels: dict[str, int] = field(default_factory=dict)
    # A frame can hold several species but the model emits one label, so a prediction
    # counts as correct if it names any species present. n_multi_species is how many
    # evaluated frames have more than one species; single_species_accuracy is accuracy
    # over the frames with exactly one, so a reader can see the headline is not
    # distorted by the multi-species ones.
    n_multi_species: int = 0
    single_species_accuracy: float = 0.0
    # How well the committed prediction scores track the actual accuracy. The
    # coverage-vs-accuracy cutoff is only meaningful if confidence is calibrated.
    calibration: CalibrationReport | None = None
    # 95% cluster-bootstrap confidence intervals (resampling sites), computed only
    # when run_evaluation is asked for them. None means they were not requested.
    accuracy_ci: Interval | None = None
    macro_f1_ci: Interval | None = None


def true_category(entry: ImageEntry) -> str:
    """The representative ground-truth label for an image, or "empty" if it has none.

    An image can hold more than one species (none do in this survey, so the
    multi-species crediting below is inactive here). This returns the first by name, which
    run_evaluation uses to charge a miss when the prediction matches none of the
    present species. When the prediction does match a present species, that species
    is credited instead. See the README.
    """
    species = entry.species
    return species[0] if species else "empty"


def _resolve_label(
    record: DetectionRecord, entry: ImageEntry
) -> tuple[str, str, str | None, float | None]:
    """(true, predicted, unmapped_name, committed_score) for one matched record.

    Credits a hit on any species present in the frame (the model emits one label but a frame
    can hold several), charging the miss to the first species by name otherwise. unmapped_name
    is the SpeciesNet common name to tally when the prediction did not map to an Oregon category
    (else None); committed_score is the score for the coverage curve, or None when the
    prediction is unmapped (UNMAPPED is never committed).
    """
    predicted = map_label(record.label) if record.label else None
    unmapped_name: str | None = None
    if predicted is None:
        predicted = UNMAPPED
        unmapped_name = record.label.common_name if record.label else "(none)"
    present = entry.species
    true = predicted if predicted in present else true_category(entry)
    committed_score = (record.score or 0.0) if predicted != UNMAPPED else None
    return true, predicted, unmapped_name, committed_score


def run_evaluation(
    records: list[DetectionRecord],
    index: list[ImageEntry],
    split: Split | None = None,
    images_root: str | None = None,
    n_bootstrap: int = 0,
    bootstrap_seed: int = 0,
) -> EvaluationResult:
    """Evaluate predictions on the split: classification and empty-vs-animal detection metrics."""
    matcher = RecordMatcher(index, images_root)
    test_locations = set(split.test_locations) if split else None

    class_pairs: list[tuple[str, str]] = []
    detect_pairs: list[tuple[bool, bool]] = []
    committed_scored: list[tuple[str, str, float]] = []
    pairs_by_site: dict[str, list[tuple[str, str]]] = defaultdict(list)
    unmapped_labels: Counter[str] = Counter()
    n_unmatched = n_unmapped = n_abstained = 0
    n_multi_species = single_total = single_correct = 0

    for record in records:
        entry = matcher.match(record.filepath)
        if entry is None:
            n_unmatched += 1
            continue
        if test_locations is not None and entry.location not in test_locations:
            continue

        true, predicted, unmapped_name, committed_score = _resolve_label(record, entry)
        if unmapped_name is not None:
            n_unmapped += 1
            unmapped_labels[unmapped_name] += 1
        if committed_score is not None:
            committed_scored.append((true, predicted, committed_score))
        class_pairs.append((true, predicted))
        # Cluster the bootstrap by physical site (stem), collapsing a site's co-located -G/-T
        # cameras into one cluster, so the baseline CI resamples the same unit as the head's.
        site = site_stem(entry.location) if entry.location else ""
        pairs_by_site[site].append((true, predicted))
        detect_pairs.append((not entry.is_empty, not record.is_empty))
        if not record.is_empty and record.rank and record.rank != "species":
            n_abstained += 1
        present = entry.species
        if len(present) > 1:
            n_multi_species += 1
        elif len(present) == 1:
            single_total += 1
            if true == predicted:
                single_correct += 1

    committed_correct = sum(1 for true, pred, _ in committed_scored if true == pred)
    n_committed = len(committed_scored)

    accuracy_ci = macro_f1_ci = None
    if n_bootstrap > 0:
        accuracy_ci, macro_f1_ci = cluster_bootstrap_classification(
            list(pairs_by_site.values()), n_bootstrap, bootstrap_seed
        )

    return EvaluationResult(
        classification=evaluate_classification(class_pairs),
        detection=evaluate_detection(detect_pairs),
        n_evaluated=len(class_pairs),
        n_unmatched=n_unmatched,
        n_unmapped=n_unmapped,
        n_abstained=n_abstained,
        n_committed=n_committed,
        committed_accuracy=committed_correct / n_committed if n_committed else 0.0,
        confidence_curve=accuracy_vs_coverage(
            committed_scored, len(class_pairs), COVERAGE_THRESHOLDS
        ),
        unmapped_labels=dict(unmapped_labels),
        n_multi_species=n_multi_species,
        single_species_accuracy=single_correct / single_total if single_total else 0.0,
        calibration=calibration([(true == pred, score) for true, pred, score in committed_scored]),
        accuracy_ci=accuracy_ci,
        macro_f1_ci=macro_f1_ci,
    )
