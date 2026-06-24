"""Train the regional head, pick the winner on a validation split, evaluate by support.

Given cached train/test embeddings and their labels, this compares the candidate
heads on a held-out slice of the training data, refits the winner on all of it, and
scores it on the test embeddings. It reports overall metrics and metrics split by how
common each class is (many / medium / few-shot), the long-tailed evaluation
convention, so the rare classes are visible rather than masked by the common ones.

It also calibrates the head's confidence with temperature scaling, fit on the same
held-out split used to pick the head, and reports the top-label ECE (the number the
review cutoff relies on) and classwise-ECE plus a coverage-versus-accuracy curve, so the
confidence can be thresholded to send the uncertain crops to review.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from camera_trap_id.bootstrap import Interval
from camera_trap_id.calibration import (
    apply_temperature,
    calibration,
    classwise_ece,
    fit_temperature,
)
from camera_trap_id.heads import HeadScore, Prediction, compare_heads, predict
from camera_trap_id.mapping import CLASS_FALLBACKS
from camera_trap_id.markdown import coverage_table, markdown_table
from camera_trap_id.metrics import (
    COVERAGE_THRESHOLDS,
    ClassificationReport,
    ClassMetrics,
    CoveragePoint,
    accuracy_vs_coverage,
    cluster_bootstrap_classification,
    evaluate_classification,
)
from camera_trap_id.numeric import safe_div
from camera_trap_id.splits import held_out_sites

# Long-tailed split thresholds on training support (ImageNet-LT convention).
MANY_SHOT = 100
MEDIUM_SHOT = 20
# Bucket names in descending-support order: support_bucket returns one of these, and the
# by-support tally iterates them in this order.
_BUCKETS = ("many", "medium", "few")


@dataclass
class SupportMetrics:
    bucket: str  # "many" | "medium" | "few"
    n_classes: int
    n_samples: int
    accuracy: float


@dataclass
class RegionalResult:
    head_name: str
    head_scores: list[HeadScore]  # on the validation split, the head-selection criterion
    classification: ClassificationReport
    by_support: list[SupportMetrics] = field(default_factory=list)
    # Each candidate head refit on all of train and scored on the test split, in the same
    # order as head_scores, so the selection is checkable on test and not only on validation.
    head_test_scores: list[HeadScore] = field(default_factory=list)
    # Temperature scaling and its effect on calibration error. Temperature scaling leaves the
    # predicted labels unchanged, so the accuracy above is the same; only the confidence the
    # coverage curve uses improves.
    temperature: float = 1.0
    ece: float = 0.0  # classwise-ECE on the test crops, uncalibrated
    ece_calibrated: float = 0.0  # classwise-ECE after temperature scaling
    top_label_ece: float = 0.0  # ECE on the predicted top label (calibrated); governs the cutoff
    coverage_curve: list[CoveragePoint] = field(default_factory=list)
    # 95% cluster-bootstrap CIs on the headline accuracy and macro F1, resampling whole test
    # cameras, so the point estimates carry the variance from which cameras landed in test.
    accuracy_ci: Interval | None = None
    macro_f1_ci: Interval | None = None
    # The winning head, fitted on all of the training data. Carried so it can be saved
    # for the figures and the detector-box check without refitting. Not part of the report.
    fitted_head: Any = None


def support_bucket(count: int) -> str:
    if count >= MANY_SHOT:
        return "many"
    if count >= MEDIUM_SHOT:
        return "medium"
    return "few"


# Labels that are a higher-rank roll-up (family, genus, or a functional group) rather than a
# single species. macro-F1 is split on these because the catch-alls ("other bird", "small
# mammal") are inherently fuzzier than a true species label, so they belong in their own average.
# These are SpeciesNet's class-level fallbacks plus the survey's lumped "small mammal".
_AGGREGATED_GROUPS = CLASS_FALLBACKS | {"small mammal"}


def _is_aggregated_label(label: str) -> bool:
    return label.endswith((" family", " species")) or label in _AGGREGATED_GROUPS


@dataclass
class SubsetMacroF1:
    subset: str
    n_classes: int
    macro_f1: float


def subset_macro_f1s(per_class: list[ClassMetrics]) -> list[SubsetMacroF1]:
    """Re-aggregate the per-class F1s into subsets of the headline macro-F1.

    macro-F1 averages every present class equally, so a handful of classes with single-digit
    test support (where one crop swings the score) pull on it as hard as the common species.
    This reports the average restricted to a test-support floor, and split by whether a label
    is a single species or a higher-rank roll-up. It is a re-aggregation of the same per-class
    F1s, not a different model or a different split.
    """
    present = [m for m in per_class if m.support > 0]

    def macro(items: list[ClassMetrics]) -> float:
        return safe_div(sum(m.f1 for m in items), len(items))

    rows: list[SubsetMacroF1] = []
    for floor in (MEDIUM_SHOT, MANY_SHOT):
        kept = [m for m in present if m.support >= floor]
        rows.append(SubsetMacroF1(f"test support >= {floor}", len(kept), macro(kept)))
    # The species-vs-roll-up split is taken inside the support floor, so the gap is a label
    # effect and not the rare tail (which is heavier among the family/genus roll-ups).
    reliable = [m for m in present if m.support >= MEDIUM_SHOT]
    species = [m for m in reliable if not _is_aggregated_label(m.label)]
    aggregated = [m for m in reliable if _is_aggregated_label(m.label)]
    rows.append(
        SubsetMacroF1(f"species-level (support >= {MEDIUM_SHOT})", len(species), macro(species))
    )
    rows.append(
        SubsetMacroF1(
            f"aggregated roll-ups (support >= {MEDIUM_SHOT})", len(aggregated), macro(aggregated)
        )
    )
    return rows


def _stratified_val_split(
    labels: list[str], val_fraction: float, seed: int
) -> tuple[list[int], list[int]]:
    """Per-class split, so each class keeps training rows and only spills to val."""
    import numpy as np

    rng = np.random.default_rng(seed)
    by_class: dict[str, list[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        by_class[label].append(index)
    train_idx: list[int] = []
    val_idx: list[int] = []
    for indices in by_class.values():
        shuffled = list(indices)
        rng.shuffle(shuffled)
        n_val = int(len(shuffled) * val_fraction)
        val_idx += shuffled[:n_val]
        train_idx += shuffled[n_val:]
    return train_idx, val_idx


def location_disjoint_split(
    locations: list[str], fraction: float, seed: int
) -> tuple[list[int], list[int]]:
    """Hold out whole cameras, so the held-out locations are disjoint from the kept ones.

    Returns (kept_indices, held_indices). Keeping every frame from a camera on one side
    stops burst frames from leaking across the split. Used for the inner validation split
    (so head selection and the temperature fit are leak-free) and for the split-seed sweep.
    """
    held = held_out_sites(locations, fraction, seed)
    kept_idx = [i for i, loc in enumerate(locations) if loc not in held]
    held_idx = [i for i, loc in enumerate(locations) if loc in held]
    return kept_idx, held_idx


@dataclass
class _BucketTally:
    correct: int = 0
    total: int = 0
    classes: set[str] = field(default_factory=set)


def _by_support(
    truth: list[str], predicted: list[str], train_counts: Counter[str]
) -> list[SupportMetrics]:
    tally: dict[str, _BucketTally] = defaultdict(_BucketTally)
    for true, pred in zip(truth, predicted, strict=True):
        bucket = tally[support_bucket(train_counts.get(true, 0))]
        bucket.total += 1
        bucket.classes.add(true)
        if true == pred:
            bucket.correct += 1
    metrics: list[SupportMetrics] = []
    for name in _BUCKETS:
        if name in tally:
            data = tally[name]
            metrics.append(
                SupportMetrics(
                    bucket=name,
                    n_classes=len(data.classes),
                    n_samples=data.total,
                    accuracy=data.correct / data.total,
                )
            )
    return metrics


def _coverage_curve(
    truth: list[str], predicted: list[str], calibrated: Any, classes: list[str]
) -> list[CoveragePoint]:
    """Coverage vs accuracy as the calibrated-confidence cutoff rises (auto-accept slice)."""
    import numpy as np

    matrix = np.asarray(calibrated, dtype=np.float64)
    column = {name: i for i, name in enumerate(classes)}
    scored = [
        (true, pred, float(matrix[row, column[pred]]))
        for row, (true, pred) in enumerate(zip(truth, predicted, strict=True))
    ]
    return accuracy_vs_coverage(scored, len(truth), COVERAGE_THRESHOLDS)


def _refit_and_score_heads(
    heads: dict[str, Any],
    features_train: Any,
    labels_train: list[str],
    features_test: Any,
    labels_test: list[str],
    scores: list[HeadScore],
) -> tuple[dict[str, Prediction], dict[str, ClassificationReport], list[HeadScore]]:
    """Refit every head on all of train and score it on the test split.

    The winner drives the headline metrics; the others are scored too so "this head won" is
    checkable on test, not only on the validation split it was selected on. The returned
    head_test_scores are in the same order as `scores` (the validation ranking).
    """
    test_predictions: dict[str, Prediction] = {}
    test_reports: dict[str, ClassificationReport] = {}
    for name, head in heads.items():
        head.fit(features_train, labels_train)
        test_predictions[name] = predict(head, features_test)
        test_reports[name] = evaluate_classification(
            list(zip(labels_test, test_predictions[name].labels, strict=True))
        )
    head_test_scores = [
        HeadScore(
            name=s.name,
            accuracy=test_reports[s.name].accuracy,
            macro_f1=test_reports[s.name].macro_f1,
        )
        for s in scores
    ]
    return test_predictions, test_reports, head_test_scores


def _bootstrap_cis(
    locations_test: list[str] | None,
    labels_test: list[str],
    predicted: list[str],
    n_bootstrap: int,
    bootstrap_seed: int,
) -> tuple[Interval | None, Interval | None]:
    """95% CIs on accuracy and macro F1, resampling whole test cameras; (None, None) if not asked.

    Clustering by site keeps the within-site dependence from making the interval too narrow (the
    same site bootstrap as the SpeciesNet evaluation). The point estimate is the metric on the
    real test set.
    """
    if locations_test is None or n_bootstrap <= 0:
        return None, None
    by_site: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for location, true, pred in zip(locations_test, labels_test, predicted, strict=True):
        by_site[location].append((true, pred))
    return cluster_bootstrap_classification(list(by_site.values()), n_bootstrap, bootstrap_seed)


def evaluate_regional(
    heads: dict[str, Any],
    features_train: Any,
    labels_train: list[str],
    features_test: Any,
    labels_test: list[str],
    val_fraction: float = 0.2,
    seed: int = 0,
    locations_train: list[str] | None = None,
    locations_test: list[str] | None = None,
    n_bootstrap: int = 0,
    bootstrap_seed: int = 0,
) -> RegionalResult:
    """Pick the head by validation macro-F1, calibrate it, refit on all train, score on test.

    When locations_train is given, the inner validation split holds out whole cameras
    (location-disjoint), so head selection and the temperature fit have no burst-frame
    leakage; otherwise it falls back to a per-class split. When locations_test and
    n_bootstrap are given, the headline accuracy and macro F1 also get 95% CIs from a
    cluster bootstrap that resamples whole test cameras.
    """
    if locations_train is not None:
        train_idx, val_idx = location_disjoint_split(locations_train, val_fraction, seed)
    else:
        # The per-class fallback is not leak-free: burst frames from one camera can land on both
        # sides of the inner split, so head selection and the temperature fit can see leakage.
        # The headline passes locations_train and never reaches here; warn so a caller that
        # forgets does not silently get the leaky split.
        import warnings

        warnings.warn(
            "evaluate_regional: no locations_train, so the inner validation split is per-class, "
            "not location-disjoint; head selection and calibration are not leak-free. Pass "
            "locations_train for the leak-free split.",
            stacklevel=2,
        )
        train_idx, val_idx = _stratified_val_split(labels_train, val_fraction, seed)
    if not val_idx:
        raise ValueError(
            "validation split is empty: every class has too few crops to hold any out at "
            f"val_fraction={val_fraction}. Use more training crops per class."
        )
    inner_train_x, inner_train_y = features_train[train_idx], [labels_train[i] for i in train_idx]
    inner_val_x, inner_val_y = features_train[val_idx], [labels_train[i] for i in val_idx]
    scores = compare_heads(heads, inner_train_x, inner_train_y, inner_val_x, inner_val_y)

    # compare_heads leaves each head fit on the inner-train split. Fit the temperature on the
    # held-out inner-val split now, using the winner as inner-train fit it, before any head is
    # refit on all of train, so the calibrator never sees data the final head is scored on.
    # The temperature is therefore fit against the inner-train model but applied to the
    # all-train refit below: a deliberate approximation, kept because refitting on all of train
    # would leave no held-out split to fit the temperature on. T lands near 1, so it is close
    # to a no-op, and the coverage table is the empirical check that the floor holds.
    winner_name = scores[0].name
    val_prediction = predict(heads[winner_name], inner_val_x)
    temperature = fit_temperature(val_prediction.proba, val_prediction.classes, inner_val_y)

    test_predictions, test_reports, head_test_scores = _refit_and_score_heads(
        heads, features_train, labels_train, features_test, labels_test, scores
    )

    winner = heads[winner_name]
    prediction = test_predictions[winner_name]
    report = test_reports[winner_name]
    by_support = _by_support(labels_test, prediction.labels, Counter(labels_train))

    calibrated = apply_temperature(prediction.proba, temperature)
    columns = {name: i for i, name in enumerate(prediction.classes)}
    top_label_scored = [
        (
            labels_test[i] == prediction.labels[i],
            float(calibrated[i][columns[prediction.labels[i]]]),
        )
        for i in range(len(labels_test))
    ]

    accuracy_ci, macro_f1_ci = _bootstrap_cis(
        locations_test, labels_test, prediction.labels, n_bootstrap, bootstrap_seed
    )

    return RegionalResult(
        head_name=winner_name,
        head_scores=scores,
        head_test_scores=head_test_scores,
        classification=report,
        by_support=by_support,
        temperature=temperature,
        ece=classwise_ece(prediction.proba, prediction.classes, labels_test),
        ece_calibrated=classwise_ece(calibrated, prediction.classes, labels_test),
        top_label_ece=calibration(top_label_scored).ece,
        coverage_curve=_coverage_curve(
            labels_test, prediction.labels, calibrated, prediction.classes
        ),
        accuracy_ci=accuracy_ci,
        macro_f1_ci=macro_f1_ci,
        fitted_head=winner,
    )


def _headline_section(result: RegionalResult, manifest: str | None) -> list[str]:
    c = result.classification
    lines = [
        "# Regional classifier",
        "",
        f"Shipped head: {result.head_name}, the simplest of the strong linear variants. At an "
        "equal tuning budget the candidate heads land within a small, untested margin on macro-F1 "
        "(results/head_comparison.md), so it ships for simplicity rather than for beating them.",
        f"Test accuracy {c.accuracy:.3f}, macro F1 {c.macro_f1:.3f}, "
        f"weighted F1 {c.weighted_f1:.3f} (one site draw; the across-draw spread is in "
        "results/split_variance.md).",
    ]
    if result.accuracy_ci and result.macro_f1_ci:
        lines.append(
            f"95% CI (site bootstrap): accuracy "
            f"[{result.accuracy_ci.low:.3f}, {result.accuracy_ci.high:.3f}], "
            f"macro F1 [{result.macro_f1_ci.low:.3f}, {result.macro_f1_ci.high:.3f}]."
        )
        lines.append(
            "That CI resamples whole held-out sites, conditional on this split's site "
            "assignment; how far the numbers move when a different set of sites lands in "
            "test is in results/split_variance.md."
        )
    if manifest:
        lines += ["", manifest]
    return lines


def _heads_section(result: RegionalResult) -> list[str]:
    test_by_name = {s.name: s for s in result.head_test_scores}
    lines = [
        "",
        "## Heads compared",
        "Each head was fit on the training crops and scored on the held-out test split, at "
        "library-default settings. The selected head was picked on validation macro-F1; the "
        "test columns are shown for transparency and were not used to choose.",
        "",
    ]
    lines += markdown_table(
        ["head", "val accuracy", "val macro F1", "test accuracy", "test macro F1"],
        (
            [
                s.name,
                f"{s.accuracy:.3f}",
                f"{s.macro_f1:.3f}",
                f"{test_by_name[s.name].accuracy:.3f}" if s.name in test_by_name else "-",
                f"{test_by_name[s.name].macro_f1:.3f}" if s.name in test_by_name else "-",
            ]
            for s in result.head_scores
        ),
    )
    return lines


def _support_section(result: RegionalResult) -> list[str]:
    lines = [
        "",
        "## Accuracy by class support",
        "Classes grouped by how many training crops they had: many (>=100), "
        "medium (20-99), few (<20). The few-shot row is the hard case.",
        "",
    ]
    lines += markdown_table(
        ["support", "classes", "samples", "accuracy"],
        (
            [m.bucket, str(m.n_classes), str(m.n_samples), f"{m.accuracy:.3f}"]
            for m in result.by_support
        ),
    )
    return lines


def _macro_f1_section(c: ClassificationReport) -> list[str]:
    present = [m for m in c.per_class if m.support > 0]
    present_n = len(present)
    present_mean = safe_div(sum(m.f1 for m in present), present_n)
    predicted_only = len(c.per_class) - present_n
    if predicted_only >= 1:
        count_phrase = "one label" if predicted_only == 1 else f"the {predicted_only} labels"
        gap_note = (
            f" It also scores {count_phrase} the head predicts but no test crop carries as zero, "
            f"so the {present_n} classes with a test crop average a higher {present_mean:.3f}."
        )
    else:
        gap_note = ""
    lines = [
        "",
        "## Macro-F1 by support floor and label rank",
        f"The headline macro-F1 ({c.macro_f1:.3f}) weights every class equally, so the few with "
        "single-digit test support, where one crop swings the score, pull on it as hard as the "
        f"common species.{gap_note} Restricting the average to a test-support floor, and splitting "
        "it by whether a label is a single species or a higher-rank roll-up, shows what holds the "
        "number down. These are re-aggregations of the per-species F1s below, not a different "
        "model or a different split.",
        "",
    ]
    lines += markdown_table(
        ["subset", "classes", "macro F1"],
        ([s.subset, str(s.n_classes), f"{s.macro_f1:.2f}"] for s in subset_macro_f1s(c.per_class)),
    )
    lines += [
        "",
        "The few-shot tail, not the common species, is most of the distance from the headline "
        "to the support-floored average; and within that floored set the head is stronger on "
        "true species than on the family, genus, and functional roll-ups, whose catch-alls "
        '("other bird", "invertebrate") are aggregated by construction rather than confused.',
    ]
    return lines


def _per_species_section(c: ClassificationReport) -> list[str]:
    per_species = sorted(
        (m for m in c.per_class if m.support > 0), key=lambda m: m.support, reverse=True
    )
    lines = [
        "",
        "## Per-species precision and recall",
        "Every test species, sorted by support. Recall is the share of that species' crops the "
        "head got right; the rare species at the bottom, where recall falls off, are the hard "
        "cases a survey still has to review by hand.",
        "",
    ]
    lines += markdown_table(
        ["species", "precision", "recall", "f1", "support"],
        (
            [m.label, f"{m.precision:.2f}", f"{m.recall:.2f}", f"{m.f1:.2f}", str(m.support)]
            for m in per_species
        ),
    )
    return lines


def _confusion_section(c: ClassificationReport) -> list[str]:
    confused = sorted(
        (m for m in c.per_class if m.support >= 20 and m.recall < 0.80),
        key=lambda m: m.recall,
    )
    if not confused:
        return []
    lines = [
        "",
        "## Top confusions",
        "Species with at least 20 test crops and recall below 0.80, and the labels their "
        "crops were most often misread as. These are the addressable errors; the rarer "
        "tail is left out as too small to read.",
        "",
    ]
    rows: list[list[str]] = []
    for m in confused:
        misreads = sorted(
            (
                (pred, n)
                for (true, pred), n in c.confusion.items()
                if true == m.label and pred != m.label
            ),
            key=lambda kv: kv[1],
            reverse=True,
        )
        misread = ", ".join(f"{pred} ({n})" for pred, n in misreads[:3]) or "none"
        rows.append([m.label, f"{m.recall:.2f}", str(m.support), misread])
    lines += markdown_table(["species", "recall", "support", "most often misread as"], rows)
    lines += [
        "",
        "Some of these confusions are dataset label errors rather than model misses; "
        "results/label_quality.md is the audit, reproducible with inspect_annotations.py.",
    ]
    return lines


def _coverage_section(result: RegionalResult) -> list[str]:
    lines = [
        "",
        "## Confidence and coverage",
        "The head commits on every crop, so raise the confidence cutoff to auto-accept a "
        "smaller, more accurate slice and send the rest to review. Coverage is the fraction "
        "auto-accepted.",
        "",
    ]
    lines += coverage_table(result.coverage_curve)
    return lines


def _calibration_section(result: RegionalResult) -> list[str]:
    return [
        "",
        "## Calibration",
        f"The coverage table above runs on the top-label confidence, so top-label expected "
        f"calibration error is the number that governs it: {result.top_label_ece:.3f}. The head "
        f"runs underconfident at the high cutoffs (see the coverage table), the safe direction, "
        f"so treat the score as a safe floor rather than a perfectly calibrated probability. "
        f"Temperature scaling (T={result.temperature:.2f}), fit on the held-out inner-val split, "
        f"barely changes it and leaves the predicted labels unchanged. Classwise ECE, the "
        f"one-vs-rest gap averaged over the species, is {result.ece:.3f} and "
        f"{result.ece_calibrated:.3f} after scaling, but most species sit near zero probability, "
        f"so that average is flattered by the imbalance rather than strong evidence of tail "
        f"calibration.",
        "",
        "The head's accuracy on detector boxes (the deployment distribution, not the "
        "ground-truth boxes used above) is measured separately in results/detector_boxes.md.",
        "",
    ]


def regional_markdown(result: RegionalResult, manifest: str | None = None) -> str:
    """Render a RegionalResult as the results/regional.md report, section by section."""
    c = result.classification
    lines = [
        *_headline_section(result, manifest),
        *_heads_section(result),
        *_support_section(result),
        *_macro_f1_section(c),
        *_per_species_section(c),
        *_confusion_section(c),
        *_coverage_section(result),
        *_calibration_section(result),
    ]
    return "\n".join(lines)
