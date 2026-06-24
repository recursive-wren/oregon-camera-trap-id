"""Classification and detection metrics.

Given the true and predicted category per image, compute a confusion matrix,
per-class precision, recall, F1 and support, the macro and weighted F1, and overall
accuracy. Also compute the binary empty-vs-animal detection metrics. These are plain
counts, so the numbers are easy to check by hand.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from camera_trap_id.bootstrap import Interval, cluster_bootstrap_interval
from camera_trap_id.numeric import safe_div


def median(values: list[float]) -> float:
    """The median of `values`, or nan when empty. Plain implementation, no numpy."""
    ordered = sorted(values)
    n = len(ordered)
    if not n:
        return float("nan")
    mid = n // 2
    return ordered[mid] if n % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def _per_class_prf(
    labels: list[str], tp: Counter[str], fp: Counter[str], fn: Counter[str]
) -> list[tuple[float, float, float]]:
    """Per-class (precision, recall, f1) in `labels` order, from the tp/fp/fn counts.

    Shared by evaluate_classification and the bootstrap's lean macro-F1 so the two cannot
    drift; the float summation order downstream depends on this `labels` order.
    """
    out: list[tuple[float, float, float]] = []
    for label in labels:
        precision = safe_div(tp[label], tp[label] + fp[label])
        recall = safe_div(tp[label], tp[label] + fn[label])
        out.append((precision, recall, safe_div(2 * precision * recall, precision + recall)))
    return out


def _confusion_counts(
    pairs: list[tuple[str, str]],
) -> tuple[list[str], Counter[str], Counter[str], Counter[str]]:
    """The sorted label union and per-class tp/fp/fn counts from (true, predicted) pairs.

    Shared by evaluate_classification and the bootstrap's lean macro-F1 so the two count
    identically. Kept lean (no confusion dict or support tally) so the per-resample
    bootstrap path stays cheap; callers that need those build them on top.
    """
    labels = sorted({t for t, _ in pairs} | {p for _, p in pairs})
    tp: Counter[str] = Counter()
    fp: Counter[str] = Counter()
    fn: Counter[str] = Counter()
    for true, pred in pairs:
        if true == pred:
            tp[true] += 1
        else:
            fp[pred] += 1
            fn[true] += 1
    return labels, tp, fp, fn


@dataclass
class ClassMetrics:
    label: str
    precision: float
    recall: float
    f1: float
    support: int


@dataclass
class ClassificationReport:
    n: int
    accuracy: float
    macro_f1: float
    weighted_f1: float
    per_class: list[ClassMetrics] = field(default_factory=list)
    confusion: dict[tuple[str, str], int] = field(default_factory=dict)


def evaluate_classification(pairs: list[tuple[str, str]]) -> ClassificationReport:
    """Accuracy, macro/weighted-F1, and per-class precision/recall/F1 over a set of predictions.

    pairs is a list of (true_label, predicted_label).
    """
    labels, tp, fp, fn = _confusion_counts(pairs)
    confusion: Counter[tuple[str, str]] = Counter(pairs)
    correct = sum(tp.values())
    # support is the truth-side total per class: tp (got it right) + fn (missed it).
    per_class = [
        ClassMetrics(label, precision, recall, f1, tp[label] + fn[label])
        for label, (precision, recall, f1) in zip(
            labels, _per_class_prf(labels, tp, fp, fn), strict=True
        )
    ]
    n = len(pairs)
    # Macro-F1 averages F1 over every label in the union of true and predicted classes, the
    # sklearn convention: a class the head predicts but that never appears in the test truth
    # scores F1 0, so predicting an absent species is penalized rather than quietly dropped.
    # (Averaging over truth-present classes only would be biased high.) Weighted-F1 is
    # unchanged either way, since an absent class carries zero support.
    macro_f1 = safe_div(sum(c.f1 for c in per_class), len(per_class))
    weighted_f1 = safe_div(sum(c.f1 * c.support for c in per_class), n)
    return ClassificationReport(
        n=n,
        accuracy=safe_div(correct, n),
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        per_class=per_class,
        confusion=dict(confusion),
    )


def macro_f1_excluding(pairs: list[tuple[str, str]], exclude: str) -> float:
    """Macro-F1 over (true, predicted) pairs, dropping the class `exclude` from the average.

    For the end-to-end animal stream a detector miss has no species prediction; encode it as the
    sentinel `exclude` so the true class still takes the recall hit (a miss is a false negative)
    while the sentinel itself is not averaged as a phantom zero-F1 class. Every real class is kept,
    including one the head predicts but no test crop carries (scored 0, the sklearn convention
    evaluate_classification already uses), so the result stays comparable to the localized macro-F1.
    """
    per_class = evaluate_classification(pairs).per_class
    f1s = [m.f1 for m in per_class if m.label != exclude]
    return safe_div(sum(f1s), len(f1s))


@dataclass
class DetectionReport:
    tp: int
    fp: int
    fn: int
    tn: int

    @property
    def precision(self) -> float:
        return safe_div(self.tp, self.tp + self.fp)

    @property
    def recall(self) -> float:
        return safe_div(self.tp, self.tp + self.fn)

    @property
    def f1(self) -> float:
        return safe_div(2 * self.precision * self.recall, self.precision + self.recall)


def evaluate_detection(pairs: list[tuple[bool, bool]]) -> DetectionReport:
    """pairs is a list of (true_is_animal, predicted_is_animal); animal is positive."""
    tp = fp = fn = tn = 0
    for true_animal, pred_animal in pairs:
        if true_animal and pred_animal:
            tp += 1
        elif pred_animal and not true_animal:
            fp += 1
        elif true_animal and not pred_animal:
            fn += 1
        else:
            tn += 1
    return DetectionReport(tp=tp, fp=fp, fn=fn, tn=tn)


def precision_at_prevalence(
    tp: int, fp: int, fn: int, tn: int, empty_fraction: float
) -> tuple[float, float, float]:
    """Detection (precision, recall, f1) reweighted to a target empty-frame prevalence.

    The observed counts come at the dataset's own base rate, which is mostly animals here, but a
    real deployment is mostly empty frames, where every false positive costs review time.
    Precision depends on that prevalence; recall does not. Holding the detector's per-side rates
    fixed (the true-positive rate tp/(tp+fn) on animals and the false-positive rate fp/(fp+tn)
    on empties), the precision at an empty fraction ``p`` is ((1-p)*tpr) / ((1-p)*tpr + p*fpr).
    At the observed empty fraction this returns the observed precision exactly; above it, the
    rarer animals are diluted by more empties and precision falls.
    """
    tpr = safe_div(tp, tp + fn)
    fpr = safe_div(fp, fp + tn)
    flagged = (1 - empty_fraction) * tpr + empty_fraction * fpr
    precision = safe_div((1 - empty_fraction) * tpr, flagged)
    recall = tpr
    return precision, recall, safe_div(2 * precision * recall, precision + recall)


@dataclass
class CoveragePoint:
    threshold: float
    coverage: float
    accuracy: float
    n: int


# Default confidence cutoffs for the coverage-versus-accuracy curve (auto-accept vs review),
# shared by the SpeciesNet evaluation and the regional head so their two tables line up.
COVERAGE_THRESHOLDS = (0.0, 0.5, 0.7, 0.8, 0.9, 0.95)


def accuracy_vs_coverage(
    scored: list[tuple[str, str, float]], total: int, thresholds: tuple[float, ...]
) -> list[CoveragePoint]:
    """Accuracy versus coverage as the prediction-score cutoff rises.

    `scored` is the committed predictions as (true, predicted, score). `total` is all
    evaluated frames. For each threshold, coverage is the fraction of all frames
    auto-accepted (committed and at or above the cutoff), and accuracy is the accuracy
    on that accepted slice. Useful for deciding what to trust versus review by hand.
    """
    points: list[CoveragePoint] = []
    for threshold in thresholds:
        accepted = [(true, pred) for true, pred, score in scored if score >= threshold]
        correct = sum(1 for true, pred in accepted if true == pred)
        points.append(
            CoveragePoint(
                threshold=threshold,
                coverage=safe_div(len(accepted), total),
                accuracy=safe_div(correct, len(accepted)),
                n=len(accepted),
            )
        )
    return points


def _pair_accuracy(pairs: list[tuple[str, str]]) -> float:
    return safe_div(sum(1 for true, pred in pairs if true == pred), len(pairs))


def _pair_macro_f1(pairs: list[tuple[str, str]]) -> float:
    """Macro-F1 without building the full report; the bootstrap runs this per resample."""
    labels, tp, fp, fn = _confusion_counts(pairs)
    prf = _per_class_prf(labels, tp, fp, fn)
    return safe_div(sum(f1 for _, _, f1 in prf), len(prf))


def cluster_bootstrap_classification(
    clusters: list[list[tuple[str, str]]], n_resamples: int, seed: int
) -> tuple[Interval, Interval]:
    """Cluster-bootstrap CIs on accuracy and macro-F1, resampling whole clusters.

    `clusters` groups the (true, predicted) pairs by the resampling unit (a site), so a
    whole site is drawn or dropped together. Both metrics share the seed, so they are
    computed on the same resampled draws. Returns (accuracy_ci, macro_f1_ci).
    """
    accuracy_ci = cluster_bootstrap_interval(clusters, _pair_accuracy, n_resamples, seed)
    macro_f1_ci = cluster_bootstrap_interval(clusters, _pair_macro_f1, n_resamples, seed)
    return accuracy_ci, macro_f1_ci
