"""Calibration of the model's confidence: reliability bins and calibration error.

A well-calibrated model that says 0.9 is right about 90 percent of the time. This
bins the committed predictions by confidence and, per bin, reports the mean
confidence and the actual accuracy. The expected calibration error (ECE) is the
support-weighted average gap between the two; the maximum calibration error (MCE) is
the worst bin. This matters here because the coverage-versus-accuracy cutoff is only
meaningful if confidence tracks accuracy.

For the multi-class regional head this module also provides classwise-ECE (the
imbalance-aware calibration error, averaged one-vs-rest over the classes) and
temperature scaling (a single softening factor fit on a held-out split), so the
head's confidence can be made reliable enough to threshold on for review.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from camera_trap_id.numeric import softmax


@dataclass
class CalibrationBin:
    lower: float
    upper: float
    count: int
    confidence: float  # mean predicted score in the bin
    accuracy: float  # fraction actually correct in the bin


@dataclass
class CalibrationReport:
    n: int
    ece: float
    mce: float
    bins: list[CalibrationBin] = field(default_factory=list)


def calibration(scored: list[tuple[bool, float]], n_bins: int = 10) -> CalibrationReport:
    """Bin (correct, confidence) pairs by confidence and report ECE and MCE."""
    buckets: dict[int, list[tuple[bool, float]]] = defaultdict(list)
    for correct, conf in scored:
        index = min(n_bins - 1, int(conf * n_bins))
        buckets[index].append((correct, conf))

    n = len(scored)
    bins: list[CalibrationBin] = []
    ece = mce = 0.0
    for i in range(n_bins):
        items = buckets.get(i, [])
        count = len(items)
        lower, upper = i / n_bins, (i + 1) / n_bins
        if count == 0:
            bins.append(CalibrationBin(lower, upper, 0, 0.0, 0.0))
            continue
        confidence = sum(conf for _, conf in items) / count
        accuracy = sum(1 for ok, _ in items if ok) / count
        bins.append(CalibrationBin(lower, upper, count, confidence, accuracy))
        gap = abs(accuracy - confidence)
        ece += (count / n) * gap
        mce = max(mce, gap)
    return CalibrationReport(n=n, ece=ece, mce=mce, bins=bins)


def _one_vs_rest_ece(scores: Any, hits: Any, n_bins: int) -> float:
    """ECE for one class: bin its predicted score, compare to how often it was right."""
    import numpy as np

    bins = np.minimum((scores * n_bins).astype(int), n_bins - 1)
    n = len(scores)
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        count = int(mask.sum())
        if count:
            ece += (count / n) * abs(float(scores[mask].mean()) - float(hits[mask].mean()))
    return ece


def classwise_ece(proba: Any, classes: list[str], labels: list[str], n_bins: int = 10) -> float:
    """Average one-vs-rest calibration error over the classes present in `labels`.

    A multi-class model can look calibrated on its top label yet be badly off on the
    rare classes. Classwise-ECE treats each class as a one-vs-rest problem and averages
    the per-class gap, so the long tail is not hidden by the common classes. `proba` is
    the (n_samples, n_classes) matrix and `classes` is its column order.
    """
    import numpy as np

    matrix = np.asarray(proba, dtype=np.float64)
    label_array = np.asarray([str(label) for label in labels])
    per_class = []
    for column, name in enumerate(classes):
        hits = (label_array == name).astype(np.float64)
        if hits.sum() == 0:  # class never appears as a truth here; nothing to calibrate
            continue
        per_class.append(_one_vs_rest_ece(matrix[:, column], hits, n_bins))
    return float(np.mean(per_class)) if per_class else 0.0


def fit_temperature(proba: Any, classes: list[str], labels: list[str]) -> float:
    """Fit the temperature T that minimizes NLL when the scores are softened by 1/T.

    Temperature scaling divides the logits by a single T (here applied to log
    probabilities, which is equivalent up to the softmax constant). T > 1 softens
    overconfident scores; T = 1 is a no-op. Fit on a held-out split, never on the data
    the model trained on. Returns 1.0 when there is too little to fit.
    """
    import numpy as np

    matrix = np.asarray(proba, dtype=np.float64)
    column = {name: i for i, name in enumerate(classes)}
    rows = [(i, column[str(label)]) for i, label in enumerate(labels) if str(label) in column]
    if len(rows) < 2:
        return 1.0
    sample_rows = np.array([r for r, _ in rows])
    truth_columns = np.array([c for _, c in rows])
    log_p = np.log(np.clip(matrix[sample_rows], 1e-12, 1.0))

    def nll(temperature: float) -> float:
        softened = softmax(log_p / temperature)
        p_true = softened[np.arange(len(truth_columns)), truth_columns]
        return float(-np.log(np.clip(p_true, 1e-12, 1.0)).mean())

    candidates = np.geomspace(0.25, 4.0, 41)  # includes 1.0 exactly, so identity is in range
    return float(min(candidates, key=nll))


def apply_temperature(proba: Any, temperature: float) -> Any:
    """Soften a probability matrix by 1/T: softmax(log p / T). Argmax is unchanged."""
    import numpy as np

    matrix = np.asarray(proba, dtype=np.float64)
    if temperature == 1.0:
        return matrix.copy()  # a fresh array, so callers never alias the input
    return softmax(np.log(np.clip(matrix, 1e-12, 1.0)) / temperature)
