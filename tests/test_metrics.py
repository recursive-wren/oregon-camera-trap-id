"""Tests for the classification and detection metrics."""

from camera_trap_id.metrics import (
    _pair_macro_f1,
    accuracy_vs_coverage,
    evaluate_classification,
    evaluate_detection,
    macro_f1_excluding,
    median,
    precision_at_prevalence,
)


def test_classification_basic():
    pairs = [("deer", "deer"), ("deer", "deer"), ("elk", "deer"), ("elk", "elk")]
    report = evaluate_classification(pairs)
    assert report.accuracy == 0.75
    by_label = {m.label: m for m in report.per_class}
    assert by_label["deer"].support == 2
    assert abs(by_label["deer"].f1 - 0.8) < 1e-9
    assert by_label["elk"].recall == 0.5


def test_macro_f1_excluding_drops_the_sentinel_but_keeps_the_recall_hit():
    # End-to-end shape: a detector miss is the "(miss)" sentinel. It must lower the true class's
    # recall (a false negative) without being averaged in as its own zero-F1 class.
    miss = "(miss)"
    pairs = [("deer", "deer"), ("deer", miss), ("coyote", "coyote"), ("coyote", "deer")]
    # deer:   tp=1, fp=1 (coyote->deer), fn=1 (deer->miss) -> P=1/2, R=1/2, F1=0.5
    # coyote: tp=1, fp=0, fn=1 (coyote->deer)              -> P=1,   R=1/2, F1=2/3
    # miss:   predicted-only sentinel, F1 0, EXCLUDED from the average
    assert abs(macro_f1_excluding(pairs, miss) - 7 / 12) < 1e-9  # mean(0.5, 2/3)
    # Averaging the sentinel in (the naive call) would deflate it below the real-class mean.
    assert evaluate_classification(pairs).macro_f1 < macro_f1_excluding(pairs, miss)


def test_classification_confusion():
    pairs = [("deer", "elk"), ("deer", "deer")]
    report = evaluate_classification(pairs)
    assert report.confusion[("deer", "elk")] == 1
    assert report.confusion[("deer", "deer")] == 1


def test_detection_basic():
    pairs = [(True, True), (True, False), (False, False), (False, True)]
    report = evaluate_detection(pairs)
    assert (report.tp, report.fp, report.fn, report.tn) == (1, 1, 1, 1)
    assert report.precision == 0.5
    assert report.recall == 0.5
    assert report.f1 == 0.5


def test_precision_at_prevalence_matches_observed_then_falls_as_empties_grow():
    # Detector: 90 of 100 animals found (recall 0.90), 5 of 100 empties false-trigger (fpr 0.05).
    tp, fp, fn, tn = 90, 5, 10, 95
    observed = (tn + fp) / (tp + fp + fn + tn)  # 0.5 here

    # At the observed empty fraction it reproduces the plain precision tp/(tp+fp), and recall is
    # prevalence-independent.
    precision, recall, _f1 = precision_at_prevalence(tp, fp, fn, tn, observed)
    assert abs(precision - tp / (tp + fp)) < 1e-9
    assert abs(recall - tp / (tp + fn)) < 1e-9

    # Recall stays flat across prevalence; precision falls as empties come to dominate.
    p_mid, recall_mid, _ = precision_at_prevalence(tp, fp, fn, tn, 0.5)
    p_high, recall_high, _ = precision_at_prevalence(tp, fp, fn, tn, 0.95)
    assert recall_mid == recall_high == recall
    assert p_high < p_mid


def test_accuracy_vs_coverage():
    scored = [("a", "a", 0.9), ("a", "b", 0.6), ("b", "b", 0.95)]
    points = accuracy_vs_coverage(scored, total=4, thresholds=(0.0, 0.8))
    assert points[0].coverage == 0.75
    assert abs(points[0].accuracy - 2 / 3) < 1e-9
    assert points[1].n == 2
    assert points[1].coverage == 0.5
    assert points[1].accuracy == 1.0


def test_pair_macro_f1_matches_full_report():
    # Includes a predicted-only label ("fox", never a true) so the union carries a zero-F1
    # class, and a multi-class mix so the per-class summation order matters. Exact equality:
    # the bootstrap's lean macro-F1 must be bit-identical to the full report's.
    pairs = [
        ("deer", "deer"),
        ("deer", "elk"),
        ("elk", "elk"),
        ("elk", "elk"),
        ("bear", "bear"),
        ("bear", "fox"),
        ("deer", "deer"),
    ]
    assert _pair_macro_f1(pairs) == evaluate_classification(pairs).macro_f1
    assert _pair_macro_f1([]) == evaluate_classification([]).macro_f1


def test_median_odd_even_and_empty():
    import math

    assert median([3, 1, 2]) == 2
    assert median([1, 2, 3, 4]) == 2.5
    assert median([5]) == 5
    assert math.isnan(median([]))
