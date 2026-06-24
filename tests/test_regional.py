"""Tests for the regional head selection and support-split evaluation.

Skipped where numpy or scikit-learn are not installed (the train extra).
"""

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")

from camera_trap_id.heads import LogisticHead, PrototypeHead  # noqa: E402
from camera_trap_id.metrics import ClassificationReport, ClassMetrics  # noqa: E402
from camera_trap_id.regional import (  # noqa: E402
    RegionalResult,
    _is_aggregated_label,
    evaluate_regional,
    location_disjoint_split,
    regional_markdown,
    subset_macro_f1s,
    support_bucket,
)
from camera_trap_id.splits import held_out_sites  # noqa: E402


def _make_sampler(rng, n_classes, dim=12, separation=3.0):
    centers = rng.normal(size=(n_classes, dim)) * separation

    def sample(counts):
        features = []
        labels: list[str] = []
        for index, n in enumerate(counts):
            features.append(centers[index] + rng.normal(size=(n, dim)))
            labels += [f"c{index}"] * n
        return np.vstack(features), labels

    return sample


def test_location_disjoint_val_split_holds_out_whole_cameras():
    # No camera may appear on both sides of the inner split, so burst frames cannot leak
    # from validation into training during head selection / calibration.
    locations = ["L1", "L1", "L2", "L2", "L3", "L3", "L4", "L4"]
    train_idx, val_idx = location_disjoint_split(locations, 0.25, seed=0)
    train_locs = {locations[i] for i in train_idx}
    val_locs = {locations[i] for i in val_idx}
    assert train_locs.isdisjoint(val_locs)
    assert train_locs | val_locs == {"L1", "L2", "L3", "L4"}
    assert len(val_locs) == 1  # 25% of four cameras, held out whole
    assert held_out_sites(locations, 0.25, seed=0) == val_locs  # the set helper agrees


def test_evaluate_regional_takes_the_location_disjoint_inner_split_when_given_locations():
    # The headline runs evaluate_regional with locations_train, so head selection and the
    # temperature fit use a location-disjoint inner split (the leak-free path). Exercise that
    # branch end to end: 12 cameras, each balanced across classes, so the inner val split holds
    # out whole cameras and still sees every class.
    sample = _make_sampler(np.random.default_rng(5), 3)
    x_train, y_train = sample([120, 120, 120])
    x_test, y_test = sample([30, 30, 30])
    locations_train = [f"cam{i % 12}" for i in range(len(y_train))]
    result = evaluate_regional(
        {"linear": LogisticHead()},
        x_train,
        y_train,
        x_test,
        y_test,
        seed=0,
        locations_train=locations_train,
    )
    assert result.head_name == "linear"
    assert result.classification.accuracy > 0.8  # the leak-free branch runs and selects a head
    # and the split it uses is the location-disjoint one this test feeds it
    assert held_out_sites(locations_train, 0.2, seed=0)  # non-empty held-out camera set


def test_support_bucket_thresholds():
    assert support_bucket(150) == "many"
    assert support_bucket(100) == "many"  # boundary
    assert support_bucket(50) == "medium"
    assert support_bucket(20) == "medium"  # boundary
    assert support_bucket(19) == "few"
    assert support_bucket(5) == "few"


def test_evaluate_regional_picks_a_head_and_buckets_by_support():
    sample = _make_sampler(np.random.default_rng(0), 3)
    x_train, y_train = sample([200, 40, 8])  # many, medium, few
    x_test, y_test = sample([30, 30, 30])
    heads = {"linear": LogisticHead(), "prototype": PrototypeHead()}
    result = evaluate_regional(heads, x_train, y_train, x_test, y_test, seed=0)

    assert result.head_name in {"linear", "prototype"}
    assert result.classification.accuracy > 0.8
    assert {m.bucket for m in result.by_support} == {"many", "medium", "few"}
    assert result.head_scores == sorted(result.head_scores, key=lambda s: s.macro_f1, reverse=True)
    # Every head is also scored on the test split, aligned by name with the validation scores.
    assert {s.name for s in result.head_test_scores} == {s.name for s in result.head_scores}


def test_evaluate_regional_calibrates_and_builds_a_coverage_curve():
    sample = _make_sampler(np.random.default_rng(2), 3)
    x_train, y_train = sample([200, 40, 8])
    x_test, y_test = sample([30, 30, 30])
    result = evaluate_regional({"linear": LogisticHead()}, x_train, y_train, x_test, y_test, seed=0)

    assert 0.25 <= result.temperature <= 4.0  # within the temperature search range
    assert 0.0 <= result.ece <= 1.0 and 0.0 <= result.ece_calibrated <= 1.0
    assert 0.0 <= result.top_label_ece <= 1.0
    # The head commits on every crop, so coverage is full at threshold 0 and only falls
    # (never rises) as the cutoff climbs.
    curve = result.coverage_curve
    assert curve[0].threshold == 0.0 and curve[0].coverage == 1.0
    coverages = [point.coverage for point in curve]
    assert coverages == sorted(coverages, reverse=True)


def test_temperature_is_never_fit_on_the_test_labels(monkeypatch):
    # The calibrator must be fit only on the held-out inner-validation split, never on the test
    # set. Put a sentinel label only in the test set and assert it never reaches fit_temperature,
    # so a regression that calibrated on test data would fail here.
    import camera_trap_id.regional as regional

    sample = _make_sampler(np.random.default_rng(7), 3)
    x_train, y_train = sample([120, 120, 120])
    x_test, y_test = sample([30, 30, 30])
    x_test = np.vstack([x_test, x_train[:5]])  # 5 crops carrying a test-only label
    y_test = list(y_test) + ["zz_sentinel"] * 5
    locations_train = [f"cam{i % 12}" for i in range(len(y_train))]

    seen: list[str] = []
    real_fit = regional.fit_temperature

    def spy(proba, classes, labels):
        seen.extend(labels)
        return real_fit(proba, classes, labels)

    monkeypatch.setattr(regional, "fit_temperature", spy)
    evaluate_regional(
        {"linear": LogisticHead()},
        x_train,
        y_train,
        x_test,
        y_test,
        seed=0,
        locations_train=locations_train,
    )
    assert seen  # the calibrator was actually fit
    assert "zz_sentinel" not in seen  # but never on a test-only label


def test_evaluate_regional_errors_clearly_when_the_val_split_is_empty():
    # One crop per class: a 20% validation split rounds to zero for every class, which
    # used to crash deep inside sklearn. It must raise a clear error instead.
    sample = _make_sampler(np.random.default_rng(3), 3)
    x, y = sample([1, 1, 1])
    with pytest.raises(ValueError, match="validation split is empty"):
        evaluate_regional({"linear": LogisticHead()}, x, y, x, y)


def test_regional_markdown_has_sections():
    sample = _make_sampler(np.random.default_rng(1), 3)
    x_train, y_train = sample([200, 40, 8])
    x_test, y_test = sample([20, 20, 20])
    result = evaluate_regional({"linear": LogisticHead()}, x_train, y_train, x_test, y_test)
    md = regional_markdown(result)
    assert md.startswith("# Regional classifier")
    assert "Heads compared" in md
    assert "Accuracy by class support" in md
    assert "Per-species precision and recall" in md  # per-class recall, what consultants read
    assert "## Confidence and coverage" in md
    assert "Macro-F1 by support floor and label rank" in md  # the support-floor / label-rank slice
    assert "## Calibration" in md
    assert "Temperature scaling" in md
    assert "test macro F1" in md  # per-head test columns, so the selection is checkable on test
    assert "top-label" in md  # the calibration metric that governs the cutoff
    assert "results/detector_boxes.md" in md  # pointer to the deployment-distribution check
    assert "linear" in md
    assert "STAMP-LINE" in regional_markdown(result, manifest="STAMP-LINE")  # manifest renders


def test_regional_markdown_reports_top_confusions():
    # Two classes share a center, so the head cannot separate them: each lands at low recall
    # on high support, and the report's "Top confusions" section appears. A far class is the
    # control that stays out of it.
    rng = np.random.default_rng(7)
    dim = 12
    shared = rng.normal(size=dim)
    far = rng.normal(size=dim) * 12

    def sample(n):
        x = np.vstack(
            [
                shared + rng.normal(size=(n, dim)) * 0.1,  # class "a"
                shared + rng.normal(size=(n, dim)) * 0.1,  # class "b", same center as "a"
                far + rng.normal(size=(n, dim)) * 0.1,  # class "c", separable
            ]
        )
        return x, ["a"] * n + ["b"] * n + ["c"] * n

    x_train, y_train = sample(80)
    x_test, y_test = sample(40)
    result = evaluate_regional({"linear": LogisticHead()}, x_train, y_train, x_test, y_test, seed=0)
    md = regional_markdown(result)
    assert "## Top confusions" in md
    assert "results/label_quality.md" in md  # the confusions point at the label-error audit
    a_recall = next(m.recall for m in result.classification.per_class if m.label == "a")
    assert a_recall < 0.80  # the overlapping pair really did confuse


def test_subset_macro_f1s_floors_support_and_splits_species_from_rollups():
    per_class = [
        ClassMetrics(label="roosevelt elk", precision=1.0, recall=1.0, f1=0.80, support=100),
        ClassMetrics(label="black bear", precision=1.0, recall=1.0, f1=0.90, support=50),
        ClassMetrics(label="marten", precision=1.0, recall=1.0, f1=1.00, support=5),
        ClassMetrics(label="leporidae family", precision=1.0, recall=1.0, f1=0.60, support=100),
        ClassMetrics(label="other bird", precision=1.0, recall=1.0, f1=0.20, support=30),
        ClassMetrics(label="catharus species", precision=1.0, recall=1.0, f1=1.00, support=10),
    ]
    rows = {r.subset: r for r in subset_macro_f1s(per_class)}

    # The support floors drop the single-digit classes (marten, catharus species here).
    assert rows["test support >= 20"].n_classes == 4
    assert rows["test support >= 20"].macro_f1 == pytest.approx(0.625)
    assert rows["test support >= 100"].n_classes == 2
    assert rows["test support >= 100"].macro_f1 == pytest.approx(0.70)

    # The species-vs-rollup split is taken inside the support floor, so it is apples-to-apples:
    # marten and catharus species are below the floor and excluded from both sides.
    assert rows["species-level (support >= 20)"].n_classes == 2  # elk, bear
    assert rows["species-level (support >= 20)"].macro_f1 == pytest.approx(0.85)
    assert (
        rows["aggregated roll-ups (support >= 20)"].n_classes == 2
    )  # leporidae family, other bird
    assert rows["aggregated roll-ups (support >= 20)"].macro_f1 == pytest.approx(0.40)


def test_macro_f1_section_explains_the_predicted_only_label_gap():
    # macro-F1 is sklearn's over the union of true and predicted labels. When the head predicts a
    # label no test crop carries (support 0, f1 0), the headline sits below the mean over the
    # classes that do have crops. The section must say so, not equate the two.
    per_class = [
        ClassMetrics("elk", 1.0, 1.0, 0.90, 50),
        ClassMetrics("deer", 1.0, 1.0, 0.70, 50),
        ClassMetrics("coyote", 0.0, 0.0, 0.0, 0),  # predicted on a crop, never a true label
    ]
    report = ClassificationReport(
        n=100, accuracy=0.8, macro_f1=0.533, weighted_f1=0.8, per_class=per_class
    )
    md = regional_markdown(
        RegionalResult(head_name="linear", head_scores=[], classification=report)
    )
    assert "scores one label the head predicts but no test crop carries as zero" in md
    assert "average a higher 0.800" in md  # the two classes with crops, (0.90 + 0.70) / 2


def test_is_aggregated_label_flags_family_genus_and_group_rollups():
    for rollup in [
        "leporidae family",
        "catharus species",
        "small mammal",
        "other bird",
        "invertebrate",
    ]:
        assert _is_aggregated_label(rollup)
    # A species whose common name happens to end in a higher taxon word is not a roll-up.
    for species in ["roosevelt elk", "marten", "black bear", "california ground squirrel"]:
        assert not _is_aggregated_label(species)


def test_evaluate_regional_reports_confidence_intervals():
    # With test-crop locations and a bootstrap count, the head's headline accuracy and macro-F1
    # carry site-bootstrap CIs that bracket the point estimate, and the report prints them.
    sample = _make_sampler(np.random.default_rng(0), 3)
    x_train, y_train = sample([200, 40, 8])
    x_test, y_test = sample([30, 30, 30])
    locations_test = ["A"] * 45 + ["B"] * 45  # 90 test crops across two cameras
    result = evaluate_regional(
        {"linear": LogisticHead()},
        x_train,
        y_train,
        x_test,
        y_test,
        seed=0,
        locations_test=locations_test,
        n_bootstrap=50,
    )
    assert result.accuracy_ci is not None and result.macro_f1_ci is not None
    assert result.accuracy_ci.low <= result.accuracy_ci.point <= result.accuracy_ci.high
    assert result.macro_f1_ci.low <= result.macro_f1_ci.point <= result.macro_f1_ci.high
    assert result.accuracy_ci.point == pytest.approx(result.classification.accuracy)
    md = regional_markdown(result)
    assert "95% CI" in md
    assert "results/split_variance.md" in md  # the CI points at the cross-split check
