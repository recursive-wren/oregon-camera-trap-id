"""Tests for the classifier heads on cached embeddings.

Skipped where numpy or scikit-learn are not installed (the train extra). Uses
synthetic Gaussian clusters as stand-in embeddings, so no model or images are needed.
Train and test draws share the same class centers, as a real split would.
"""

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")

from camera_trap_id.heads import (  # noqa: E402
    LogisticHead,
    PrototypeHead,
    compare_heads,
    predict,
)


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


def _accuracy(labels, truth):
    return sum(p == t for p, t in zip(labels, truth, strict=True)) / len(truth)


def _rare_recall(labels, truth, rare="c2"):
    tp = sum(p == rare for p, t in zip(labels, truth, strict=True) if t == rare)
    return tp / sum(t == rare for t in truth)


def test_logistic_head_separates_clusters():
    sample = _make_sampler(np.random.default_rng(0), 4)
    x_train, y_train = sample([60, 60, 60, 60])
    x_test, y_test = sample([20, 20, 20, 20])
    pred = predict(LogisticHead().fit(x_train, y_train), x_test)
    assert _accuracy(pred.labels, y_test) > 0.9


def test_prototype_head_recognizes_a_tiny_class():
    sample = _make_sampler(np.random.default_rng(1), 3)
    x_train, y_train = sample([100, 100, 3])  # c2 has only three examples
    x_test, y_test = sample([20, 20, 20])
    pred = predict(PrototypeHead().fit(x_train, y_train), x_test)
    assert _rare_recall(pred.labels, y_test) >= 0.75


def test_class_balancing_improves_rare_recall():
    # Overlapping clusters and severe imbalance, where the rare class is hurt.
    sample = _make_sampler(np.random.default_rng(2), 3, separation=1.3)
    x_train, y_train = sample([400, 400, 10])
    x_test, y_test = sample([40, 40, 40])
    plain = predict(LogisticHead(balanced=False).fit(x_train, y_train), x_test)
    balanced = predict(LogisticHead(balanced=True).fit(x_train, y_train), x_test)
    assert _rare_recall(balanced.labels, y_test) > _rare_recall(plain.labels, y_test)


def test_logit_adjustment_helps_rare_recall():
    # Post-hoc reweighting by the class prior should not lower, and here lifts,
    # recall on the heavily under-represented class.
    sample = _make_sampler(np.random.default_rng(5), 3, separation=1.3)
    x_train, y_train = sample([400, 400, 10])
    x_test, y_test = sample([40, 40, 40])
    plain = predict(LogisticHead(logit_tau=0.0).fit(x_train, y_train), x_test)
    adjusted = predict(LogisticHead(logit_tau=1.0).fit(x_train, y_train), x_test)
    assert _rare_recall(adjusted.labels, y_test) > _rare_recall(plain.labels, y_test)


def test_prediction_confidence_in_unit_interval():
    sample = _make_sampler(np.random.default_rng(3), 2)
    x_train, y_train = sample([40, 40])
    pred = predict(LogisticHead().fit(x_train, y_train), x_train)
    assert all(0.0 <= c <= 1.0 for c in pred.confidence)
    assert set(pred.classes) == {"c0", "c1"}


def test_compare_heads_ranks_by_macro_f1():
    sample = _make_sampler(np.random.default_rng(4), 3)
    x_train, y_train = sample([80, 80, 80])
    x_val, y_val = sample([20, 20, 20])
    scores = compare_heads(
        {"linear": LogisticHead(), "prototype": PrototypeHead()}, x_train, y_train, x_val, y_val
    )
    assert {s.name for s in scores} == {"linear", "prototype"}
    assert scores == sorted(scores, key=lambda s: s.macro_f1, reverse=True)
    assert all(0.0 <= s.macro_f1 <= 1.0 for s in scores)
