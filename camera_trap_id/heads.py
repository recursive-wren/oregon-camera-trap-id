"""Classifier heads for the cached crop embeddings.

The backbone is frozen and the embeddings are precomputed, so the head is cheap to
fit and several can be compared: a linear probe (logistic regression on L2-normalized
features), the same with class-balancing or post-hoc logit adjustment for the long tail,
and a nearest-class-mean / cosine prototype head. The winner is picked on validation
(regional.py); the plain linear probe is the one shipped because at matched tuning it stays at
least level with the class-balancing and logit-adjustment heads (a small margin, not tested for
significance) and ahead of the prototype (results/head_comparison.md), so the simplest is chosen.
This module provides those heads behind
one fit / predict_proba interface; evaluation and calibration live elsewhere and
consume the predicted labels and probabilities.

Install with pip install -e ".[train]".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from camera_trap_id.numeric import softmax


def l2_normalize(features: Any) -> Any:
    """Scale each row to unit L2 norm."""
    import numpy as np

    array = np.asarray(features, dtype=np.float64)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    return array / np.clip(norms, 1e-12, None)


@dataclass
class Prediction:
    labels: list[str]
    confidence: list[float]
    proba: Any  # (n_samples, n_classes) probability matrix
    classes: list[str]  # column order of proba


@dataclass
class HeadScore:
    name: str
    accuracy: float
    macro_f1: float


class LogisticHead:
    """Logistic-regression linear probe with optional class-balancing and logit
    adjustment (post-hoc reweighting by the class prior, a standard long-tail fix).
    """

    def __init__(
        self, balanced: bool = False, C: float = 1.0, logit_tau: float = 0.0, max_iter: int = 1000
    ) -> None:
        self.balanced = balanced
        self.C = C
        self.logit_tau = logit_tau
        self.max_iter = max_iter

    def fit(self, features: Any, labels: list[str]) -> LogisticHead:
        import numpy as np
        from sklearn.linear_model import LogisticRegression

        self._clf = LogisticRegression(
            C=self.C,
            max_iter=self.max_iter,
            class_weight="balanced" if self.balanced else None,
        )
        self._clf.fit(l2_normalize(features), list(labels))
        self.classes_ = [str(c) for c in self._clf.classes_]
        counts = np.array([labels.count(c) for c in self._clf.classes_], dtype=np.float64)
        self._prior = counts / counts.sum()
        return self

    def predict_proba(self, features: Any) -> Any:
        proba = self._clf.predict_proba(l2_normalize(features))
        if self.logit_tau:
            # softmax(logit - tau*log prior) == proba * prior**-tau, renormalized.
            proba = proba * (self._prior ** (-self.logit_tau))
            proba = proba / proba.sum(axis=1, keepdims=True)
        return proba


class PrototypeHead:
    """Nearest-class-mean head: L2-normalized class centroids, cosine similarity."""

    def __init__(self, temperature: float = 0.1) -> None:
        self.temperature = temperature

    def fit(self, features: Any, labels: list[str]) -> PrototypeHead:
        import numpy as np

        normalized = l2_normalize(features)
        label_array = np.asarray([str(label) for label in labels])
        self.classes_ = sorted(set(label_array.tolist()))
        centroids = [
            l2_normalize(normalized[label_array == c].mean(axis=0, keepdims=True))[0]
            for c in self.classes_
        ]
        self._centroids = np.stack(centroids)
        return self

    def predict_proba(self, features: Any) -> Any:
        sims = l2_normalize(features) @ self._centroids.T
        return softmax(sims / self.temperature)


def predict(head: Any, features: Any) -> Prediction:
    """Run a fitted head and return labels, confidence, and the probability matrix."""
    proba = head.predict_proba(features)
    classes = head.classes_
    idx = proba.argmax(axis=1)
    labels = [classes[i] for i in idx]
    confidence = [float(proba[row, idx[row]]) for row in range(len(idx))]
    return Prediction(labels=labels, confidence=confidence, proba=proba, classes=classes)


def compare_heads(
    heads: dict[str, Any],
    features_train: Any,
    labels_train: list[str],
    features_val: Any,
    labels_val: list[str],
) -> list[HeadScore]:
    """Fit each head on the train embeddings, score it on the validation embeddings.

    Returns the heads ranked by validation macro-F1, so the winner can be picked on
    the held-out split rather than by assumption.
    """
    from camera_trap_id.metrics import evaluate_classification

    truth = [str(label) for label in labels_val]
    scores: list[HeadScore] = []
    for name, head in heads.items():
        head.fit(features_train, labels_train)
        prediction = predict(head, features_val)
        report = evaluate_classification(list(zip(truth, prediction.labels, strict=True)))
        scores.append(HeadScore(name=name, accuracy=report.accuracy, macro_f1=report.macro_f1))
    return sorted(scores, key=lambda s: s.macro_f1, reverse=True)
