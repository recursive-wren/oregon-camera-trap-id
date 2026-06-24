"""Aggregate per-crop predictions across a camera-trap burst into one call per sequence.

Camera traps fire bursts, so the same animal appears across several frames in a row.
Averaging the head's per-crop probabilities over a burst (soft voting) and taking the
argmax gives one species call per sequence, a common camera-trap evaluation unit. Bursts
are grouped by location and time, the way events.py bins independent detection events.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any


def aggregate_sequences(
    proba: Any, classes: list[str], seq_keys: list[Any], labels: list[str]
) -> tuple[list[str], list[str]]:
    """Soft-vote the per-crop probabilities within each sequence.

    proba is the (n_crops, n_classes) probability matrix and classes is its column order;
    seq_keys[i] identifies crop i's sequence and labels[i] is its true species. Returns
    (true, predicted) per sequence: the predicted label is the argmax of the mean
    probability over the sequence's crops, the true label is the majority over them
    (sequences are single-species here, so the majority is unambiguous in practice).
    """
    import numpy as np

    matrix = np.asarray(proba, dtype=np.float64)
    by_seq: dict[Any, list[int]] = defaultdict(list)
    for index, key in enumerate(seq_keys):
        by_seq[key].append(index)
    truth: list[str] = []
    predicted: list[str] = []
    for indices in by_seq.values():
        predicted.append(classes[int(matrix[indices].mean(axis=0).argmax())])
        truth.append(Counter(labels[i] for i in indices).most_common(1)[0][0])
    return truth, predicted
