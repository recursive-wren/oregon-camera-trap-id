"""Charts for the regional classifier: per-species counts, confusion matrix, and PR curves.

Install with pip install -e ".[analysis]" to generate the charts; matplotlib loads on
first use.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

_BAR_COLOR = "#3b7a57"


# matplotlib has no stubs here, so the module is typed as Any.
def _pyplot() -> Any:
    import matplotlib

    matplotlib.use("Agg")  # headless: render to file, no display needed
    import matplotlib.pyplot as plt

    return plt


def _save(plt: Any, fig: Any, path: str | Path) -> Path:
    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def plot_species_counts(
    counts: dict[str, int], path: str | Path, title: str, top: int = 20, xlabel: str = "detections"
) -> Path:
    """Horizontal bar chart of per-species counts, the highest `top` shown.

    xlabel defaults to "detections" for the SpeciesNet chart; the regional-head chart
    overrides it, since those are predicted-label counts, not confirmed detections.
    """
    plt = _pyplot()
    ranked = sorted(counts.items(), key=lambda kv: kv[1])[-top:]
    labels = [name for name, _ in ranked]
    values = [count for _, count in ranked]
    fig, ax = plt.subplots(figsize=(8, max(3.0, 0.4 * len(labels))))
    ax.barh(labels, values, color=_BAR_COLOR)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    return _save(plt, fig, path)


def plot_confusion_matrix(
    true: list[str],
    predicted: list[str],
    labels: list[str],
    path: str | Path,
    title: str,
) -> Path:
    """Row-normalized confusion heatmap: each row sums to 1, so a cell is P(predicted | true).

    Row-normalizing (rather than raw counts) keeps the rare classes legible next to the
    common ones, and the off-diagonal mass shows which species the head collapses into which.
    """
    import numpy as np

    plt = _pyplot()
    index = {label: i for i, label in enumerate(labels)}
    n = len(labels)
    matrix = np.zeros((n, n))
    for t, p in zip(true, predicted, strict=True):
        matrix[index[t], index[p]] += 1
    row_sums = matrix.sum(axis=1, keepdims=True)
    normed = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums > 0)
    fig, ax = plt.subplots(figsize=(max(6.0, 0.32 * n), max(6.0, 0.32 * n)))
    im = ax.imshow(normed, cmap="magma", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=6)
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels, fontsize=6)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="P(predicted | true)")
    return _save(plt, fig, path)


def plot_precision_recall(
    proba: Any,
    classes: list[str],
    true: list[str],
    class_names: list[str],
    path: str | Path,
    title: str,
) -> Path:
    """One-vs-rest precision-recall curves for the named classes, with average precision.

    Lets a reader pick a per-species operating point off the head's probabilities rather than
    trusting the single global confidence cutoff; drawn for the low-support tail by default.
    """
    import numpy as np
    from sklearn.metrics import average_precision_score, precision_recall_curve

    plt = _pyplot()
    column = {c: i for i, c in enumerate(classes)}
    fig, ax = plt.subplots(figsize=(7, 6))
    for name in class_names:
        if name not in column:
            continue
        y_true = np.array([1 if t == name else 0 for t in true])
        if y_true.sum() == 0:
            continue
        scores = proba[:, column[name]]
        precision, recall, _ = precision_recall_curve(y_true, scores)
        ap = average_precision_score(y_true, scores)
        ax.plot(recall, precision, label=f"{name} (AP {ap:.2f}, n={int(y_true.sum())})")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_title(title)
    ax.legend(fontsize=7, loc="lower left")
    return _save(plt, fig, path)
