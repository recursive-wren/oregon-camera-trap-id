#!/usr/bin/env python3
"""Render the regional head's confusion matrix and per-class precision-recall curves.

macro-F1 and per-class recall say how well the head does; the confusion matrix says where its
mistakes go (which species collapse into which), and the PR curves let a reader pick an
operating point per species rather than trusting one global confidence cutoff. The PR curves
are drawn for the low-support tail (the medium and few buckets), where the operating-point
choice actually matters. Both read only the cached embeddings and the saved head, so they need
no images and no GPU. Produce the head with `make save-head`, then:

    make plot-regional-diagnostics
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from camera_trap_id.cli import add_head_io
from camera_trap_id.embeddings import pooled_site_split
from camera_trap_id.heads import predict
from camera_trap_id.plots import plot_confusion_matrix, plot_precision_recall
from camera_trap_id.regional import support_bucket
from camera_trap_id.serving import SplitSignature, assert_split_matches, load_head


def main() -> None:
    parser = argparse.ArgumentParser(description="Confusion matrix and PR curves for the head.")
    add_head_io(parser)
    parser.add_argument("--confusion-out", default="docs/confusion_matrix.png")
    parser.add_argument("--pr-out", default="docs/precision_recall.png")
    args = parser.parse_args()

    x_tr, y_tr, _paths_tr, x_te, y_te, _paths_te = pooled_site_split(
        Path(args.embeddings_dir), args.crops_dir, args.test_fraction, args.seed
    )
    if len(y_te) == 0:
        raise SystemExit("no test embeddings found; run extract_embeddings first")

    saved = load_head(args.head)
    # This script always re-derives the by-stem split (pooled_site_split above), so the head it
    # loads must be a by-stem head at the same seed/fraction (HEAD = make save-head).
    assert_split_matches(
        saved,
        SplitSignature(
            by_stem=True,
            merge_cell=False,
            merge_grid=False,
            seed=args.seed,
            test_fraction=args.test_fraction,
        ),
    )
    prediction = predict(saved.head, x_te)

    labels = sorted(set(y_te) | set(prediction.labels))
    confusion_path = plot_confusion_matrix(
        list(y_te),
        prediction.labels,
        labels,
        args.confusion_out,
        "Regional head confusion, row-normalized (held-out test set)",
    )

    # PR curves for the low-support tail, where picking a per-species operating point matters.
    train_counts = Counter(y_tr)
    tail = sorted(
        {c for c in set(y_te) if support_bucket(train_counts.get(c, 0)) in ("medium", "few")},
        key=lambda c: train_counts.get(c, 0),
    )
    pr_path = plot_precision_recall(
        prediction.proba,
        prediction.classes,
        list(y_te),
        tail,
        args.pr_out,
        "Regional head precision-recall, low-support species (held-out test set)",
    )
    print(f"wrote {confusion_path} ({len(labels)} classes)")
    print(f"wrote {pr_path} ({len(tail)} low-support PR curves)")


if __name__ == "__main__":
    main()
