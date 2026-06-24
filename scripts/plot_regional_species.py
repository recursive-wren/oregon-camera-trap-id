#!/usr/bin/env python3
"""Chart the species the regional head detects on the held-out test set.

The regional head commits to a species on every crop, so the chart shows the actual wildlife
rather than a pile of "unidentified animal" (where the global model abstains). This scores the
saved head on the held-out test crops and writes the bar chart. It reads only the cached
embeddings and the saved head, no images, no GPU. Produce the head with `make save-head`, then:

    make plot-regional-species
"""

from __future__ import annotations

import argparse
from collections import Counter

from camera_trap_id.cli import add_by_stem, add_head_io
from camera_trap_id.embeddings import held_out_embeddings
from camera_trap_id.heads import predict
from camera_trap_id.plots import plot_species_counts
from camera_trap_id.serving import SplitSignature, assert_split_matches, load_head


def main() -> None:
    parser = argparse.ArgumentParser(description="Chart the regional head's species detections.")
    add_head_io(parser)
    parser.add_argument("--out", default="docs/regional_species.png")
    add_by_stem(parser)
    args = parser.parse_args()

    x_test, y_test, _ = held_out_embeddings(
        args.by_stem, args.embeddings_dir, args.crops_dir, args.test_fraction, args.seed
    )
    if not y_test:
        raise SystemExit("no test embeddings found; run extract_embeddings first")

    saved = load_head(args.head)
    assert_split_matches(
        saved,
        SplitSignature(
            by_stem=args.by_stem,
            merge_cell=False,
            merge_grid=False,
            seed=args.seed,
            test_fraction=args.test_fraction,
        ),
    )
    prediction = predict(saved.head, x_test)
    counts = dict(Counter(prediction.labels))
    out = plot_species_counts(
        counts,
        args.out,
        "Species predicted by the regional head (held-out test set)",
        xlabel="crops assigned (predicted label)",
    )
    print(f"wrote {out}  ({len(prediction.labels)} crops, {len(counts)} species)")


if __name__ == "__main__":
    main()
