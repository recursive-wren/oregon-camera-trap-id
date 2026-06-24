#!/usr/bin/env python3
"""Held-out-year split on the Andrews grid: temporal generalization, not site-disjoint.

The headline holds out whole sites. The Andrews grid also re-deploys the same cameras across
three seasons (..._2019/2020/2021), which lets a different question be asked: does the head hold
up on a new year at cameras it has seen in other years? This holds out one grid year as the test
set and trains on everything else (the grid's other years and all non-grid crops), for each year
in turn.

It is deliberately NOT leak-free: the same grid cameras sit in train under their other years, so
the background is shared and the number is not comparable to the site-disjoint headline. The
signal worth reading is whether accuracy drops from year to year, the temporal drift the site
split cannot show.

CPU only, from the cached embeddings (no images, no GPU). Run once the cache is in place:

    python scripts/year_split_hja.py
"""

from __future__ import annotations

import argparse

from camera_trap_id.embeddings import pooled_features_and_locations
from camera_trap_id.heads import LogisticHead, predict
from camera_trap_id.markdown import markdown_table
from camera_trap_id.metrics import evaluate_classification
from camera_trap_id.provenance import run_manifest
from camera_trap_id.report import write_report
from camera_trap_id.splits import year_held_out_splits


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Held-out-year (temporal) split on the Andrews grid, from the cache."
    )
    parser.add_argument("--embeddings-dir", default="outputs/embeddings/dinov2_vitl14")
    parser.add_argument("--crops-dir", default="outputs/crops")
    parser.add_argument(
        "--prefix", default="HJA_GRID", help="camera-id prefix whose years are held out"
    )
    parser.add_argument("--out-md", default="results/hja_year_split.md")
    args = parser.parse_args()

    features, labels, _, locations = pooled_features_and_locations(
        args.embeddings_dir, args.crops_dir
    )
    splits = year_held_out_splits(locations, args.prefix)
    if not splits:
        raise SystemExit(f"no {args.prefix} crops carry a _YEAR suffix; nothing to hold out")

    rows = []
    for year, train_idx, test_idx in splits:
        head = LogisticHead()
        head.fit(features[train_idx], [labels[i] for i in train_idx])
        prediction = predict(head, features[test_idx])
        report = evaluate_classification(
            list(zip([labels[i] for i in test_idx], prediction.labels, strict=True))
        )
        n_classes = len({labels[i] for i in test_idx})
        rows.append(
            [
                year,
                str(len(test_idx)),
                str(n_classes),
                f"{report.accuracy:.3f}",
                f"{report.macro_f1:.3f}",
            ]
        )
        print(
            f"hold out {args.prefix} {year}: test crops {len(test_idx)}, classes {n_classes}, "
            f"accuracy {report.accuracy:.3f}, macro-F1 {report.macro_f1:.3f}"
        )

    lines = [
        "# Held-out-year split on the Andrews grid",
        "",
        f"A temporal split, not site-disjoint. For each year, every {args.prefix} crop from that "
        "year is the test set and everything else (the grid's other years and all non-grid crops) "
        "is train. Read it with two things in mind. The same grid cameras appear in train under "
        "their other years, so the background is shared and accuracy is not a leak-free number. "
        "And the grid is a narrow species subset, the small-mammal and songbird grid with far "
        "fewer classes than the survey-wide split, so its macro-F1 is not comparable to the "
        "headline: macro-F1 averages over every label the head predicts (the sklearn union "
        "convention), so on a subset this small it is dragged down by the head's occasional "
        "out-of-subset predictions, and accuracy is the steadier read. Read the rows against each "
        "other for a drop across years, the temporal drift the site split cannot show, not "
        "against the headline. Reproduce with `python scripts/year_split_hja.py`.",
        "",
    ]
    lines += markdown_table(
        [f"held-out {args.prefix} year", "test crops", "test classes", "accuracy", "macro F1"],
        rows,
    )
    lines += ["", run_manifest(), ""]
    write_report(args.out_md, "\n".join(lines))
    print(f"wrote {args.out_md}")


if __name__ == "__main__":
    main()
