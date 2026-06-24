#!/usr/bin/env python3
"""Run the held-out evaluation and write a metrics report.

Run on the machine that produced the predictions. Computes species classification
and empty-vs-animal detection metrics on the location-disjoint test split, then
writes a JSON file and a markdown report.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from camera_trap_id.cli import add_by_stem, add_prediction_io, add_split_params
from camera_trap_id.embeddings import read_manifest
from camera_trap_id.evaluation import run_evaluation
from camera_trap_id.loading import load_records_and_index_or_exit
from camera_trap_id.provenance import run_manifest
from camera_trap_id.report import to_json, to_markdown, write_report
from camera_trap_id.splits import Split, held_out_sites, site_stem, split_from_index


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate predictions on the held-out split.")
    add_prediction_io(parser)
    add_split_params(parser)
    add_by_stem(parser)
    parser.add_argument("--crops-dir", default="outputs/crops")
    parser.add_argument("--out-json", default="outputs/metrics.json")
    parser.add_argument("--out-md", default="outputs/metrics.md")
    parser.add_argument("--top", type=int, default=50, help="per-class rows in the report")
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=1000,
        help="site-bootstrap resamples for 95%% CIs (0 to skip)",
    )
    args = parser.parse_args()

    records, index = load_records_and_index_or_exit(args.predictions, args.metadata)
    if args.by_stem:
        # Hold out whole physical sites, the same test sites the regional head uses, so the
        # SpeciesNet baseline and the head are compared on one split. The canonical test
        # sites come from the crop manifest (the animal-image universe); a whole site's
        # locations (its paired -G/-T cameras) all land on one side.
        manifest_path = Path(args.crops_dir) / "manifest.csv"
        try:
            manifest = read_manifest(manifest_path)
        except FileNotFoundError:
            raise SystemExit(
                f"error: --by-stem needs the crop manifest at {manifest_path}; "
                "run `make crops` first"
            ) from None
        test_stems = held_out_sites(
            [site_stem(row.location) for row in manifest], args.test_fraction, args.seed
        )
        image_locations = sorted({e.location for e in index if e.location is not None})
        test_locs = [loc for loc in image_locations if site_stem(loc) in test_stems]
        train_locs = [loc for loc in image_locations if site_stem(loc) not in test_stems]
        split = Split(train_locations=train_locs, test_locations=test_locs)
    else:
        split = split_from_index(index, test_fraction=args.test_fraction, seed=args.seed)
    result = run_evaluation(
        records,
        index,
        split,
        args.images_root,
        n_bootstrap=args.bootstrap,
        bootstrap_seed=args.seed,
    )

    write_report(args.out_json, json.dumps(to_json(result), indent=2))
    write_report(args.out_md, to_markdown(result, args.top, manifest=run_manifest(args.seed)))

    c = result.classification
    d = result.detection
    print(f"evaluated: {result.n_evaluated} test images")
    print(f"unmatched: {result.n_unmatched}   unmapped: {result.n_unmapped}")
    print(f"species:   accuracy {c.accuracy:.3f}  macro-F1 {c.macro_f1:.3f}")
    if result.accuracy_ci and result.macro_f1_ci:
        print(
            f"95% CI:    accuracy [{result.accuracy_ci.low:.3f}, {result.accuracy_ci.high:.3f}]  "
            f"macro-F1 [{result.macro_f1_ci.low:.3f}, {result.macro_f1_ci.high:.3f}]"
        )
    print(
        f"single-species accuracy {result.single_species_accuracy:.3f} "
        f"({result.n_multi_species} multi-species frames in test)"
    )
    print(
        f"committed: {result.n_committed}/{result.n_evaluated} got a usable label, "
        f"accuracy on those {result.committed_accuracy:.3f}"
    )
    high = next((p for p in result.confidence_curve if p.threshold >= 0.9), None)
    if high:
        print(
            f"at score>={high.threshold:.2f}: coverage {high.coverage:.3f}, "
            f"accuracy {high.accuracy:.3f}"
        )
    print(f"detection: precision {d.precision:.3f}  recall {d.recall:.3f}  f1 {d.f1:.3f}")
    top_unmapped = sorted(result.unmapped_labels.items(), key=lambda kv: kv[1], reverse=True)
    print("top unmapped predictions:")
    for name, count in top_unmapped[:15]:
        print(f"  {count:>6}  {name}")
    print(f"wrote {args.out_json} and {args.out_md}")


if __name__ == "__main__":
    main()
