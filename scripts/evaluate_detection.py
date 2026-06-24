#!/usr/bin/env python3
"""Measure empty-vs-animal detection on the full image set: the detector's first job.

The site-disjoint species split is animal-only by construction (its crops come only from
ground-truth animal boxes, so empty frames yield no crop), so empty filtering cannot be scored
there. The dataset's empties are also at physically separate deployments (check_empty_split.py
confirms no camera or site holds both empty and animal frames), so the empty filter is a clean
cross-site property, measured over the full set instead: every frame, empty or animal, scored by
whether the detector found an animal. This reads only the cached predictions
and metadata (no images, no GPU), from the release cache:

    make evaluate-detection

Read the number for what it is, a full-set figure that separates animal-site frames from
empty-only-site frames rather than the harder within-camera case; the written report
(results/detection.md) spells that out.
"""

from __future__ import annotations

import argparse
import json

from camera_trap_id.cli import add_prediction_io
from camera_trap_id.evaluation import run_evaluation
from camera_trap_id.loading import load_records_and_index_or_exit
from camera_trap_id.provenance import run_manifest
from camera_trap_id.report import detection_to_markdown, to_json, write_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Empty-vs-animal detection over the full image set (no split)."
    )
    add_prediction_io(parser)
    parser.add_argument("--out-json", default="outputs/detection.json")
    parser.add_argument("--out-md", default="results/detection.md")
    args = parser.parse_args()

    records, index = load_records_and_index_or_exit(args.predictions, args.metadata)

    # split=None scores every frame: the full-set detection the site-disjoint split cannot.
    result = run_evaluation(records, index, split=None, images_root=args.images_root)
    d = result.detection

    write_report(args.out_json, json.dumps(to_json(result), indent=2))
    write_report(args.out_md, detection_to_markdown(result, manifest=run_manifest()))

    animals, empties = d.tp + d.fn, d.tn + d.fp
    print(f"full set: {animals} animals, {empties} empties")
    print(f"detection: precision {d.precision:.3f}  recall {d.recall:.3f}  f1 {d.f1:.3f}")
    print(f"tp={d.tp} fp={d.fp} fn={d.fn} tn={d.tn}")
    print(f"wrote {args.out_json} and {args.out_md}")


if __name__ == "__main__":
    main()
