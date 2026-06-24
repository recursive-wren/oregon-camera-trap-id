#!/usr/bin/env python3
"""Score the regional head per burst (detection event) instead of per crop.

The headline regional accuracy is per crop, but camera traps fire bursts, so the same
animal spans several frames. This dataset carries no sequence id, so bursts are
reconstructed from each crop's location and timestamp: detections at the same location
within a time gap (30 minutes by default) form one burst. The grouping uses no species
label at all, not the true one (which would leak the answer into the burst boundaries,
making every burst single-species so soft-voting could only ever help) and not the
predicted one (which would be a no-op, since every crop in such a group already shares
the argmax). Location and time is what a detector alone provides at deployment. The
head's per-crop probabilities are soft-voted over each burst and one call is scored per
burst.

It reads only the metadata JSON, the cached test embeddings, and the saved head: no images
and no GPU. The output reports how many crops actually carried a
timestamp, so a missing-time fallback can never masquerade as a real result. Produce the
head with `make save-head`, then:

    make eval-sequences
"""

from __future__ import annotations

import argparse
from pathlib import Path

from camera_trap_id.calibration import apply_temperature
from camera_trap_id.cli import add_by_stem, add_head_io, add_merge_cell
from camera_trap_id.crops import crop_filename, crop_specs
from camera_trap_id.dataset import load_coco
from camera_trap_id.embeddings import held_out_embeddings
from camera_trap_id.events import DEFAULT_GAP_MINUTES, event_keys
from camera_trap_id.loading import require_existing
from camera_trap_id.metrics import evaluate_classification
from camera_trap_id.provenance import run_manifest
from camera_trap_id.report import sequences_markdown, write_report
from camera_trap_id.sequences import aggregate_sequences
from camera_trap_id.serving import SplitSignature, assert_split_matches, load_head


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the regional head per detection event.")
    parser.add_argument(
        "--metadata", default="data/oregon/oregon_critters.json", help="COCO Camera Traps JSON"
    )
    add_head_io(parser)
    parser.add_argument("--gap-minutes", type=int, default=DEFAULT_GAP_MINUTES)
    parser.add_argument("--out-md", default="results/sequences.md")
    add_by_stem(parser)
    add_merge_cell(parser)
    args = parser.parse_args()

    require_existing(metadata=args.metadata)

    import numpy as np

    coco = load_coco(Path(args.metadata))
    loc_by_image = {str(img["id"]): img.get("location") for img in coco["images"]}
    time_by_image = {str(img["id"]): img.get("datetime") for img in coco["images"]}
    image_by_crop = {
        crop_filename(spec.image_id, spec.ann_id): spec.image_id for spec in crop_specs(coco)
    }

    x_test, y_test, paths_test = held_out_embeddings(
        args.by_stem,
        args.embeddings_dir,
        args.crops_dir,
        args.test_fraction,
        args.seed,
        merge_cell=args.merge_cell,
    )
    if not y_test:
        raise SystemExit("no test embeddings found; run extract_embeddings first")

    saved = load_head(args.head)
    assert_split_matches(
        saved,
        SplitSignature(
            by_stem=args.by_stem,
            merge_cell=args.merge_cell,
            merge_grid=False,
            seed=args.seed,
            test_fraction=args.test_fraction,
        ),
    )
    # Soft-vote on the calibrated (temperature-scaled) probabilities, the same surface the
    # coverage table thresholds on, so the burst vote and the operating point agree. Temperature
    # leaves the per-crop argmax unchanged, so the per-crop number still reproduces the headline;
    # it only reweights the average within a burst.
    proba = np.asarray(apply_temperature(saved.head.predict_proba(x_test), saved.temperature))
    classes = [str(c) for c in saved.head.classes_]

    image_ids = [image_by_crop.get(Path(p).name) for p in paths_test]
    locations = [str(loc_by_image.get(i)) if i is not None else "?" for i in image_ids]
    datetimes = [time_by_image.get(i) if i is not None else None for i in image_ids]
    timed = sum(1 for value in datetimes if value is not None)

    # Group by location and time only, a constant in the species slot, never the label.
    # Keying on the true species would leak the answer into the burst boundaries.
    burst = ["burst"] * len(locations)
    keys = event_keys(locations, burst, datetimes, gap_minutes=args.gap_minutes)
    per_crop_pred = [classes[int(i)] for i in proba.argmax(axis=1)]
    ev_truth, ev_pred = aggregate_sequences(proba, classes, keys, list(y_test))

    n_events = len(ev_truth)
    crops_per_event = len(y_test) / n_events if n_events else 0.0
    cr = evaluate_classification(list(zip(list(y_test), per_crop_pred, strict=True)))
    er = evaluate_classification(list(zip(ev_truth, ev_pred, strict=True)))

    md = sequences_markdown(
        n_crops=len(y_test),
        n_events=n_events,
        crops_per_event=crops_per_event,
        timed=timed,
        gap_minutes=args.gap_minutes,
        per_crop_accuracy=cr.accuracy,
        per_crop_macro_f1=cr.macro_f1,
        per_event_accuracy=er.accuracy,
        per_event_macro_f1=er.macro_f1,
        manifest=run_manifest(args.seed),
    )
    write_report(args.out_md, md)

    print(f"crops {len(y_test)}   events {n_events}   mean crops/event {crops_per_event:.2f}")
    print(f"crops with a timestamp: {timed}/{len(y_test)}   event gap {args.gap_minutes} min")
    print(f"per crop   accuracy {cr.accuracy:.3f}   macro-F1 {cr.macro_f1:.3f}")
    print(f"per event  accuracy {er.accuracy:.3f}   macro-F1 {er.macro_f1:.3f}")
    print(f"wrote {args.out_md}")


if __name__ == "__main__":
    main()
