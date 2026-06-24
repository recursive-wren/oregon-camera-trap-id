#!/usr/bin/env python3
"""End-to-end species ID on the animal stream: detector recall folded into the head.

The headline regional accuracy scores the head on ground-truth crops, handed the animal. A
deployed survey also loses the animals the detector never boxes. This folds that in: over
every animal crop in the held-out test set, an animal counts correct only if a detector box
localized it (IoU >= 0.5) and the head then named it right; the animals the detector missed
count as errors. Empty rejection is out of scope here: the test sites hold no empties (see
results/detection.md), so the within-camera false-trigger case a real survey faces is not in
this number.

CPU only, from the release cache: no images and no GPU. It reads the detector boxes from
predictions.json and the image sizes from the metadata, matches them to the ground-truth
boxes by IoU, and reuses the cached ground-truth crop embeddings for the head's calls (equal
to the head's accuracy on detector boxes, results/detector_boxes.md, so the box shift is
folded in). Run after `make save-head`:

    make eval-end-to-end
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from camera_trap_id.cli import add_head_io, add_merge_cell
from camera_trap_id.config import default_config
from camera_trap_id.crops import crop_filename, crop_specs
from camera_trap_id.dataset import build_index, load_coco
from camera_trap_id.detection_match import match_predictions_to_gt
from camera_trap_id.embeddings import pooled_site_split
from camera_trap_id.loading import require_existing
from camera_trap_id.matching import RecordMatcher
from camera_trap_id.metrics import macro_f1_excluding
from camera_trap_id.provenance import run_manifest
from camera_trap_id.records import load_predictions
from camera_trap_id.regional import support_bucket
from camera_trap_id.report import end_to_end_markdown, write_report
from camera_trap_id.serving import (
    SplitSignature,
    assert_split_matches,
    classify_embeddings,
    load_head,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Animal-stream end-to-end species ID (cache only, no images, no GPU)."
    )
    parser.add_argument(
        "--metadata", default="data/oregon/oregon_critters.json", help="COCO Camera Traps JSON"
    )
    parser.add_argument("--predictions", default="outputs/predictions.json")
    add_head_io(parser)
    parser.add_argument("--images-root", default=None, help="prefix to strip from prediction paths")
    parser.add_argument("--iou", type=float, default=0.5, help="IoU to count a detector box a hit")
    parser.add_argument("--out-md", default="results/end_to_end.md")
    add_merge_cell(parser)
    args = parser.parse_args()

    require_existing(metadata=args.metadata, predictions=args.predictions)
    coco = load_coco(Path(args.metadata))
    index = build_index(coco)

    # The head's call on each held-out test crop, from the cached ground-truth embeddings.
    x_tr, y_tr, _paths_tr, x_te, _y_te, paths_te = pooled_site_split(
        Path(args.embeddings_dir),
        args.crops_dir,
        args.test_fraction,
        args.seed,
        merge_cell=args.merge_cell,
    )
    test_crop_names = {Path(p).name for p in paths_te}
    train_counts = Counter(y_tr)
    head = load_head(args.head)
    assert_split_matches(
        head,
        SplitSignature(
            by_stem=True,
            merge_cell=args.merge_cell,
            merge_grid=False,
            seed=args.seed,
            test_fraction=args.test_fraction,
        ),
    )
    test_preds = classify_embeddings(head, x_te)
    pred_by_name = {Path(p).name: pr for p, pr in zip(paths_te, test_preds, strict=True)}

    # Every held-out test animal crop, with its ground-truth box and category. Drop the few on
    # images whose metadata carries no size: without a size the normalized detector boxes can't
    # be put in pixels to match, so those animals are excluded rather than scored as misses.
    size_by_image = {
        str(img["id"]): (img.get("width"), img.get("height")) for img in coco["images"]
    }
    gt_by_image: dict[str, list] = defaultdict(list)
    excluded_no_size = 0
    for spec in crop_specs(coco):
        if crop_filename(spec.image_id, spec.ann_id) not in test_crop_names:
            continue
        width, height = size_by_image.get(str(spec.image_id), (None, None))
        if not width or not height:
            excluded_no_size += 1
            continue
        gt_by_image[str(spec.image_id)].append(spec)
    test_specs = [spec for specs in gt_by_image.values() for spec in specs]
    n_total = len(test_specs)
    if not n_total:
        raise SystemExit("no test animal crops with image sizes; check the metadata and cache")

    # Match each detector box to a ground-truth box by IoU; record which GT animals were found.
    matcher = RecordMatcher(index, args.images_root)
    found = {
        (spec.image_id, spec.ann_id)
        for spec, _box in match_predictions_to_gt(
            load_predictions(args.predictions, default_config()),
            gt_by_image,
            size_by_image,
            matcher,
            args.iou,
        )
    }

    # Tally end to end and by training support: an animal is right only if found AND named right.
    # Also collect (true, predicted) pairs for the end-to-end macro-F1, encoding a detector miss as
    # a sentinel so it scores a recall miss for the true species without becoming its own class.
    MISSED = "(detector miss)"
    e2e_pairs: list[tuple[str, str]] = []
    tally: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])  # total, found, correct
    n_found = n_correct = 0
    for spec in test_specs:
        bucket = tally[support_bucket(train_counts.get(spec.category, 0))]
        bucket[0] += 1
        if (spec.image_id, spec.ann_id) not in found:
            e2e_pairs.append((spec.category, MISSED))
            continue
        n_found += 1
        bucket[1] += 1
        pred = pred_by_name.get(crop_filename(spec.image_id, spec.ann_id))
        e2e_pairs.append((spec.category, pred.label if pred is not None else MISSED))
        if pred is not None and pred.label == spec.category:
            n_correct += 1
            bucket[2] += 1
    e2e_macro_f1 = macro_f1_excluding(e2e_pairs, MISSED)

    by_support = [(name, *tally[name]) for name in ("many", "medium", "few") if tally[name][0]]
    md = end_to_end_markdown(
        n_total, n_found, n_correct, e2e_macro_f1, by_support, manifest=run_manifest(args.seed)
    )
    write_report(args.out_md, md)

    if excluded_no_size:
        print(f"excluded {excluded_no_size} test crops on images with no size in the metadata")
    print(f"test animals: {n_total}")
    print(f"detector found: {n_found}  (recall {n_found / n_total:.3f})")
    print(f"head correct on found: {n_correct}  ({n_correct / n_found:.3f})")
    print(f"end-to-end accuracy (detector misses counted): {n_correct / n_total:.3f}")
    print(f"end-to-end macro-F1 (detector misses counted): {e2e_macro_f1:.3f}")
    print(f"wrote {args.out_md}")


if __name__ == "__main__":
    main()
