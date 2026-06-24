#!/usr/bin/env python3
"""Score the regional head on detector boxes instead of ground-truth boxes.

The headline regional accuracy is measured on ground-truth COCO boxes, but in deployment
the head is fed MegaDetector boxes (from the SpeciesNet predictions), which differ in
tightness and centering. This matches each detector box to a ground-truth box by IoU to
borrow the label, cuts the crop the way the head was trained (square_box with the saved
pad, then the saved frame at embed time), embeds it, and scores the head.

For each matched animal it scores two crops: the detector box, and (reusing the cached
ground-truth embedding) the ground-truth box. Reporting both on the *same* animals
isolates the box-shift effect from the detected-subset effect, and shows top-label ECE
for each.

The detector-box embeddings are the one part that needs the images and a GPU. The first run
embeds them and writes them to --detector-cache; later runs load that cache and reproduce the
number on CPU, no images or backbone (pass --recompute to rebuild it, e.g. after changing the
head's crop framing). Run the first time on the GPU machine after `make save-head`:

    pip install -e ".[run,train]"   # plus torch for your GPU (SETUP.md)
    make eval-detector
"""

from __future__ import annotations

import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path

from camera_trap_id.backbone import embed_pil_images, load_backbone, resolve_device
from camera_trap_id.calibration import calibration
from camera_trap_id.cli import add_by_stem, add_head_io
from camera_trap_id.config import default_config
from camera_trap_id.crops import crop_filename, crop_specs, square_box
from camera_trap_id.dataset import build_index, load_coco
from camera_trap_id.detection_match import aligned_cache_rows, match_predictions_to_gt
from camera_trap_id.embeddings import (
    load_embeddings,
    pooled_site_split,
    save_embeddings,
)
from camera_trap_id.loading import require_existing
from camera_trap_id.matching import RecordMatcher
from camera_trap_id.progress import progress
from camera_trap_id.records import load_predictions
from camera_trap_id.regional import support_bucket
from camera_trap_id.serving import (
    SplitSignature,
    assert_split_matches,
    classify_embeddings,
    load_head,
)
from camera_trap_id.splits import split_from_index


def _accuracy(preds, labels):
    return sum(p.label == y for p, y in zip(preds, labels, strict=True)) / len(labels)


def _ece(preds, labels):
    return calibration(
        [(p.label == y, p.confidence) for p, y in zip(preds, labels, strict=True)]
    ).ece


def _by_support(preds, labels, train_counts):
    tally: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for pred, label in zip(preds, labels, strict=True):
        bucket = tally[support_bucket(train_counts.get(label, 0))]
        bucket[0] += int(pred.label == label)
        bucket[1] += 1
    return tally


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the regional head on detector boxes.")
    parser.add_argument(
        "--metadata", default="data/oregon/oregon_critters.json", help="COCO Camera Traps JSON"
    )
    parser.add_argument(
        "--images-root",
        default=None,
        help="directory holding the images; needed only to build the detector-box cache (GPU)",
    )
    parser.add_argument("--predictions", default="outputs/predictions.json")
    add_head_io(parser)
    parser.add_argument("--iou", type=float, default=0.5, help="IoU to count a detector box a hit")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--limit", type=int, default=0, help="sample N matched boxes (0 = all)")
    parser.add_argument("--chunk", type=int, default=512, help="crops cut and embedded per step")
    parser.add_argument(
        "--detector-cache",
        default="outputs/embeddings/dinov2_vitl14/detector_boxes.npz",
        help="detector-box embedding cache; loaded if present (CPU), else built here and saved",
    )
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="re-embed the detector boxes even if the cache exists",
    )
    add_by_stem(parser)
    args = parser.parse_args()

    require_existing(metadata=args.metadata, predictions=args.predictions)

    import numpy as np
    from PIL import Image

    coco = load_coco(Path(args.metadata))
    index = build_index(coco)

    # Resolve the held-out test set, the cached ground-truth embeddings (the paired control),
    # and the training-support counts, all from the same split the head was trained on. With
    # --by-stem the test set is the site-disjoint one (paired -G/-T cameras kept together).
    emb_dir = Path(args.embeddings_dir)
    test_locations: set[str] = set()
    test_crop_names: set[str] = set()
    if args.by_stem:
        x_tr, y_tr, paths_tr, x_te, _y_te, paths_te = pooled_site_split(
            emb_dir, args.crops_dir, args.test_fraction, args.seed
        )
        test_crop_names = {Path(p).name for p in paths_te}
        train_counts = Counter(y_tr)
        pool_x = np.concatenate([x_tr, x_te])
        pool_paths = list(paths_tr) + list(paths_te)
        gt_vector_by_name = {Path(p).name: pool_x[i] for i, p in enumerate(pool_paths)}
    else:
        test_locations = set(
            split_from_index(index, test_fraction=args.test_fraction, seed=args.seed).test_locations
        )
        x_test, _, paths_test = load_embeddings(emb_dir / "test.npz")
        gt_vector_by_name = {Path(p).name: x_test[i] for i, p in enumerate(paths_test)}
        train_counts = Counter(np.load(emb_dir / "train.npz")["labels"].tolist())

    # Ground-truth animal boxes per image, restricted to the held-out test set.
    gt_by_image: dict[str, list] = defaultdict(list)
    for spec in crop_specs(coco):
        if args.by_stem:
            keep = crop_filename(spec.image_id, spec.ann_id) in test_crop_names
        else:
            keep = spec.location in test_locations
        if keep:
            gt_by_image[spec.image_id].append(spec)
    size_by_image = {
        str(img["id"]): (img.get("width"), img.get("height")) for img in coco["images"]
    }

    matcher = RecordMatcher(index, args.images_root)
    images_root = Path(args.images_root) if args.images_root else None

    # Fill any image size the metadata lacks by opening the image, so the matcher can place its
    # boxes in pixels (this dataset records sizes, so it rarely fires). It needs the images, so it
    # is skipped on the CPU cache path. Then match each detector box to a ground-truth box.
    if images_root is not None:
        for image_id, image_specs in gt_by_image.items():
            width, height = size_by_image.get(image_id, (None, None))
            if not width or not height:
                try:
                    with Image.open(images_root / image_specs[0].file_name) as image:
                        size_by_image[image_id] = image.size
                except Exception:  # unreadable image: leave the size unset
                    pass
    matched = list(
        match_predictions_to_gt(
            load_predictions(args.predictions, default_config()),
            gt_by_image,
            size_by_image,
            matcher,
            args.iou,
        )
    )

    if not matched:
        raise SystemExit("no detector box matched a ground-truth animal box; check the inputs")
    if args.limit:
        matched = random.Random(args.seed).sample(matched, min(args.limit, len(matched)))

    head = load_head(args.head)
    assert_split_matches(
        head,
        SplitSignature(
            by_stem=args.by_stem,
            merge_cell=False,
            merge_grid=False,
            seed=args.seed,
            test_fraction=args.test_fraction,
        ),
    )
    cache_path = Path(args.detector_cache)
    use_cache = cache_path.exists() and not args.recompute

    labels: list[str]
    gt_vectors: list
    if use_cache:
        # CPU path: the detector-box embeddings were cached on a prior GPU run, keyed by crop name,
        # so reproduce the scoring without the images or the backbone.
        det_x, _det_labels, det_names = load_embeddings(cache_path)
        det_by_name = {name: det_x[i] for i, name in enumerate(det_names)}
        items = ((crop_filename(s.image_id, s.ann_id), s.category) for s, _box in matched)
        labels, gt_vectors, det_vectors = aligned_cache_rows(items, gt_vector_by_name, det_by_name)
        det_features = np.asarray(det_vectors)
    else:
        # GPU path: cut each detector box and embed it through the backbone in chunks (peak memory
        # stays a few hundred MB), tracking the crop name so the embeddings can be cached. Each kept
        # animal has a valid detector crop and a cached ground-truth crop, so the rows stay aligned.
        if images_root is None:
            raise SystemExit(
                f"no detector-box cache at {cache_path}; pass --images-root to embed the boxes on "
                "the GPU, which also writes the cache for CPU reruns"
            )
        device = resolve_device(args.device)
        model, preprocess = load_backbone(head.backbone, device)
        labels = []
        gt_vectors = []
        det_names = []
        det_chunks: list = []
        crops_chunk: list = []

        def flush() -> None:
            if crops_chunk:
                det_chunks.append(
                    embed_pil_images(crops_chunk, preprocess, model, device, frame=head.frame)
                )
                crops_chunk.clear()

        for spec, det_box in progress(matched, "scoring detector crops"):
            name = crop_filename(spec.image_id, spec.ann_id)
            gt_vector = gt_vector_by_name.get(name)
            if gt_vector is None:
                continue
            try:
                with Image.open(images_root / spec.file_name) as image:
                    rgb = image.convert("RGB")
                    box = square_box(det_box, rgb.width, rgb.height, pad=head.pad)
                    if box[2] <= box[0] or box[3] <= box[1]:
                        continue
                    crop = rgb.crop(box)
            except Exception:  # skip an unreadable or undecodable image
                continue
            crops_chunk.append(crop)
            labels.append(spec.category)
            gt_vectors.append(gt_vector)
            det_names.append(name)
            if len(crops_chunk) >= args.chunk:
                flush()
        flush()
        det_features = np.concatenate(det_chunks) if det_chunks else np.empty((0,))
        if labels:
            save_embeddings(cache_path, det_features, labels, det_names)

    if not labels:
        raise SystemExit("no paired crops to score; is the embeddings cache the one for this head?")

    det_preds = classify_embeddings(head, det_features)
    gt_preds = classify_embeddings(head, np.asarray(gt_vectors))

    print(f"matched detector boxes scored: {len(labels)} (IoU >= {args.iou})")
    print(
        f"ground-truth box accuracy (same animals): {_accuracy(gt_preds, labels):.3f}  "
        f"top-label ECE {_ece(gt_preds, labels):.3f}"
    )
    print(
        f"detector box accuracy:                    {_accuracy(det_preds, labels):.3f}  "
        f"top-label ECE {_ece(det_preds, labels):.3f}"
    )
    gt_support = _by_support(gt_preds, labels, train_counts)
    det_support = _by_support(det_preds, labels, train_counts)
    print("by support (ground-truth -> detector accuracy):")
    for name in ("many", "medium", "few"):
        if name in det_support:
            gt_correct, total = gt_support[name]
            det_correct, _ = det_support[name]
            print(
                f"  {name:>6}: {gt_correct / total:.3f} -> {det_correct / total:.3f}  over {total}"
            )


if __name__ == "__main__":
    main()
