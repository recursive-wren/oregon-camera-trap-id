#!/usr/bin/env python3
"""Export labeled animal crops from the dataset's ground-truth boxes.

Cuts one crop per annotated animal box and writes it under
<out-dir>/<split>/<category>/. The manifest's split column is the by-camera split, kept
for bookkeeping only: the leak-free by-site split the headline uses is re-derived
downstream from the pooled embeddings (pooled_site_split), so the reported numbers do not
rest on this column. Writes a manifest CSV. The run is resumable (existing crops are
skipped) and skips images it cannot open.

Needs Pillow (pip install -e ".[train]"). Run on the machine with the images.
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter
from pathlib import Path

from camera_trap_id.cli import add_split_params
from camera_trap_id.crops import CropSpec, crop_filename, crop_specs, slug, square_box
from camera_trap_id.dataset import build_index, load_coco
from camera_trap_id.logsetup import setup_logging
from camera_trap_id.progress import progress
from camera_trap_id.splits import split_from_index


def _ordered(specs: list[CropSpec]) -> list[CropSpec]:
    # Deterministic order so a per-class cap and resumed runs are reproducible.
    return sorted(specs, key=lambda s: (s.category, s.image_id, s.ann_id))


def main() -> None:
    log = setup_logging()
    parser = argparse.ArgumentParser(description="Export labeled animal crops.")
    parser.add_argument("--metadata", required=True, help="COCO Camera Traps JSON")
    parser.add_argument("--images-root", required=True, help="directory holding the images")
    parser.add_argument("--out-dir", default="outputs/crops")
    add_split_params(parser)
    parser.add_argument(
        "--pad",
        type=float,
        default=0.4,
        help="superset margin around the square crop; a generous pad lets a tighter "
        "framing be derived later by re-embedding, not re-cropping",
    )
    parser.add_argument(
        "--limit", type=int, default=0, help="sample only N crops, for a walking-skeleton run"
    )
    parser.add_argument(
        "--max-per-class", type=int, default=0, help="cap train crops per class (0 = no cap)"
    )
    args = parser.parse_args()

    try:
        from PIL import Image
    except ImportError:
        raise SystemExit(
            "error: Pillow is required. Install with: pip install -e '.[train]'"
        ) from None

    meta = Path(args.metadata)
    if not meta.exists():
        raise SystemExit(f"error: metadata file not found: {meta}")
    coco = load_coco(meta)
    split = split_from_index(build_index(coco), test_fraction=args.test_fraction, seed=args.seed)
    test_locations = set(split.test_locations)

    images_root = Path(args.images_root)
    out_dir = Path(args.out_dir)
    manifest_rows: list[tuple[str, str, str, str, str, str]] = []
    written = Counter()
    train_per_class: Counter[str] = Counter()
    skipped_missing = skipped_failed = skipped_degenerate = 0
    first_error: str | None = None

    specs = _ordered(crop_specs(coco))
    if args.limit:
        # Sample across categories (the specs are sorted by category) so a skeleton
        # run still has several classes, not just the alphabetically-first one.
        specs = random.Random(args.seed).sample(specs, min(args.limit, len(specs)))
    for spec in progress(specs, "cropping crops"):
        side = "test" if spec.location in test_locations else "train"
        if args.max_per_class and side == "train":
            if train_per_class[spec.category] >= args.max_per_class:
                continue
            train_per_class[spec.category] += 1

        dest = out_dir / side / slug(spec.category)
        out_path = dest / crop_filename(spec.image_id, spec.ann_id)
        rel = out_path.relative_to(out_dir).as_posix()
        row = (rel, side, spec.category, spec.image_id, spec.location or "", spec.ann_id)
        if out_path.exists():  # resumable: the crop is already on disk
            manifest_rows.append(row)
            written[side] += 1
            continue

        source = images_root / spec.file_name
        if not source.exists():
            skipped_missing += 1
            continue
        try:
            with Image.open(source) as image:
                image = image.convert("RGB")
                box = square_box(spec.bbox, image.width, image.height, pad=args.pad)
                if box[2] <= box[0] or box[3] <= box[1]:  # degenerate zero-area box
                    skipped_degenerate += 1
                    continue
                crop = image.crop(box)
            dest.mkdir(parents=True, exist_ok=True)
            crop.save(out_path, "JPEG", quality=90)
            manifest_rows.append(row)  # record only crops actually written
            written[side] += 1
        except Exception as exc:  # skip corrupt images, but do not hide the reason
            skipped_failed += 1
            if first_error is None:
                first_error = f"{type(exc).__name__}: {exc}"

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "manifest.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "split", "category", "image_id", "location", "ann_id"])
        writer.writerows(manifest_rows)

    log.info("train crops: %d   test crops: %d", written["train"], written["test"])
    skip_log = log.warning if skipped_failed else log.info
    skip_log(
        "skipped: %d missing, %d zero-area box, %d failed",
        skipped_missing,
        skipped_degenerate,
        skipped_failed,
    )
    if first_error:
        log.warning("first failure was: %s", first_error)
    log.info("manifest: %s", out_dir / "manifest.csv")


if __name__ == "__main__":
    main()
