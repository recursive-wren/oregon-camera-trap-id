#!/usr/bin/env python3
"""Diagnose where one species' test crops are misread, and why.

The per-species table in results/regional.md flags low-recall classes and the labels
their crops are most often mistaken for; for example, "other bird" lands at 0.00 recall
with 29 of its 50 crops read as black-tailed deer. A bird called a deer is not random, so
this unpacks one such class. It refits the same linear head the evaluation uses (logistic
regression on all of train; see evaluate_regional, which refits the winner on full train
before scoring test), runs it on the held-out test crops of the target species, and reports:

  1. the spread of predicted labels, with how confident each call is,
  2. the confidence overall and the probability the head still puts on the true class
     (near zero means no signal, not a near miss),
  3. the crop size against the class it is mistaken for and the whole test set (crops are
     saved unresized, so a smaller crop means a smaller, more distant animal box),
  4. how many images and cameras the crops span, and the top few (a few sites point to a
     localized box or label artifact; a wide spread points to the class itself).

Together those separate a tiny-crop problem from a label-soup or localized-box one. With
--dump-examples it also copies the most confident misreads out (tagged with the predicted
label) so they can be eyeballed, the one thing the numbers cannot settle. CPU only; reads
the cached embeddings, the crops manifest, and the crop files (not the source images):

    python scripts/diagnose_confusion.py --species "other bird"
    python scripts/diagnose_confusion.py --species "other bird" --dump-examples 12
"""

from __future__ import annotations

import argparse
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from camera_trap_id.cli import add_by_stem, add_split_params
from camera_trap_id.crops import slug
from camera_trap_id.embeddings import (
    load_embeddings,
    pooled_site_split,
    read_manifest,
)
from camera_trap_id.heads import LogisticHead, predict
from camera_trap_id.metrics import median


def _crop_sides(paths: list[str], crops_dir: Path) -> list[float]:
    """Mean side in pixels of each crop file that opens. Crops are saved unresized, so this
    tracks the animal's box size. Missing files or a missing Pillow are skipped quietly."""
    try:
        from PIL import Image
    except ImportError:
        return []
    sides: list[float] = []
    for rel in paths:
        try:
            with Image.open(crops_dir / rel) as image:
                sides.append((image.width + image.height) / 2)
        except OSError:
            continue
    return sides


def _sample(pool: list[str], cap: int, rng: Any) -> list[str]:
    """Up to `cap` paths drawn without replacement, to keep the size baselines quick."""
    if len(pool) <= cap:
        return pool
    chosen = rng.choice(len(pool), cap, replace=False)
    return [pool[int(j)] for j in chosen]


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose where one species' crops are misread.")
    parser.add_argument("--embeddings-dir", default="outputs/embeddings/dinov2_vitl14")
    parser.add_argument("--crops-dir", default="outputs/crops")
    parser.add_argument("--species", default="other bird", help="true label to diagnose")
    parser.add_argument("--top", type=int, default=5, help="rows per ranking")
    parser.add_argument(
        "--size-sample", type=int, default=400, help="crops opened per baseline class for size"
    )
    parser.add_argument(
        "--dump-examples",
        type=int,
        default=0,
        help="copy this many target crops (most confident first) to --dump-dir to inspect",
    )
    parser.add_argument("--dump-dir", default="outputs/diagnose_examples")
    add_by_stem(parser)
    add_split_params(parser)
    args = parser.parse_args()

    import numpy as np

    emb = Path(args.embeddings_dir)
    crops_dir = Path(args.crops_dir)
    if args.by_stem:
        x_train, y_train, _, x_test, y_test, paths_test = pooled_site_split(
            emb, crops_dir, args.test_fraction, args.seed
        )
    else:
        x_train, y_train, _ = load_embeddings(emb / "train.npz")
        x_test, y_test, paths_test = load_embeddings(emb / "test.npz")
    if not y_train or not y_test:
        raise SystemExit("empty embeddings cache; run extract_embeddings first")

    head = LogisticHead().fit(x_train, y_train)
    prediction = predict(head, x_test)
    classes = prediction.classes

    target = args.species
    idx = [i for i, label in enumerate(y_test) if label == target]
    if not idx:
        raise SystemExit(
            f"no test crops with true label {target!r}; pass --species with a label from the "
            "per-species table in results/regional.md"
        )
    n = len(idx)
    pred_labels = [prediction.labels[i] for i in idx]
    conf = [prediction.confidence[i] for i in idx]

    # 1. Where the crops go, and how confident each call is.
    spread = Counter(pred_labels)
    correct = spread.get(target, 0)
    print(f"{target}: {n} held-out test crops, recall {correct / n:.2f} ({correct}/{n} correct)")
    print("predicted as:")
    for label, count in spread.most_common(args.top):
        label_conf = [conf[k] for k in range(n) if pred_labels[k] == label]
        mean_conf = sum(label_conf) / len(label_conf)
        print(f"  {count:>4} ({count / n:5.1%})  {label:<24} mean conf {mean_conf:.2f}")
    shown = sum(count for _, count in spread.most_common(args.top))
    if n - shown:
        print(f"  {n - shown:>4} ({(n - shown) / n:5.1%})  (other labels)")

    # 2. Confidence overall, and the probability mass still on the true class.
    print(
        f"\nconfidence on these crops: median {median(conf):.2f}, "
        f"range [{min(conf):.2f}, {max(conf):.2f}]"
    )
    if target in classes:
        col = classes.index(target)
        truth_mass = [float(prediction.proba[i, col]) for i in idx]
        print(
            f"probability still on the true class: median {median(truth_mass):.3f} "
            "(near zero means the head finds no signal for it, not a near miss)"
        )

    # 3. Crop size: are these crops smaller than the class they are mistaken for?
    dominant = next((label for label, _ in spread.most_common() if label != target), None)
    target_sides = _crop_sides([paths_test[i] for i in idx], crops_dir)
    if not target_sides:
        print("\ncrop files not found under --crops-dir (or Pillow missing); skipping size check")
    else:
        rng = np.random.default_rng(0)
        all_sides = _crop_sides(_sample(list(paths_test), args.size_sample, rng), crops_dir)
        print("\ncrop side in pixels (saved unresized, so smaller = smaller/farther animal):")
        print(f"  {target:<24} median {median(target_sides):6.0f}  (n={len(target_sides)})")
        if dominant:
            dom_pool = [paths_test[i] for i in range(len(y_test)) if y_test[i] == dominant]
            dom_sides = _crop_sides(_sample(dom_pool, args.size_sample, rng), crops_dir)
            if dom_sides:
                print(
                    f"  {dominant:<24} median {median(dom_sides):6.0f}  "
                    f"(n={len(dom_sides)}, sampled)"
                )
        print(f"  {'all test crops':<24} median {median(all_sides):6.0f}  (n={len(all_sides)})")

    # 4. Source: a handful of cameras/images, or spread across the survey?
    manifest = {row.path: row for row in read_manifest(crops_dir / "manifest.csv")}
    rows = [manifest[paths_test[i]] for i in idx if paths_test[i] in manifest]
    images = Counter(row.image_id for row in rows)
    cameras = Counter(row.location for row in rows)
    print(f"\nsource: {len(rows)} crops from {len(images)} images across {len(cameras)} cameras")
    print(f"top {args.top} source images (crops):")
    for image_id, count in images.most_common(args.top):
        print(f"  {count:>4}  {image_id}")
    print(f"top {args.top} cameras (crops):")
    for location, count in cameras.most_common(args.top):
        print(f"  {count:>4}  {location or '(none)'}")

    # Optional: copy the most confident misreads out so they can be looked at. The numbers
    # cannot tell a background-heavy bird from a genuinely deer-ish box; the pixels can.
    if args.dump_examples > 0:
        ranked = sorted(idx, key=lambda i: prediction.confidence[i], reverse=True)
        dump_dir = Path(args.dump_dir)
        dump_dir.mkdir(parents=True, exist_ok=True)
        copied = missing = 0
        for rank, i in enumerate(ranked[: args.dump_examples], 1):
            source = crops_dir / paths_test[i]
            if not source.exists():
                missing += 1
                continue
            pred, conf = slug(prediction.labels[i], default="x"), prediction.confidence[i]
            shutil.copy2(source, dump_dir / f"{rank:02d}_{pred}_{conf:.2f}_{source.name}")
            copied += 1
        print(f"\ndumped {copied} crops to {dump_dir}/ (rank_predicted_confidence in each name)")
        if missing:
            print(f"  {missing} crop files were missing under --crops-dir")


if __name__ == "__main__":
    main()
