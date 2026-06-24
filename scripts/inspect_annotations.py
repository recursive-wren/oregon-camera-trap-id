#!/usr/bin/env python3
"""Show the raw dataset annotations behind one species' crops.

diagnose_confusion.py works from the cached crops and embeddings; this reads the source
COCO metadata, so it answers a different question: not where the head sends a crop, but what
the dataset itself records for it. Given a species' crops (from the manifest), it looks each
one up in the COCO file by annotation id and reports the category as written, the
sequence_level_annotation flag (one sequence label propagated to every frame is the usual
cause of a whole burst sharing one wrong label), the box size against a reference class, and
the images and times the crops span. It prints a few records verbatim, so the ground truth is
visible rather than paraphrased.

Use it to confirm a suspected label error at the source: that the "other bird" crops the head
calls deer are recorded as "other bird" in the dataset, on deer-sized boxes, with the sequence
flag set. That distinguishes a dataset label error from anything the crop pipeline did, since
the label here comes straight off the annotation. CPU only; needs the COCO json and the
crops manifest:

    python scripts/inspect_annotations.py --metadata data/oregon/oregon_critters.json \
        --species "other bird"
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from camera_trap_id.dataset import category_names, load_coco
from camera_trap_id.embeddings import read_manifest
from camera_trap_id.metrics import median


def _mean_side(bbox: list[float]) -> float:
    """Mean of a COCO box's width and height, to match the crop-side metric in the diagnostic."""
    return (bbox[2] + bbox[3]) / 2


def _flag_counts(values: Iterable[object]) -> str:
    return ", ".join(f"{value}: {count}" for value, count in Counter(values).most_common())


def main() -> None:
    parser = argparse.ArgumentParser(description="Show the raw dataset annotations behind crops.")
    parser.add_argument("--metadata", required=True, help="COCO Camera Traps JSON")
    parser.add_argument("--crops-dir", default="outputs/crops")
    parser.add_argument("--species", default="other bird", help="crop category to inspect")
    parser.add_argument("--split", default="test", help="manifest split to inspect, or 'all'")
    parser.add_argument("--compare", default="black-tailed deer", help="class to size against")
    parser.add_argument("--show", type=int, default=8, help="records to print verbatim")
    args = parser.parse_args()

    manifest = read_manifest(Path(args.crops_dir) / "manifest.csv")
    targets = [
        row
        for row in manifest
        if row.category == args.species and (args.split == "all" or row.split == args.split)
    ]
    if not targets:
        raise SystemExit(
            f"no {args.species!r} crops in split {args.split!r}; check --species/--split"
        )

    coco = load_coco(args.metadata)
    cat_name = category_names(coco)
    anns_by_id = {str(ann.get("id")): ann for ann in coco.get("annotations", [])}
    imgs_by_id = {str(img["id"]): img for img in coco.get("images", [])}

    matched = []
    unmatched = 0
    for row in targets:
        ann = anns_by_id.get(row.ann_id)
        if ann is None:
            unmatched += 1
            continue
        matched.append((row, ann, imgs_by_id.get(str(ann["image_id"]), {})))

    tail = f" ({unmatched} unmatched)" if unmatched else ""
    print(
        f"{args.species}: {len(targets)} crops in split {args.split!r}, "
        f"matched {len(matched)} annotations in the COCO file{tail}"
    )

    # 1. Category as the dataset records it. If the source already says the species, the label
    #    is the dataset's, not something the crop pipeline introduced.
    recorded = Counter(cat_name.get(ann["category_id"], "?") for _, ann, _ in matched)
    print("\ncategory recorded in the dataset:")
    for name, count in recorded.most_common():
        print(f"  {count:>4}  {name}")

    # 2. The sequence flag, on the annotation and on the image (datasets put it on either).
    ann_flags = _flag_counts(ann.get("sequence_level_annotation") for _, ann, _ in matched)
    img_flags = _flag_counts(img.get("sequence_level_annotation") for _, _, img in matched)
    print("\nsequence_level_annotation flag:")
    print(f"  on the annotation: {ann_flags}")
    print(f"  on the image:      {img_flags}")

    # 3. Box size. A wrong label on a correct box means the box is the size of what is really
    #    there, so compare it against a reference class and the whole set.
    target_sides = [_mean_side(ann["bbox"]) for _, ann, _ in matched if ann.get("bbox")]
    compare_sides = [
        _mean_side(ann["bbox"])
        for ann in coco.get("annotations", [])
        if cat_name.get(ann["category_id"]) == args.compare and ann.get("bbox")
    ]
    all_sides = [_mean_side(ann["bbox"]) for ann in coco.get("annotations", []) if ann.get("bbox")]
    if target_sides:
        print("\nbox mean side in pixels (COCO boxes, source resolution):")
        print(f"  {args.species:<20} median {median(target_sides):7.0f}  (n={len(target_sides)})")
        if compare_sides:
            cmp_med = median(compare_sides)
            print(f"  {args.compare:<20} median {cmp_med:7.0f}  (n={len(compare_sides)})")
        print(f"  {'all annotations':<20} median {median(all_sides):7.0f}  (n={len(all_sides)})")

    # 4. Where and when. One camera and one burst is the propagated-label signature.
    cameras = Counter(str(img.get("location", "")) for _, _, img in matched)
    times = sorted(str(img.get("datetime", "")) for _, _, img in matched if img.get("datetime"))
    print(f"\ncameras: {len(cameras)} distinct; top:")
    for location, count in cameras.most_common(args.show):
        print(f"  {count:>4}  {location or '(none)'}")
    if times:
        print(f"datetime span: {times[0]}  to  {times[-1]}  ({len(times)} timestamped)")

    # 5. The raw records, so the ground truth is visible, not paraphrased.
    print(f"\nfirst {min(args.show, len(matched))} raw records:")
    for row, ann, img in matched[: args.show]:
        flag = ann.get("sequence_level_annotation")
        if flag is None:
            flag = img.get("sequence_level_annotation")
        bbox = ann.get("bbox")
        box = "[" + ", ".join(f"{v:.0f}" for v in bbox) + "]" if bbox else "(none)"
        category = cat_name.get(ann["category_id"], "?")
        print(f"  ann {row.ann_id}: category={category!r} seq_level={flag} bbox={box}")
        print(f"      image={img.get('file_name', '?')}  time={img.get('datetime', '?')}")


if __name__ == "__main__":
    main()
