#!/usr/bin/env python3
"""Check whether the dataset's official train/val/test split is site-disjoint.

The Oregon Critters metadata carries an official split on each image. Before adopting it as
the regional head's split, it has to be clean: every physical site, including both paired
cameras (the -G/-T trail/ground modalities), must fall on one side, or it leaks the same way
a by-camera split would. This reads the metadata and reports whether any location, or any
site stem, spans more than one official split, the share of test images (and of the test
animal images the head is scored on) that sit at a training location, the per-split site and
crop counts, and a verdict. CPU only; needs the
COCO json (and the crops manifest, to count crops per split):

    python scripts/check_official_split.py --metadata data/oregon/oregon_critters.json
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from camera_trap_id.dataset import load_coco
from camera_trap_id.embeddings import read_manifest
from camera_trap_id.report import write_report
from camera_trap_id.splits import site_stem


def _spanning(groups: dict[str, set[str]]) -> list[str]:
    """Keys whose images fall in more than one official split."""
    return sorted(key for key, splits in groups.items() if len(splits) > 1)


def _pct(part: int, whole: int) -> str:
    return f"{part / whole:.1%}" if whole else "n/a"


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the official split is site-disjoint.")
    parser.add_argument("--metadata", required=True, help="COCO Camera Traps JSON")
    parser.add_argument("--crops-dir", default="outputs/crops")
    parser.add_argument("--show", type=int, default=10, help="spanning examples to print")
    parser.add_argument(
        "--out-md",
        default="results/official_split.md",
        help="write the drift-checked summary here ('' to skip and only print)",
    )
    args = parser.parse_args()

    coco = load_coco(args.metadata)

    # Image ids carrying an animal (category not empty/human), so the leakage share can also be
    # reported over the species-eval population. The _NA placeholder locations are all empties,
    # so the animal-image share is free of that placeholder.
    non_animal = {0, 42}  # empty, human
    animal_images = {
        str(a["image_id"])
        for a in coco.get("annotations", [])
        if a.get("category_id") not in non_animal
    }

    split_of: dict[str, str] = {}
    by_location: dict[str, set[str]] = defaultdict(set)
    by_stem: dict[str, set[str]] = defaultdict(set)
    split_counts: Counter[str] = Counter()
    test_locations: list[tuple[str, bool]] = []  # (location, is_animal) for each test image
    n_no_split = n_no_location = 0
    for img in coco.get("images", []):
        raw = img.get("split")
        if raw is None:
            n_no_split += 1
            continue
        split = str(raw)
        split_of[str(img["id"])] = split
        split_counts[split] += 1
        # Record every test image's (location, is-animal), including a missing location, so the
        # contamination share below is over all test images, not only the located ones.
        if split == "test":
            test_locations.append((str(img.get("location")), str(img["id"]) in animal_images))
        location = img.get("location")
        if location is None:
            n_no_location += 1
            continue
        by_location[str(location)].add(split)
        by_stem[site_stem(str(location))].add(split)

    print(f"images with an official split: {sum(split_counts.values())}")
    for name, count in split_counts.most_common():
        print(f"  {name}: {count}")
    if n_no_split:
        print(f"images with no split field: {n_no_split}")
    if n_no_location:
        print(f"images with a split but no location: {n_no_location}")

    loc_span = _spanning(by_location)
    stem_span = _spanning(by_stem)
    print(f"\nlocations spanning >1 official split: {len(loc_span)} of {len(by_location)}")
    print(f"site stems spanning >1 official split: {len(stem_span)} of {len(by_stem)}")

    # Image-level test contamination: the share of official TEST images whose location also
    # carries TRAIN images. This is the consequence of the spanning above and the number that
    # says how leaked the official test metric is, since a by-image split's test set is almost
    # entirely co-located with train. Reported over all test images and over just the test animal
    # images the head is scored on (the placeholder _NA locations are all empties, so the animal
    # share cannot be inflated by them).
    train_locations = {loc for loc, splits in by_location.items() if "train" in splits}
    n_test = len(test_locations)
    at_train = sum(loc in train_locations for loc, _ in test_locations)
    n_animal = sum(animal for _, animal in test_locations)
    at_train_animal = sum(animal and loc in train_locations for loc, animal in test_locations)
    if n_test:
        print(
            f"test images at a location also in train: {at_train} of {n_test} "
            f"({at_train / n_test:.1%})"
        )
    if n_animal:
        print(
            f"  test animal images (species-eval population): {at_train_animal} of {n_animal} "
            f"({at_train_animal / n_animal:.1%})"
        )
    for stem in stem_span[: args.show]:
        print(f"  {stem}: {sorted(by_stem[stem])}")

    clean = not stem_span
    if clean:
        per_split = Counter(next(iter(splits)) for splits in by_stem.values())
        print("physical sites per official split:")
        for name, count in per_split.most_common():
            print(f"  {name}: {count}")

    manifest_path = Path(args.crops_dir) / "manifest.csv"
    if manifest_path.exists():
        rows = read_manifest(manifest_path)
        crop_split = Counter(split_of.get(row.image_id, "?") for row in rows)
        print("\ncrops per official split (from the manifest):")
        for name, count in crop_split.most_common():
            print(f"  {name}: {count}")

    verdict = "SITE-DISJOINT (clean, safe to adopt)" if clean else "NOT site-disjoint"
    print(f"\nverdict: the official split is {verdict}")

    if args.out_md:
        md = _markdown(
            metadata=args.metadata,
            n_with_split=sum(split_counts.values()),
            n_loc_span=len(loc_span),
            n_locations=len(by_location),
            n_stem_span=len(stem_span),
            n_stems=len(by_stem),
            at_train=at_train,
            n_test=n_test,
            at_train_animal=at_train_animal,
            n_animal=n_animal,
            clean=clean,
        )
        write_report(args.out_md, md)
        print(f"wrote {args.out_md}")


def _markdown(
    *,
    metadata: str,
    n_with_split: int,
    n_loc_span: int,
    n_locations: int,
    n_stem_span: int,
    n_stems: int,
    at_train: int,
    n_test: int,
    at_train_animal: int,
    n_animal: int,
    clean: bool,
) -> str:
    """The drift-checked summary: only the deterministic, dataset-derived numbers the README and
    results/sites.md cite, so `make reproduce` regenerates and diffs it."""
    verdict = "site-disjoint" if clean else "NOT site-disjoint"
    lines = [
        "# Is the dataset's official split site-disjoint?",
        "",
        "The Oregon Critters metadata carries an official train/val/test split on each image. To",
        "be usable for the regional head it would have to be site-disjoint: every physical site,",
        "both paired `-G`/`-T` cameras together, on one side. It is not, which is why the head",
        "uses its own by-site split (results/sites.md) instead. Reproduced by `make reproduce`;",
        "rerun standalone with `make check-official-split` (CPU, metadata only).",
        "",
        f"_Generated by `scripts/check_official_split.py` from `{metadata}`._",
        "",
        "| measure | value |",
        "| --- | --- |",
        f"| images with an official split | {n_with_split} |",
        f"| locations spanning >1 official split | {n_loc_span} of {n_locations} "
        f"({_pct(n_loc_span, n_locations)}) |",
        f"| site stems spanning >1 official split | {n_stem_span} of {n_stems} |",
        f"| test images at a location also in train | {at_train} of {n_test} "
        f"({_pct(at_train, n_test)}) |",
        f"| test animal images (species-eval) at a train location | {at_train_animal} of "
        f"{n_animal} ({_pct(at_train_animal, n_animal)}) |",
        "",
        f"Verdict: the official split is **{verdict}**. Almost every test image sits at a camera",
        "that also carries training images, so the official test metric is a cis-location number;",
        "the head's by-site split removes that leak.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
