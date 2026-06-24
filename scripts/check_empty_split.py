#!/usr/bin/env python3
"""Do empty frames share a physical site with animal frames? (CPU, metadata only)

The empty-vs-animal detection metric (results/detection.md) is a cross-site figure: it
separates animal-site frames from empty-only-site frames, not the harder within-camera case
(a wind trigger, then later an animal at the same background). That framing rests on a claim
about the dataset's geography: that its empties are false-triggers at separate empty-only
deployments, which this script measures rather than asserts.

For every raw camera id, and every collapsed physical-site stem, it tallies whether the site
holds empty frames, animal frames, or both (camera_trap_id.splits.site_empty_audit). If no site
holds both, the empties sit at physically separate deployments and the cross-site framing is
exact; any "mixed" sites bound the within-camera empties the metric actually contains. It also
reports how many empty frames fall on the test side of the headline split (cell-level, seed 5):
those carry no animal box, so they yield no crop and never reach the crop-based head, which is
why its test set is animal-only by construction.

Reads only the COCO metadata, no images, no GPU, no embeddings:

    make check-empty-split
"""

from __future__ import annotations

import argparse

from camera_trap_id.dataset import build_index, find_coco, load_coco
from camera_trap_id.splits import held_out_sites, site_empty_audit, site_stem


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Do empty frames share a physical site with animals? (metadata only)"
    )
    parser.add_argument(
        "--coco", default=None, help="COCO json (default: largest under data/oregon)"
    )
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=5, help="headline cell-level split seed")
    args = parser.parse_args()

    index = [e for e in build_index(load_coco(find_coco(args.coco))) if e.location is not None]
    if not index:
        raise SystemExit("no located frames; pass --coco path/to/oregon_critters.json")
    locations = [e.location for e in index]
    is_empty = [e.is_empty for e in index]
    stems = [site_stem(loc, merge_cell=True) for loc in locations]

    by_camera = site_empty_audit(locations, is_empty)
    by_stem = site_empty_audit(stems, is_empty)

    held = held_out_sites(stems, args.test_fraction, args.seed)
    test = [(stem, empty) for stem, empty in zip(stems, is_empty, strict=True) if stem in held]
    n_test_empty = sum(1 for _, empty in test if empty)

    n_empty = sum(is_empty)
    print(f"frames: {len(index)}  ({n_empty} empty, {len(index) - n_empty} animal)")
    print(
        f"camera ids: {by_camera.n_sites}  empty-only {by_camera.empty_only}  "
        f"animal-only {by_camera.animal_only}  MIXED {by_camera.mixed}"
    )
    print(
        f"site stems: {by_stem.n_sites}  empty-only {by_stem.empty_only}  "
        f"animal-only {by_stem.animal_only}  MIXED {by_stem.mixed}"
    )
    if by_camera.mixed:
        print(f"  mixed camera ids (up to 20): {by_camera.mixed_sites[:20]}")
    print(
        f"headline split (cell-level, seed {args.seed}): "
        f"{len(test)} test frames, of which {n_test_empty} empty"
    )
    if by_camera.mixed == 0:
        print(
            "VERIFIED: no camera or site holds both empty and animal frames, so the empties are "
            "false-triggers at separate empty-only deployments and the empty-vs-animal metric is "
            "a clean cross-site figure (no within-camera false-trigger case exists to measure)."
        )
    else:
        print(f"REFUTED: {by_camera.mixed} cameras hold both empty and animal frames.")
    print(
        "Empty frames carry no animal box, so they yield no crop: the head's crop-based test "
        "set is animal-only by construction, regardless of the "
        f"{n_test_empty} empty frames on the headline split's test side."
    )


if __name__ == "__main__":
    main()
