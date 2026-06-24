#!/usr/bin/env python3
"""Stage example frames for sibling-stem station groups, to eyeball co-location.

The by-site split keeps stations that differ only by a trailing letter distinct: ESF_18807A vs
ESF_18807D, or HJA_GRID_02_02 vs ..._02A. Whether that is right (distinct stations, no leak) or
wrong (co-located cameras sharing a background) is the one thing the ids cannot settle but the
scenes can. This groups the sibling stems and, for each station, copies a few downscaled,
human-free example frames into an output folder organized by group, so the backgrounds can be
compared side by side. Frames from `*_Human` folders are skipped, and images are downscaled, so
the staged set is privacy-safe and small enough to commit. Reads the source COCO json for
file_name and location; the images must be on disk.

    python scripts/find_pair_images.py --area ESF --straddling-only
    python scripts/find_pair_images.py --list-only            # just print paths, copy nothing
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

from camera_trap_id.cli import add_split_params
from camera_trap_id.dataset import find_coco, load_coco
from camera_trap_id.splits import held_out_sites, site_stem


def _node_key(stem: str) -> str:
    """The group key for co-location review.

    COA points collapse to their cell (COA_10121-1 and COA_10121-2 share key COA_10121), so a
    cell's points can be checked for co-location. Otherwise a single trailing letter is
    stripped, so ESF_18807A and ESF_18807D share key ESF_18807 and HJA_GRID_02_02 and
    ..._02_02A share key HJA_GRID_02_02. Any other stem is its own key.
    """
    cell = re.match(r"^(COA_\d+)-\d+$", stem)
    if cell:
        return cell.group(1)
    return stem[:-1] if stem and stem[-1].isalpha() else stem


def _copy(file_names: list[str], images_dir: str, dest: Path, max_px: int) -> int:
    from PIL import Image

    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for file_name in file_names:
        src = Path(images_dir) / file_name
        if not src.exists():
            continue
        try:
            image = Image.open(src)
            image.thumbnail((max_px, max_px))
            out_name = Path(file_name).name.rsplit(".", 1)[0] + ".jpg"
            image.convert("RGB").save(dest / out_name, quality=85)
            n += 1
        except Exception:  # skip an image that will not open or save
            continue
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage example frames for sibling-stem groups.")
    parser.add_argument(
        "--coco", default=None, help="COCO json (default: largest data/oregon/*.json)"
    )
    parser.add_argument(
        "--images-dir", default="data/oregon/images", help="root of the image files"
    )
    parser.add_argument("--out", default="docs/site_review", help="where to stage review frames")
    parser.add_argument("--area", default=None, help="restrict to stems starting with this prefix")
    parser.add_argument("--per-stem", type=int, default=2, help="frames to stage per station")
    parser.add_argument("--max-px", type=int, default=800, help="downscale longest side to this")
    add_split_params(parser)
    parser.add_argument(
        "--straddling-only", action="store_true", help="only groups spanning the split"
    )
    parser.add_argument("--list-only", action="store_true", help="print paths, copy nothing")
    parser.add_argument("--max-groups", type=int, default=None, help="stop after this many groups")
    args = parser.parse_args()

    coco = load_coco(find_coco(args.coco))

    # stem -> non-human frame paths. Empties carry an _NA placeholder location, not a station, so
    # they are dropped; *_Human frames are skipped so no people end up in the staged set.
    stem_files: dict[str, list[str]] = defaultdict(list)
    for img in coco.get("images", []):
        file_name = img.get("file_name", "")
        if "human" in file_name.lower():
            continue
        loc = img.get("location")
        if loc is None:
            continue
        loc = str(loc)
        if not loc or loc.endswith("_NA"):
            continue
        stem = site_stem(loc)
        if args.area and not stem.startswith(args.area):
            continue
        stem_files[stem].append(file_name)

    all_stems = sorted(stem_files)
    held = held_out_sites(all_stems, args.test_fraction, args.seed)
    side = {s: ("test" if s in held else "train") for s in all_stems}

    groups: dict[str, list[str]] = defaultdict(list)
    for stem in all_stems:
        groups[_node_key(stem)].append(stem)
    review = {key: members for key, members in groups.items() if len(members) > 1}

    def straddles(members: list[str]) -> bool:
        return len({side[m] for m in members}) > 1

    out = Path(args.out)
    n_groups = 0
    copied = 0
    for key in sorted(review):
        members = sorted(review[key])
        if args.straddling_only and not straddles(members):
            continue
        if args.max_groups is not None and n_groups >= args.max_groups:
            break
        n_groups += 1
        flag = "   <-- straddles train/test" if straddles(members) else ""
        print(f"\n## {key}{flag}")
        for stem in members:
            files = stem_files[stem]
            print(f"  {stem} ({side[stem]}): {len(files)} non-human frames")
            for file_name in files[: args.per_stem]:
                print(f"    {file_name}")
            if not args.list_only:
                copied += _copy(
                    files[: args.per_stem], args.images_dir, out / key / stem, args.max_px
                )

    if args.list_only:
        print(f"\n{n_groups} sibling groups (list only, nothing copied)")
    else:
        print(f"\n{n_groups} sibling groups, {copied} frames staged under {out}")


if __name__ == "__main__":
    main()
