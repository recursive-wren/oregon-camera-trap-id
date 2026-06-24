#!/usr/bin/env python3
"""Inspect raw camera location ids by image folder, to see what the split actually merges.

The Oregon set files each study area's cameras under folders that name the camera type or
sub-array: ESF_BAIT, ESF_GROUND, ESF_TRAIL for the Elliott; HJA_GRID, HJA_MARIE for the Andrews.
A location id may or may not carry that modality, so whether the by-site split's `site_stem`
folds a station's co-located cameras into one stem, and what a trailing letter on the id means,
has to be read off the real ids rather than assumed.

This reads the source COCO json (where `file_name` gives the folder and `location` gives the
camera id, neither of which survives into the crops manifest) and prints, per folder: sample
(path, id, stem) rows, which ids appear in more than one folder, and which `site_stem` stems
pull ids from more than one folder. A location seen in several modality folders means the
modality is not in the id, so co-located cameras already share one site; a stem that pulls
distinct ids from several folders means `site_stem` is folding co-located cameras together.
CPU only:

    python scripts/inspect_camera_ids.py
    python scripts/inspect_camera_ids.py --area ESF --samples 20
    python scripts/inspect_camera_ids.py --id-contains 18807
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from camera_trap_id.dataset import find_coco, load_coco
from camera_trap_id.splits import site_stem


def _folder(file_name: str, depth: int, area: str | None) -> str:
    """The grouping folder for an image path.

    With --area, use the first path component that starts with the prefix (so a leading
    images/ wrapper does not hide ESF_BAIT). Otherwise join the first `depth` components.
    """
    parts = Path(file_name).parts
    if area:
        for part in parts:
            if part.startswith(area):
                return part
    return "/".join(parts[:depth]) if parts else ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect raw camera ids by image folder.")
    parser.add_argument(
        "--coco", default=None, help="COCO json (default: largest data/oregon/*.json)"
    )
    parser.add_argument(
        "--area", default=None, help="only folders starting with this prefix, e.g. ESF"
    )
    parser.add_argument("--depth", type=int, default=1, help="path components that make a folder")
    parser.add_argument("--samples", type=int, default=12, help="rows to print per folder/section")
    parser.add_argument(
        "--id-contains", default=None, help="dump every id containing this substring"
    )
    args = parser.parse_args()

    coco_path = find_coco(args.coco)
    images = load_coco(coco_path).get("images", [])

    loc_folders: dict[str, set[str]] = defaultdict(set)  # id -> folders it appears in
    folder_locs: dict[str, set[str]] = defaultdict(set)  # folder -> ids in it
    folder_imgs: Counter[str] = Counter()
    sample_rows: dict[str, list[tuple[str, str]]] = defaultdict(list)  # folder -> (path, id)
    probe: list[tuple[str, str]] = []  # (folder, id) for --id-contains

    for img in images:
        file_name = img.get("file_name", "")
        folder = _folder(file_name, args.depth, args.area)
        if args.area and not folder.startswith(args.area):
            continue
        raw = img.get("location")
        loc = "" if raw is None else str(raw)
        folder_imgs[folder] += 1
        if loc:
            loc_folders[loc].add(folder)
            folder_locs[folder].add(loc)
        if len(sample_rows[folder]) < args.samples:
            sample_rows[folder].append((file_name, loc))
        if args.id_contains and args.id_contains in loc:
            probe.append((folder, loc))

    print("# Camera ids by image folder\n")
    print(f"source:  {coco_path}")
    print(f"folders: {len(folder_imgs)}   images: {sum(folder_imgs.values())}\n")

    # A: per-folder counts.
    print("## Folders: images and distinct location ids\n")
    print(f"  {'folder':28} {'images':>9} {'locations':>10}")
    for folder in sorted(folder_imgs):
        print(f"  {folder:28} {folder_imgs[folder]:>9} {len(folder_locs[folder]):>10}")
    print()

    # B: the rawest view, sample (path, id, stem) per folder, so the id <-> folder relation and
    # what site_stem strips are both visible without guessing the format.
    print("## Sample file path -> location id -> site_stem\n")
    for folder in sorted(sample_rows):
        print(f"### {folder}")
        for file_name, loc in sample_rows[folder]:
            print(f"  {file_name}")
            print(f"      location={loc!r}  stem={site_stem(loc)!r}")
        print()

    # C: an id in more than one folder means the camera-type folder is not encoded in the id, so
    # a station's co-located cameras share one id and the split already treats them as one site.
    multi = {loc: fs for loc, fs in loc_folders.items() if len(fs) > 1}
    print("## Location ids that appear in more than one folder\n")
    print(
        f"  {len(multi)} of {len(loc_folders)} ids appear in >1 folder. Many means the modality "
        "is not in the id (co-located cameras share one site); few or none means it is.\n"
    )
    for loc, fs in sorted(multi.items())[: args.samples]:
        print(f"  {loc:24} in {sorted(fs)}")
    print()

    # D: how site_stem folds ids. A stem that holds several distinct ids is a merge; the folders
    # those ids come from say whether the merge is co-located modalities (good) or maybe distinct
    # stations (an over-merge to check). The id-count-per-stem distribution frames it.
    stem_locs: dict[str, set[str]] = defaultdict(set)
    stem_folders: dict[str, set[str]] = defaultdict(set)
    for loc, fs in loc_folders.items():
        stem = site_stem(loc)
        stem_locs[stem].add(loc)
        stem_folders[stem] |= fs
    sizes = Counter(len(v) for v in stem_locs.values())
    print("## site_stem: distinct ids per stem\n")
    print(f"  {len(stem_locs)} stems from {len(loc_folders)} ids.")
    print("  ids per stem -> stems: " + ", ".join(f"{k}:{sizes[k]}" for k in sorted(sizes)) + "\n")
    merges = sorted(
        ((s, stem_locs[s], stem_folders[s]) for s in stem_locs if len(stem_locs[s]) > 1),
        key=lambda t: len(t[1]),
        reverse=True,
    )
    shown = min(args.samples, len(merges))
    print(f"  {len(merges)} stems merge >1 distinct id; {shown} largest:\n")
    for stem, locs, folders in merges[: args.samples]:
        print(f"  {stem:24} <- {sorted(locs)}  folders={sorted(folders)}")
    print()

    # Optional targeted probe: every id containing a substring (e.g. a site number), across all
    # folders, to see directly whether one station spans the camera-type folders.
    if args.id_contains:
        seen = sorted(set(probe))
        print(f"## Ids containing {args.id_contains!r} ({len(seen)} folder/id pairs)\n")
        for folder, loc in seen:
            print(f"  {folder:24} {loc:24} stem={site_stem(loc)!r}")
        print()


if __name__ == "__main__":
    main()
