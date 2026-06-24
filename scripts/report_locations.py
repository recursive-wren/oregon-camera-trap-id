#!/usr/bin/env python3
"""Report the camera-location counts behind the split, and demonstrate the site_stem regex.

The site-bootstrap CI resamples whole test cameras, and the by-site leakage guarantee rests on
`site_stem` actually collapsing each physical site's raw camera ids to one stem. Both deserve
to be shown, not asserted, so this prints (and optionally writes): the location counts (total,
train, test, per-camera crop spread), the distribution of raw ids per stem with the biggest
merges spelled out (so an over-merge from the regex's trailing `-<letters>` strip is visible),
and any stem that spans train and test (a background leak the location-disjoint split would
miss). CPU only, from the crops manifest:

    make report-locations
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from camera_trap_id.cli import add_split_params
from camera_trap_id.embeddings import read_manifest
from camera_trap_id.report import write_report
from camera_trap_id.splits import held_out_sites, site_stem


def _span(counts: list[int]) -> str:
    ordered = sorted(counts)
    if not ordered:
        return "none"
    return f"min {ordered[0]}, median {ordered[len(ordered) // 2]}, max {ordered[-1]}"


def _sibling_stems(stems: list[str]) -> list[tuple[str, str]]:
    """Stem pairs differing only by a trailing letter, candidates for one physical site.

    site_stem strips a trailing -<letters> modality and a _YEAR, but not a bare trailing letter,
    so ESF_18612A and ESF_18612B (or HJA_GRID_02_02 and ..._02A) stay distinct even if they are
    the same station. This pairs stems that differ in their last letter, or where one is the
    other plus a trailing letter, so the under-merge direction has somewhere to be checked. A
    trailing digit (the COA array positions -3, -4) is left out, since those are distinct sites.
    """
    stem_set = set(stems)
    pairs: set[tuple[str, str]] = set()
    by_prefix: dict[str, list[str]] = defaultdict(list)
    for stem in stems:
        if stem and stem[-1].isalpha():
            by_prefix[stem[:-1]].append(stem)
    for group in by_prefix.values():
        for i, first in enumerate(group):
            for second in group[i + 1 :]:
                pairs.add((first, second))
    for stem in stems:
        if stem and stem[-1].isalpha() and stem[:-1] in stem_set:
            lo, hi = sorted((stem, stem[:-1]))
            pairs.add((lo, hi))
    return sorted(pairs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Report camera-location counts behind the split.")
    parser.add_argument("--crops-dir", default="outputs/crops")
    parser.add_argument("--out", default=None, help="also write the report to this markdown file")
    parser.add_argument("--top", type=int, default=12, help="biggest merges to list")
    add_split_params(parser)
    args = parser.parse_args()

    rows = read_manifest(Path(args.crops_dir) / "manifest.csv")
    train_locs = {r.location for r in rows if r.split == "train" and r.location}
    test_locs = {r.location for r in rows if r.split == "test" and r.location}
    all_locs = train_locs | test_locs

    lines: list[str] = ["# Camera locations behind the split", ""]
    lines.append(
        f"Locations (raw camera ids): {len(all_locs)} total, "
        f"{len(train_locs)} train, {len(test_locs)} test."
    )
    if all_locs:
        lines.append(f"Test fraction by camera: {len(test_locs) / len(all_locs):.2f}.")
    test_counts = Counter(r.location for r in rows if r.split == "test" and r.location)
    train_counts = Counter(r.location for r in rows if r.split == "train" and r.location)
    lines.append(f"Test crops per camera: {_span(list(test_counts.values()))}.")
    lines.append(f"Train crops per camera: {_span(list(train_counts.values()))}.")
    no_loc = sum(1 for r in rows if not r.location)
    if no_loc:
        lines.append(f"Crops with no location (assigned to train): {no_loc}.")

    # How many raw camera ids collapse into each stem. A healthy distribution is mostly 1s and
    # 2s (a lone camera, or a paired -G/-T site); a stem absorbing many ids is where the regex
    # might be over-merging genuinely distinct stations, so the biggest are listed to eyeball.
    stem_to_locs: dict[str, set[str]] = defaultdict(set)
    for loc in all_locs:
        stem_to_locs[site_stem(loc)].add(loc)
    sizes = Counter(len(v) for v in stem_to_locs.values())
    lines += ["", "## Raw camera ids per physical-site stem", ""]
    lines.append(
        f"{len(stem_to_locs)} stems from {len(all_locs)} raw ids. Distribution of ids per stem:"
    )
    lines.append("")
    lines += ["| ids per stem | stems |", "| --- | --- |"]
    for size in sorted(sizes):
        lines.append(f"| {size} | {sizes[size]} |")
    # Order by merge count descending, breaking ties by stem name so the listing is
    # deterministic: stem_to_locs is keyed off a set (all_locs), whose iteration order is
    # hash-randomized across runs, and many stems tie at 2-3 ids, so an unbroken sort would
    # pick different ties each run and make `make reproduce` flag a spurious diff.
    biggest = sorted(stem_to_locs.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    over_one = [kv for kv in biggest if len(kv[1]) > 1]
    lines += [
        "",
        f"The {min(args.top, len(over_one))} stems merging the most raw ids "
        "(check these are one physical site, not the regex over-stripping a suffix):",
    ]
    lines.append("")
    for stem, locs in biggest[: args.top]:
        if len(locs) > 1:
            lines.append(f"- `{stem}`  <-  {', '.join(sorted(locs))}")

    # The manifest's split column is by camera id, so a stem can span it (the same physical site
    # on both sides). That is the leak the by-site split is built to remove, shown here on the
    # rejected by-camera split for motivation; the headline never uses this split.
    train_stems = {site_stem(loc) for loc in train_locs}
    test_stems = {site_stem(loc) for loc in test_locs}
    shared = sorted(train_stems & test_stems)
    lines += ["", "## By-camera split: stems that span train and test (the rejected split)", ""]
    lines.append(
        f"Under the manifest's by-camera split, {len(shared)} stems have cameras on both sides. "
        "This is the same-site leak the by-site split removes; the headline holds out whole "
        "stems, so by construction none span it. Shown to motivate the by-site split, not as the "
        "headline."
    )
    for stem in shared:
        in_train = sorted(loc for loc in train_locs if site_stem(loc) == stem)
        in_test = sorted(loc for loc in test_locs if site_stem(loc) == stem)
        lines.append(f"- `{stem}`: train={in_train} test={in_test}")

    # The under-merge check. The by-site split is disjoint by stem by construction, so the open
    # risk is the other direction: two stems that are really one physical site but site_stem left
    # distinct (a trailing letter it does not strip). Flag those sibling pairs and report any
    # that straddle the by-site train/test boundary, the only way an under-merge could leak.
    all_stems = sorted(stem_to_locs)
    held = held_out_sites(all_stems, args.test_fraction, args.seed)
    side = {stem: "test" if stem in held else "train" for stem in all_stems}
    siblings = _sibling_stems(all_stems)
    straddling = [(a, b) for a, b in siblings if side[a] != side[b]]
    lines += ["", "## Under-merge check: sibling stems across the by-site split", ""]
    lines.append(
        f"By-site split (seed {args.seed}, {args.test_fraction:g} test): "
        f"{len(all_stems) - len(held)} train stems, {len(held)} test stems. "
        f"{len(siblings)} sibling-stem pairs (stems differing only by a trailing letter, "
        "candidates for one physical site the regex left distinct); "
        f"{len(straddling)} of them straddle train and test. A zero means no under-merge can "
        "leak across this split; a non-empty list is the set to check against station identity."
    )
    for a, b in straddling:
        lines.append(f"- `{a}` ({side[a]}) / `{b}` ({side[b]})")

    lines += ["", "## Test cameras (crops each)", ""]
    for location, count in test_counts.most_common():
        lines.append(f"- {count:>6}  {location}")

    report = "\n".join(lines) + "\n"
    if args.out:
        write_report(args.out, report)
        print(
            f"locations: {len(all_locs)} ({len(train_locs)} train, {len(test_locs)} test); "
            f"{len(stem_to_locs)} site stems; {len(shared)} span the by-camera split; "
            f"{len(straddling)} sibling pairs straddle the by-site split"
        )
        print(f"wrote {args.out}")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
