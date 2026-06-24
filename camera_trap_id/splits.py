"""Location-disjoint train/test split.

Camera-trap images come in bursts from fixed locations, so a random split would
leak near-duplicate frames between train and test and inflate the metrics. This
splits by location: every image from a location goes entirely to train or entirely
to test. The split is deterministic given the seed, so it is fixed and reproducible.

Images without a location are assigned to train, since they cannot be held out
cleanly. The count of such images is reported so the decision is visible.

This treats each location id as one physical camera. If a dataset reuses or relabels
ids (for example the same site under SITE_2020 and SITE_2021), a single physical site
can land on both sides of the split and leak its background even though the ids differ;
scripts/report_locations.py flags id stems that span train and test so the assumption
is checkable.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from dataclasses import dataclass, field

from camera_trap_id.dataset import ImageEntry

# Trailing camera-id segments peeled to reach a physical site, named once because site_stem and
# location_year both use them: the -G/-T/-B modality suffix and the _YEAR segment. The year regex
# captures the year so location_year can read it back; site_stem just drops it (sub ignores the
# group).
_MODALITY_SUFFIX = re.compile(r"-[A-Za-z]+$")
_YEAR_SUFFIX = re.compile(r"_((?:19|20)\d\d)$")


def site_stem(location: str, merge_grid: bool = False, merge_cell: bool = False) -> str:
    """Collapse a camera id to its physical site, so co-located cameras share a stem.

    The Oregon Coast Range deployments pair a trail-facing and a ground-facing camera at
    one site, recorded as ...-T and ...-G; some other sites reuse an id across years
    (..._2019, ..._2020). A split that is disjoint by camera id can still put two cameras
    from one physical site on opposite sides and leak that site's background. Dropping a
    trailing modality suffix (-G/-T/-B) and a _YEAR segment groups them. report_locations.py
    flags the stems that span train and test; split_sweep.py --by-stem splits on them.

    The Andrews small-mammal grid is the one site family this leaves split: it puts several
    cameras at one dense monitoring point, named ..._02_02 and ..._02_02A/B/C, tens of meters
    apart in shared old-growth (checked against the frames). With merge_grid those collapse to
    their grid station; it is off by default and used only for the grid co-location sensitivity
    check, since the effect is a small share of test crops. It is scoped to the HJA_GRID prefix, so
    ESF's and DUNES's distinct lettered stations (each its own placarded tree) are untouched.

    Coast Range ids are COA_<cell>-<point> (COA_10121-1, -2, -3, -4): the default keeps each
    point a distinct site, which assumes the points within a numeric cell are spatially
    independent rather than camera stations sharing one sampling cell's landscape. That is
    unverified (no station coordinates ship). With merge_cell the points collapse to their cell
    (COA_10121-1 -> COA_10121) for a cell-level holdout, so whether the headline depends on that
    assumption can be measured. Off by default; scoped to the COA_ prefix.
    """
    stem = _MODALITY_SUFFIX.sub("", location)
    stem = _YEAR_SUFFIX.sub("", stem)
    if merge_grid:
        stem = re.sub(r"^(HJA_GRID_\d+_\d+)[A-Za-z]$", r"\1", stem)
    if merge_cell:
        stem = re.sub(r"^(COA_\d+)-\d+$", r"\1", stem)
    return stem


def held_out_sites(locations: list[str], fraction: float, seed: int) -> set[str]:
    """The unique locations on the held-out (test) side of a location-disjoint split.

    Same partition as regional.location_disjoint_split, returned as a set so the evals that
    filter rows by location (rather than re-deriving indices) land on the identical test
    split. Pass site stems instead of raw ids to make it a by-site split.
    """
    rng = random.Random(seed)
    unique = sorted(set(locations))
    rng.shuffle(unique)
    n_held = max(1, round(fraction * len(unique))) if unique else 0
    return set(unique[:n_held])


def location_year(location: str) -> str | None:
    """The four-digit year on a camera id, or None if it carries no year.

    The Andrews grid re-deploys the same cameras across seasons and records the year in the id,
    before the trailing modality suffix: HJA_GRID_02_02_2020-B. site_stem strips both the modality
    and the year; this mirrors its first step, dropping the -B/-G/-T modality, then reads the year
    off the end. Recovering it lets a held-out-year split measure temporal generalization.
    """
    stem = _MODALITY_SUFFIX.sub("", location)
    match = _YEAR_SUFFIX.search(stem)
    return match.group(1) if match else None


def year_held_out_splits(
    locations: list[str], prefix: str = "HJA_GRID"
) -> list[tuple[str, list[int], list[int]]]:
    """For each year present on ``prefix`` cameras, (year, train_idx, test_idx) holding out that
    year's ``prefix`` crops as test and everything else as train.

    This is a temporal split, deliberately NOT site-disjoint: the same grid cameras appear in
    train under their other years, so the same background sits on both sides. It measures whether
    the head holds up on a new season at cameras it has already seen, the complement of the
    site-disjoint headline, not transfer to a new site. Read a high number with that shared
    background in mind; the signal worth reading is whether it drops from year to year.
    """
    year_by_index = [location_year(loc) if loc.startswith(prefix) else None for loc in locations]
    splits: list[tuple[str, list[int], list[int]]] = []
    for held in sorted({y for y in year_by_index if y is not None}):
        test_idx = [i for i, y in enumerate(year_by_index) if y == held]
        held_set = set(test_idx)
        train_idx = [i for i in range(len(locations)) if i not in held_set]
        splits.append((held, train_idx, test_idx))
    return splits


@dataclass(frozen=True)
class Split:
    train_locations: list[str]
    test_locations: list[str]


def split_from_index(index: list[ImageEntry], test_fraction: float = 0.2, seed: int = 0) -> Split:
    # Same location-disjoint partition as held_out_sites (and regional.location_disjoint_split),
    # so the one shuffle-and-take rule lives in a single place.
    locations = [e.location for e in index if e.location is not None]
    test = held_out_sites(locations, test_fraction, seed)
    train = [loc for loc in sorted(set(locations)) if loc not in test]
    return Split(train_locations=train, test_locations=sorted(test))


def assign_images(index: list[ImageEntry], split: Split) -> dict[str, str]:
    test = set(split.test_locations)
    return {e.image_id: ("test" if e.location in test else "train") for e in index}


@dataclass
class SiteEmptyAudit:
    n_sites: int
    empty_only: int
    animal_only: int
    mixed: int  # sites holding both empty and animal frames (the within-camera case)
    mixed_sites: list[str] = field(default_factory=list)


def site_empty_audit(site_ids: list[str], is_empty: list[bool]) -> SiteEmptyAudit:
    """Per physical site, whether it holds empty frames, animal frames, or both.

    site_ids[i] is the site of frame i (a raw camera id, or a site_stem) and is_empty[i]
    whether that frame carries no animal. A site with both is where within-camera empty
    rejection would actually be tested; when mixed is zero, the dataset's empties sit at
    physically separate deployments from its animals, so the empty-vs-animal detection metric
    (results/detection.md) is a clean cross-site figure rather than a within-camera one.
    scripts/check_empty_split.py runs this on the dataset to check the claim.
    """
    has_empty: dict[str, bool] = defaultdict(bool)
    has_animal: dict[str, bool] = defaultdict(bool)
    for site, empty in zip(site_ids, is_empty, strict=True):
        if empty:
            has_empty[site] = True
        else:
            has_animal[site] = True
    empty_only = animal_only = mixed = 0
    mixed_sites: list[str] = []
    for site in set(has_empty) | set(has_animal):
        carries_empty, carries_animal = has_empty[site], has_animal[site]
        if carries_empty and carries_animal:
            mixed += 1
            mixed_sites.append(site)
        elif carries_empty:
            empty_only += 1
        else:
            animal_only += 1
    return SiteEmptyAudit(
        n_sites=empty_only + animal_only + mixed,
        empty_only=empty_only,
        animal_only=animal_only,
        mixed=mixed,
        mixed_sites=sorted(mixed_sites),
    )
