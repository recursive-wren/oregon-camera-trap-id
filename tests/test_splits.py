"""Tests for the location-disjoint split."""

from dataclasses import replace
from pathlib import Path

from camera_trap_id.dataset import build_index, load_coco
from camera_trap_id.splits import (
    assign_images,
    held_out_sites,
    location_year,
    site_empty_audit,
    site_stem,
    split_from_index,
    year_held_out_splits,
)

FIXTURE = Path(__file__).parent / "fixtures" / "coco_sample.json"


def _index():
    return build_index(load_coco(FIXTURE))


def test_locations_are_disjoint_and_cover_all():
    split = split_from_index(_index())
    assert set(split.train_locations).isdisjoint(split.test_locations)
    assert set(split.train_locations) | set(split.test_locations) == {"L1", "L2", "L3"}
    assert len(split.test_locations) == 1


def test_images_from_a_location_share_a_side():
    index = _index()
    assignment = assign_images(index, split_from_index(index))
    by_location: dict[str, set[str]] = {}
    for entry in index:
        by_location.setdefault(entry.location, set()).add(assignment[entry.image_id])
    for sides in by_location.values():
        assert len(sides) == 1


def test_site_stem_collapses_paired_and_reyeared_cameras():
    # The two Coast Range modalities at one site, and the same grid point across years,
    # share a stem; distinct sites stay distinct.
    assert site_stem("COA_10022-3-G") == site_stem("COA_10022-3-T") == "COA_10022-3"
    assert (
        site_stem("HJA_GRID_02_02A_2019-B")
        == site_stem("HJA_GRID_02_02A_2021-B")
        == "HJA_GRID_02_02A"
    )
    assert site_stem("COA_10022-3-G") != site_stem("COA_10022-4-G")


def test_site_stem_pins_the_oregon_taxonomy_and_its_limits():
    # Pin every id family the Oregon Critters manifest actually uses (results/locations.md), so
    # a new id format cannot silently degrade the by-site split back to by-camera. Co-located
    # cameras must collapse to one stem:
    assert (
        site_stem("ESF_19005F-B") == site_stem("ESF_19005F-G") == site_stem("ESF_19005F-T")
    ) and site_stem("ESF_19005F-T") == "ESF_19005F"
    assert (
        site_stem("HJA_GRID_08_08B_2019-B") == site_stem("HJA_GRID_08_08B_2021-B")
    ) and site_stem("HJA_GRID_08_08B_2021-B") == "HJA_GRID_08_08B"
    assert site_stem("DUNES_DUNE5B-B") == "DUNES_DUNE5B"
    assert site_stem("ORSNAP_ORSNAP01-T") == "ORSNAP_ORSNAP01"
    assert site_stem("HJA_HOBO-335-B") == "HJA_HOBO-335"  # only -B is letters; -335 is kept
    # Distinct grid points stay distinct (08B vs 08):
    assert site_stem("HJA_GRID_08_08B_2019-B") != site_stem("HJA_GRID_08_08_2019-B")
    # Two documented limitations, pinned so a regression is visible. It over-strips any trailing
    # -<letters>, not only modality suffixes:
    assert site_stem("CASCADE-NORTH") == "CASCADE"
    # and a year-LAST id keeps its modality (the strip is order-sensitive). The Oregon ids are
    # year-first (..._2019-B), so this never arises here, but it would not collapse a pair:
    assert site_stem("SITE-T_2019") == "SITE-T"


def test_site_stem_merge_grid_collapses_the_andrews_grid_subpositions():
    # The dense Andrews grid puts several cameras at one point (..._02_02 and ..._02_02A/B/C),
    # tens of meters apart in shared old-growth. merge_grid holds them out together; it is off by
    # default. Scoped to HJA_GRID, so ESF's and DUNES's distinct placarded stations stay split.
    assert site_stem("HJA_GRID_02_02A_2020-B", merge_grid=True) == "HJA_GRID_02_02"
    assert site_stem("HJA_GRID_02_02_2021-B", merge_grid=True) == "HJA_GRID_02_02"
    assert site_stem("HJA_GRID_08_08B_2019-B", merge_grid=True) == "HJA_GRID_08_08"
    # default leaves the sub-positions distinct, so the headline split is unchanged:
    assert site_stem("HJA_GRID_02_02A_2020-B") == "HJA_GRID_02_02A"
    # ESF and DUNES lettered ids are distinct stations, not merged:
    assert site_stem("ESF_18807A-B", merge_grid=True) == "ESF_18807A"
    assert site_stem("ESF_18807D-T", merge_grid=True) == "ESF_18807D"
    assert site_stem("DUNES_DUNE5B-B", merge_grid=True) == "DUNES_DUNE5B"


def test_site_stem_merge_cell_collapses_coast_range_points_to_their_cell():
    # COA ids are COA_<cell>-<point> (COA_10121-1..-4). The default keeps each point a distinct
    # site; merge_cell collapses the points to their cell for a cell-level holdout, so whether the
    # points within a numeric cell are spatially independent can be measured. Off by default.
    assert site_stem("COA_10121-1-T", merge_cell=True) == "COA_10121"
    assert site_stem("COA_10121-2-G", merge_cell=True) == "COA_10121"
    assert site_stem("COA_23343-5-T", merge_cell=True) == "COA_23343"
    # default keeps the point distinct, so the headline split is unchanged:
    assert site_stem("COA_10121-1-T") == "COA_10121-1"
    # scoped to COA: the HOBO logger's -335 is part of the id, not a cell point, and is kept;
    # the Andrews grid and ESF stations are untouched too:
    assert site_stem("HJA_HOBO-335-B", merge_cell=True) == "HJA_HOBO-335"
    assert site_stem("HJA_GRID_02_02A_2020-B", merge_cell=True) == "HJA_GRID_02_02A"
    assert site_stem("ESF_18807A-B", merge_cell=True) == "ESF_18807A"


def test_location_year_reads_the_year_behind_the_modality_suffix():
    # The real manifest ids carry the year before the -B/-G/-T modality (HJA_GRID_02_02_2020-B),
    # so the year is not at the end of the string; the modality is stripped first, like site_stem.
    assert location_year("HJA_GRID_02_02_2020-B") == "2020"
    assert location_year("HJA_GRID_02_02A_2021-T") == "2021"
    assert location_year("HJA_GRID_02_02_2019") == "2019"  # also works with no modality
    # No year to read on the Coast Range or Elliott ids (modality stripped, nothing left).
    assert location_year("COA_10121-1-T") is None
    assert location_year("ESF_18807A-B") is None


def test_year_held_out_splits_holds_out_one_grid_year_at_a_time():
    locations = [
        "HJA_GRID_01_01_2019-B",  # 0
        "HJA_GRID_01_01_2020-B",  # 1
        "HJA_GRID_02_02_2019-T",  # 2
        "COA_10121-1-T",  # 3, non-grid, no year
        "ESF_18807A-B",  # 4, non-grid
    ]
    splits = {year: (train, test) for year, train, test in year_held_out_splits(locations)}
    assert set(splits) == {"2019", "2020"}
    # Holding out 2019 tests only the two 2019 grid crops; everything else, including the other
    # grid year, trains.
    train_2019, test_2019 = splits["2019"]
    assert test_2019 == [0, 2]
    assert train_2019 == [1, 3, 4]
    # The non-grid ids (no year, wrong prefix) are never held out as test.
    assert all(3 not in test and 4 not in test for _train, test in splits.values())


def test_held_out_sites_is_a_deterministic_fraction_of_the_unique_locations():
    locations = ["A", "A", "B", "C", "C", "D", "E", "F"]  # six unique
    held = held_out_sites(locations, 0.5, seed=0)
    assert len(held) == 3  # 50% of six, held out whole
    assert held.issubset(set(locations))
    assert held_out_sites(locations, 0.5, seed=0) == held  # deterministic


def test_split_is_deterministic_and_seed_dependent():
    index = _index()
    # Pin the actual partition so a change in shuffle handling is caught, not just
    # that the function returns the same thing twice.
    assert split_from_index(index, seed=0).test_locations == ["L1"]
    assert split_from_index(index, seed=1).test_locations == ["L2"]
    assert split_from_index(index, seed=0) == split_from_index(index, seed=0)


def test_location_less_images_go_to_train():
    index = _index()
    # An image with no location cannot be held out cleanly, so it must land in train.
    orphan = replace(index[0], image_id="orphan", location=None)
    augmented = index + [orphan]
    split = split_from_index(augmented)
    assert assign_images(augmented, split)["orphan"] == "train"


def test_site_empty_audit_flags_mixed_sites():
    # A holds an empty and an animal frame (mixed); B is empty-only; C and D are animal-only.
    sites = ["A", "A", "B", "C", "D"]
    empty = [True, False, True, False, False]
    audit = site_empty_audit(sites, empty)
    assert audit.mixed == 1 and audit.mixed_sites == ["A"]
    assert audit.empty_only == 1  # B
    assert audit.animal_only == 2  # C, D
    assert audit.n_sites == 4


def test_site_empty_audit_all_disjoint_has_no_mixed():
    # The dataset's claimed structure: empty-only sites disjoint from animal-only sites.
    sites = ["E1", "E1", "A1", "A2"]
    empty = [True, True, False, False]
    audit = site_empty_audit(sites, empty)
    assert audit.mixed == 0 and audit.mixed_sites == []
    assert audit.empty_only == 1 and audit.animal_only == 2
