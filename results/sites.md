# Sites behind the split

Everything in the evaluation rests on how many physical sites are held out. The site-disjoint
split holds out whole physical sites, collapsing each location's co-located cameras (the
`-T`/`-G`/`-B` modalities) and any re-yeared ids to one stem (`camera_trap_id.splits.site_stem`).

| unit | count |
| --- | --- |
| camera ids (crops manifest) | 1,600 |
| physical-site stems | 921 |
| train sites (stems) | 737 |
| test sites (stems) | 184 |
| test crops | 17,059 |

These are the by-station split (whole stations held out, seed 0): the reference split behind the
figures, the fair SpeciesNet comparison (results/fair_comparison.md), and the detector-box check
(results/detector_boxes.md). The headline the README leads with (about 0.87 accuracy / 0.68
macro-F1) instead holds out whole Coast Range cells (seed 5) and scores 21,297 test crops; that
cell-level split is described under "The Coast Range cells, and the unit the CI clusters on" below.

These reproduce from the crops manifest with `make report-locations` (results/locations.md).
The 1,600 camera ids collapse to 921 physical-site stems; the site-disjoint split holds out
`round(20%) = 184` of them as the test sites, leaving 737 for train. Those 184 held-out sites
are what the headline CI's cluster bootstrap resamples, which is why the interval is
trustworthy rather than computed over a handful of clusters. The SpeciesNet per-image baseline
(results/metrics.md) scores 18,067 test frames on this same by-stem split; that is frames, not
the 17,059 ground-truth animal-box crops the head is scored on.

## Why the split is by site, not by camera

A split that is merely disjoint by camera id is not enough here: 221 of the 921 stems have
two of their cameras split across train and test under a by-camera split, so the same physical
scene sits on both sides. The by-site split removes those 221. report_locations.py lists every
spanning stem in results/locations.md; the move from the by-camera to the by-site split costs
about a point of typical accuracy (results/split_variance.md), which is that leak.

## What a camera id encodes

`scripts/inspect_camera_ids.py` reads the raw ids against the image folders, so the grammar is
checked against the data. Each id is `<area>_<station>-<modality>`, with a `_<year>` on the
Andrews grid: `ESF_18807A-B` is station `18807A` baited, `COA_10316-1-T` is Coast Range site
`10316-1` trail-facing. The modality is the trailing `-B`/`-G`/`-T` (bait, ground, trail), and
`site_stem` strips it, so a station's two or three co-located cameras fold into one site. That
is most of the collapsing: the 1,600 ids become 921 stems almost entirely by folding each
station's co-located modality cameras and the grid points' three years. The letter on the
station id (`18807A` versus `18807D`) is not a modality, so it is kept and those stay distinct.

## The under-merge check, resolved

Stripping the modality leaves one risk in the other direction: two stations that are really one
site but `site_stem` keeps distinct because they differ only by a trailing letter. report_locations.py
flags these sibling stems and reports how many straddle the by-site boundary, the only way an
under-merge can leak. It is not zero here: 38 sibling pairs, 17 of them straddling, in three
families. Each was checked against example frames staged by `scripts/find_pair_images.py`,
not assumed.

- **ESF (10 pairs) and DUNES (2): distinct stations, confirmed by eye.** Across several sampled
  units, every lettered station carries its own hand-lettered placard on its own tree, on its
  own camera: `18807A`, `18612B`, `18712C`, `DUNES-13A`, `DUNES-14B`, each a different scene with
  no shared landmark between siblings. They are separate stations spread across a survey unit,
  correctly kept distinct. (The Elliott set is the OSU Levi-lab biodiversity survey; the Dunes
  set follows a coastal marten protocol with stations 50 m or more apart.)
- **HJA_GRID (5 pairs): the dense Andrews grid, bounded.** Here the letters are several cameras
  at one small-mammal monitoring point (`02_02` and `02_02A/B/C`), tens of meters apart in shared
  old-growth. The frames show different trees, not one identical scene, but this is the closest
  family, so it is the one place a residual could sit. Instead of asserting it either way, the
  effect is measured: re-running the headline with these sub-positions merged into their station
  (`train_head.py --by-stem --merge-grid`) moves the seed-0 split from 0.892 accuracy / 0.712
  macro-F1 to 0.881 / 0.696, both inside the by-station bootstrap CI ([0.871, 0.911] and
  [0.675, 0.759]). The merge re-draws the split (test crops shift 17,059 to 17,916), so this is
  a within-CI bound rather than a clean isolation, but the conclusion holds: the headline does
  not depend on how the grid sub-positions are treated. The standard by-station split is kept,
  and the merge is available behind `--merge-grid` as the sensitivity check.

## The Coast Range cells, and the unit the CI clusters on

The under-merge check above rested on one assumption it did not test. COA ids are
`COA_<cell>-<point>` (`COA_10121-1`, `-2`, `-3`, `-4`), and the sibling check excluded trailing
digits, so the points within a numeric cell were treated as independent sites. COA dominates the
test set, so that assumption is load-bearing. `site_stem(..., merge_cell=True)` collapses the
points to their cell, and `train_head.py --by-stem --merge-cell` re-runs the headline holding out
whole cells, the cell-level spatial cross-validation.

It splits into two findings. The point estimate survives: across eight cell-level draws the median
is 0.867 accuracy and 0.677 macro-F1 (results/split_variance.md), just off the by-station median
of 0.871 / 0.695, so holding out whole cells does not move the number. The staged frames confirm
why: within a cell the points are different spots, sometimes different stand types, not one scene
(`docs/site_review_coa/`). But
the confidence interval was overstated. The 921 stems collapse to 356 cells, so the by-station
bootstrap was resampling four-to-five correlated points per cell as if independent. Clustering
the bootstrap by cell gives a CI of accuracy [0.839, 0.905], macro-F1 [0.623, 0.747]
(results/regional.md), against the [0.871, 0.911] / [0.675, 0.759] a by-station bootstrap reports.
The split-seed sweep, re-drawing which cells are held out, gives [0.83, 0.89] / [0.64, 0.72]
across draws (results/split_variance.md). So the
headline uses `--merge-cell`, making the cell the bootstrap unit for COA, and leads with the
cell-level median and that wider band; the Andrews grid stays by-station, since its sensitivity
above was within the CI.

The dataset ships no station coordinates, so stem identity cannot be validated against ground
truth; the placard frames (a few kept under `docs/site_review/`) and this sensitivity bound
stand in for that. For contrast, the dataset's own published split is by image, not by site:
`make check-official-split` finds 99.5% of its test animal images (13,424 of 13,497) sit at a
camera location that also carries training images, and about 85% of locations span more than one
of its train/val/test splits (results/official_split.md, regenerated by `make reproduce`). That
cis-location leak is of a different order than this residual.

Reproduce with `make report-locations`, `python scripts/inspect_camera_ids.py`, and
`make check-official-split`.
