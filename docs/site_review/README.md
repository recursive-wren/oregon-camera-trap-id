# Site-review frames

A small curated set of camera-trap frames kept as evidence for the by-site split's
under-merge check (see `results/sites.md`). The full set for every sibling group can be
regenerated with `python scripts/find_pair_images.py`; these frames are downscaled and
exclude any `*_Human` captures.

- `ESF_18807A.jpg`, `ESF_18807E.jpg`: two lettered stations in one Elliott unit. Each has
  its own hand-lettered placard on its own tree, a different scene, so the split is right to
  keep them distinct. The Elliott set is the OSU Levi-lab biodiversity survey.
- `DUNES_DUNE13A.jpg`: a Dunes station with its own placard; the lettered Dunes stations are
  distinct spots (a coastal marten protocol, stations 50 m or more apart).
- `HJA_GRID_02_02.jpg`, `HJA_GRID_02_02A.jpg`: two cameras at one Andrews small-mammal grid
  point, tens of meters apart in shared old-growth. This is the one family the split leaves
  split; its effect on the headline is bounded by the `train_head.py --merge-grid` sensitivity
  check.
