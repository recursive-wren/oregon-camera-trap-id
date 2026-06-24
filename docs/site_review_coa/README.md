# Coast Range cell-review frames

Evidence for the cell-level holdout (see `results/sites.md`). COA ids are `COA_<cell>-<point>`;
the question was whether the points in a cell share a scene (a leak) or are distinct stations.
These are raw camera-trap frames, one per point, so exposure varies (daytime, shaded daytime,
and infra-red night), but each shows enough of its scene to compare against the others. Within a
cell the points are different spots, not one scene.

`COA_10022` spans different forest structure across its points:

- `COA_10022-1`: fern understory under closed canopy (IR night frame).
- `COA_10022-2`: open mature conifer with fern margins.
- `COA_10022-4`: a young pole-stage plantation, dense thin trunks (a bright daytime frame, but
  the stand structure reads clearly).

`COA_10316` is uniform fern understory throughout, but the points are arranged differently with
no shared landmark:

- `COA_10316-1`: dense standing ferns (shaded daytime).
- `COA_10316-2`: downed logs over leafy ground (IR night frame).
- `COA_10316-5`: ferns against a single tree trunk (IR night frame).

So the by-station split does not leak the scene; the cell matters as the correlated unit for the
confidence interval, not as a co-located camera. Regenerate the full set with
`python scripts/find_pair_images.py --area COA --straddling-only` (it samples whatever frame each
point captured, so some come back over- or under-exposed; the two blown-out frames the first pass
returned were dropped because they showed no usable scene detail).
