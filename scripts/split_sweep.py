#!/usr/bin/env python3
"""Bound the headline numbers' split-seed variance by re-splitting the cached embeddings.

The site-bootstrap CI in results/regional.md is conditional on one location-disjoint split:
it bounds the variance over which test frames, not over which cameras land in test. But the
DINOv2 embeddings are computed per crop, independent of the split, so the cached train.npz
and test.npz together are every crop, already embedded. This pools them, re-splits by many
seeds (the same location-disjoint rule the pipeline uses), refits the linear head each time,
and reports how far accuracy and macro-F1 actually move across splits. CPU only, no
re-embedding, so it needs the crops manifest and the embeddings cache, not the images:

    make split-sweep
"""

from __future__ import annotations

import argparse
from typing import Any

from camera_trap_id.embeddings import pooled_features_and_locations
from camera_trap_id.heads import LogisticHead, predict
from camera_trap_id.metrics import evaluate_classification
from camera_trap_id.progress import progress
from camera_trap_id.provenance import run_manifest
from camera_trap_id.regional import location_disjoint_split
from camera_trap_id.report import split_variance_markdown, write_report
from camera_trap_id.splits import site_stem


def _summary(values: list[float]) -> str:
    ordered = sorted(values)
    n = len(ordered)
    lo = ordered[int(0.05 * n)]
    hi = ordered[min(n - 1, int(0.95 * n))]
    return (
        f"median {ordered[n // 2]:.3f}  range [{ordered[0]:.3f}, {ordered[-1]:.3f}]  "
        f"5-95% [{lo:.3f}, {hi:.3f}]"
    )


def _run_sweep(
    features: Any,
    labels: list[str],
    stems: list[str],
    test_fraction: float,
    n_seeds: int,
    desc: str,
) -> tuple[list[float], list[float]]:
    """Re-split by `stems` across `n_seeds` seeds, refit the linear head, score each split.

    Returns (accuracies, macro_f1s), one per seed in seed order, so seed s is index s. every=1:
    each split is a full refit (tens of seconds), so the tqdm-absent fallback reports each one.
    """
    accuracies: list[float] = []
    macro_f1s: list[float] = []
    for seed in progress(list(range(n_seeds)), desc, every=1):
        train_idx, test_idx = location_disjoint_split(stems, test_fraction, seed)
        head = LogisticHead()
        head.fit(features[train_idx], [labels[i] for i in train_idx])
        prediction = predict(head, features[test_idx])
        report = evaluate_classification(
            list(zip([labels[i] for i in test_idx], prediction.labels, strict=True))
        )
        accuracies.append(report.accuracy)
        macro_f1s.append(report.macro_f1)
    return accuracies, macro_f1s


def main() -> None:
    parser = argparse.ArgumentParser(description="Split-seed variance of the regional head.")
    parser.add_argument("--embeddings-dir", default="outputs/embeddings/dinov2_vitl14")
    parser.add_argument("--crops-dir", default="outputs/crops")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seeds", type=int, default=25, help="number of split seeds to sweep")
    parser.add_argument(
        "--by-stem",
        action="store_true",
        help="split by physical site, collapsing co-located camera ids (the paired -G/-T "
        "trail/ground modalities) so one site cannot span train and test",
    )
    parser.add_argument(
        "--merge-cell",
        action="store_true",
        help="with --by-stem, also collapse the Coast Range points (COA_10121-1) to their "
        "cell (COA_10121), so the bootstrap clusters by sampling cell; the cell-level band",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="write results/split_variance.md (runs both the cell-level and by-station sweeps "
        "in one pass, so the doc is script-written rather than assembled from stdout)",
    )
    parser.add_argument(
        "--headline-seed", type=int, default=5, help="the cell-level draw the headline reports"
    )
    args = parser.parse_args()

    features, labels, _, locations = pooled_features_and_locations(
        args.embeddings_dir, args.crops_dir
    )

    if args.out:
        # Regenerate results/split_variance.md: both standard sweeps in one pass (make reproduce).
        # Cell-level holds out whole Coast Range cells (the headline split); by-station is the
        # finer granularity. Eight cell draws so seed `headline_seed` indexes the headline.
        cell_seeds, station_seeds = 8, 25
        cell_stems = [site_stem(loc, merge_cell=True) for loc in locations]
        station_stems = [site_stem(loc) for loc in locations]
        cell_acc, cell_f1 = _run_sweep(
            features, labels, cell_stems, args.test_fraction, cell_seeds, "cell-level sweep"
        )
        station_acc, station_f1 = _run_sweep(
            features, labels, station_stems, args.test_fraction, station_seeds, "by-station sweep"
        )
        write_report(
            args.out,
            split_variance_markdown(
                cell_acc,
                cell_f1,
                station_acc,
                station_f1,
                headline_seed=args.headline_seed,
                test_fraction=args.test_fraction,
                manifest=run_manifest(args.headline_seed),
            ),
        )
        print(f"wrote {args.out}")
        return

    # Group a site's paired trail/ground cameras (and re-yeared ids) so neither the background
    # nor a same-site animal can sit on both sides; with --merge-cell the Coast Range points
    # collapse to their cell, so the sweep resamples whole cells, not correlated points.
    stems = (
        [site_stem(loc, merge_cell=args.merge_cell) for loc in locations]
        if (args.by_stem or args.merge_cell)
        else locations
    )
    accuracies, macro_f1s = _run_sweep(
        features, labels, stems, args.test_fraction, args.seeds, "split-seed sweep"
    )

    unit = "site" if args.by_stem else "camera"
    cell_note = " (Coast Range points merged to cells)" if args.merge_cell else ""
    print(
        f"split-seed sweep: {args.seeds} {unit}-disjoint splits{cell_note}, "
        f"test_fraction {args.test_fraction}, {len(labels)} crops"
    )
    print(f"accuracy:  {_summary(accuracies)}")
    print(f"macro-F1:  {_summary(macro_f1s)}")


if __name__ == "__main__":
    main()
