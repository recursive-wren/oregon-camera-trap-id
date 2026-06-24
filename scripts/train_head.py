#!/usr/bin/env python3
"""Train the regional classifier head on the cached embeddings and write a report.

Loads the cached train/test embeddings for a backbone, compares the candidate heads
on a validation slice of the training data, refits the winner on all of it, scores it
on the held-out test embeddings, calibrates its confidence with temperature scaling,
and writes a markdown report with overall metrics, metrics split by class support, and
a coverage-versus-accuracy curve. Fast: it runs on the cached vectors, no GPU.

Needs pip install -e ".[train]".
"""

from __future__ import annotations

import argparse
from pathlib import Path

from camera_trap_id.embeddings import load_embeddings, read_manifest
from camera_trap_id.heads import LogisticHead, PrototypeHead
from camera_trap_id.provenance import run_manifest
from camera_trap_id.regional import (
    evaluate_regional,
    location_disjoint_split,
    regional_markdown,
)
from camera_trap_id.report import write_report
from camera_trap_id.serving import SplitSignature, save_head
from camera_trap_id.splits import site_stem


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the regional head.")
    parser.add_argument("--embeddings-dir", default="outputs/embeddings/dinov2_vitl14")
    parser.add_argument(
        "--crops-dir",
        default="outputs/crops",
        help="crops dir holding manifest.csv, used for a location-disjoint validation split",
    )
    parser.add_argument("--out", default="results/regional.md")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--by-stem",
        action="store_true",
        help="re-split the pooled crops by physical site (collapsing the paired -G/-T "
        "cameras) rather than trusting the cached by-camera split; the leak-free split",
    )
    parser.add_argument(
        "--merge-grid",
        action="store_true",
        help="with --by-stem, also collapse the Andrews grid sub-positions (..._02_02A) to "
        "their station (..._02_02); the grid co-location sensitivity check",
    )
    parser.add_argument(
        "--merge-cell",
        action="store_true",
        help="with --by-stem, also collapse the Coast Range points (COA_10121-1) to their "
        "cell (COA_10121); the cell-level holdout sensitivity check",
    )
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.2,
        help="held-out test fraction for the --by-stem re-split",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=1000,
        help="site-bootstrap resamples for 95%% CIs on the head's accuracy/macro-F1 (0 to skip)",
    )
    parser.add_argument(
        "--save-head",
        default=None,
        help="also save the fitted head here (e.g. outputs/regional_head.pkl) for the figures/eval",
    )
    parser.add_argument(
        "--backbone",
        default=None,
        help="backbone the embeddings came from; defaults to the --embeddings-dir name",
    )
    parser.add_argument(
        "--frame",
        type=float,
        default=0.7,
        help="center crop fraction used at embed time; recorded so serving crops the same way",
    )
    parser.add_argument(
        "--pad",
        type=float,
        default=0.4,
        help="square-crop pad used by export_crops; recorded so serving cuts boxes the same way",
    )
    args = parser.parse_args()

    emb_dir = Path(args.embeddings_dir)
    train_npz, test_npz = emb_dir / "train.npz", emb_dir / "test.npz"
    for path in (train_npz, test_npz):
        if not path.exists():
            raise SystemExit(f"error: embeddings not found: {path}. Run extract_embeddings first.")

    x_train, y_train, paths_train = load_embeddings(train_npz)
    x_test, y_test, paths_test = load_embeddings(test_npz)
    if not y_train or not y_test:
        raise SystemExit(
            "error: the embedding cache is empty. Check that export_crops wrote crops "
            "(outputs/crops) and extract_embeddings ran over them (outputs/embeddings)."
        )

    # Map each crop back to its camera location (from the export manifest): the train
    # locations make the validation split location-disjoint (no leakage), and the test
    # locations let the headline CIs resample whole test cameras.
    manifest_path = Path(args.crops_dir) / "manifest.csv"
    locations_train: list[str] | None = None
    locations_test: list[str] | None = None
    if manifest_path.exists():
        location_by_path = {row.path: row.location for row in read_manifest(manifest_path)}
        locations_train = [location_by_path.get(p, "") for p in paths_train]
        locations_test = [location_by_path.get(p, "") for p in paths_test]
        # Count crops the manifest does not cover instead of silently pooling them under "".
        # They are leak-safe (one stem, so they group together) but a large count means the
        # manifest has drifted from the embeddings, which would distort the split; report it
        # the way splits.py reports location-less images rather than let it pass unseen.
        unmatched = sum(1 for p in (*paths_train, *paths_test) if p not in location_by_path)
        if unmatched:
            print(
                f"warning: {unmatched} of {len(paths_train) + len(paths_test)} crop paths are "
                f"missing from {manifest_path} and fall back to one pooled location; re-export "
                f"crops so the manifest matches the embeddings if this is more than a handful"
            )
    else:
        print(f"note: {manifest_path} not found; using a non-location-disjoint validation split")

    if args.by_stem:
        if locations_train is None or locations_test is None:
            raise SystemExit("error: --by-stem needs the crops manifest for site ids")
        import numpy as np

        # Pool both cached splits and re-split by physical site, collapsing the paired
        # -G/-T cameras, so neither a site's background nor its paired camera can sit on
        # both sides. The embeddings are per crop, so this needs no re-embedding.
        features = np.concatenate([x_train, x_test])
        labels = list(y_train) + list(y_test)
        stems = [
            site_stem(loc, merge_grid=args.merge_grid, merge_cell=args.merge_cell)
            for loc in locations_train + locations_test
        ]
        train_idx, test_idx = location_disjoint_split(stems, args.test_fraction, args.seed)
        x_train, x_test = features[train_idx], features[test_idx]
        y_train = [labels[i] for i in train_idx]
        y_test = [labels[i] for i in test_idx]
        locations_train = [stems[i] for i in train_idx]
        locations_test = [stems[i] for i in test_idx]
        print(
            f"by-stem: re-split {len(labels)} crops into {len(set(locations_train))} train "
            f"and {len(set(locations_test))} test sites"
        )

    heads = {
        "linear": LogisticHead(),
        "linear+balanced": LogisticHead(balanced=True),
        "linear+logit-adjust": LogisticHead(logit_tau=1.0),
        "prototype": PrototypeHead(),
    }
    result = evaluate_regional(
        heads,
        x_train,
        y_train,
        x_test,
        y_test,
        val_fraction=args.val_fraction,
        seed=args.seed,
        locations_train=locations_train,
        locations_test=locations_test,
        n_bootstrap=args.bootstrap,
        bootstrap_seed=args.seed,
    )

    write_report(args.out, regional_markdown(result, manifest=run_manifest(args.seed)))

    c = result.classification
    print(f"winning head: {result.head_name}")
    print(f"test: accuracy {c.accuracy:.3f}  macro-F1 {c.macro_f1:.3f}  ({c.n} crops)")
    if result.accuracy_ci and result.macro_f1_ci:
        print(
            f"  95% CI (site bootstrap): accuracy "
            f"[{result.accuracy_ci.low:.3f}, {result.accuracy_ci.high:.3f}], "
            f"macro-F1 [{result.macro_f1_ci.low:.3f}, {result.macro_f1_ci.high:.3f}]"
        )
    for metrics in result.by_support:
        print(
            f"  {metrics.bucket:>6}: accuracy {metrics.accuracy:.3f} "
            f"over {metrics.n_classes} classes"
        )
    print(
        f"calibration: top-label ECE {result.top_label_ece:.3f}, "
        f"classwise-ECE {result.ece:.3f} -> {result.ece_calibrated:.3f} "
        f"(T={result.temperature:.2f})"
    )
    winner_test = next((s for s in result.head_test_scores if s.name == result.head_name), None)
    if winner_test is not None:
        ahead = [s for s in result.head_test_scores if s.macro_f1 > winner_test.macro_f1]
        if ahead:
            names = ", ".join(f"{s.name} {s.macro_f1:.3f}" for s in ahead)
            print(
                f"note: selection was on validation, but {names} beat the selected "
                f"{result.head_name} ({winner_test.macro_f1:.3f}) on test macro-F1"
            )
    print(f"wrote {args.out}")

    if args.save_head:
        backbone = args.backbone or Path(args.embeddings_dir).name
        saved = save_head(
            args.save_head,
            result.fitted_head,
            result.temperature,
            backbone,
            args.frame,
            args.pad,
            split=SplitSignature(
                by_stem=args.by_stem,
                merge_cell=args.merge_cell,
                merge_grid=args.merge_grid,
                seed=args.seed,
                test_fraction=args.test_fraction,
            ),
        )
        print(f"saved head: {saved}")


if __name__ == "__main__":
    main()
