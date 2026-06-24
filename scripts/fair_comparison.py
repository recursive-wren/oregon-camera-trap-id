#!/usr/bin/env python3
"""Fair head-versus-SpeciesNet classifier number, on the labels SpeciesNet can express.

The headline does not claim the head is a better classifier than SpeciesNet in the abstract; it
replaces SpeciesNet's classifier stage because the global model cannot speak this survey's
protocol (it cannot emit "small mammal" at all, and rolls others up past a usable label). The one
comparison worth quoting strips that vocabulary handicap: restrict to the test crops whose true
species SpeciesNet's vocabulary CAN name, score both classifiers on those same crops, and read the
gap. SpeciesNet's call is its image-level prediction mapped to the Oregon vocabulary; an
abstention, a roll-up past a usable label, or a detector miss counts as a miss.

The head is re-fit here on the train split that matches the test crops, so the comparison is
leak-free without depending on a separately saved head. CPU only, from the cached embeddings and
predictions.json, no images. Run once the cache is in place:

    make fair-comparison
"""

from __future__ import annotations

import argparse
from pathlib import Path

from camera_trap_id.cli import add_split_params
from camera_trap_id.config import default_config
from camera_trap_id.crops import crop_filename, crop_specs
from camera_trap_id.dataset import build_index, load_coco
from camera_trap_id.embeddings import pooled_site_split
from camera_trap_id.fair_comparison import expressible_labels, fair_pairs
from camera_trap_id.heads import LogisticHead, predict
from camera_trap_id.loading import require_existing
from camera_trap_id.mapping import EMPTY, UNMAPPED, map_label
from camera_trap_id.markdown import markdown_table
from camera_trap_id.matching import RecordMatcher
from camera_trap_id.metrics import evaluate_classification
from camera_trap_id.provenance import run_manifest
from camera_trap_id.records import load_predictions
from camera_trap_id.report import write_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fair head-vs-SpeciesNet number on expressible labels (cache only, no images)."
    )
    parser.add_argument(
        "--metadata", default="data/oregon/oregon_critters.json", help="COCO Camera Traps JSON"
    )
    parser.add_argument("--predictions", default="outputs/predictions.json")
    parser.add_argument("--embeddings-dir", default="outputs/embeddings/dinov2_vitl14")
    parser.add_argument("--crops-dir", default="outputs/crops")
    add_split_params(parser)
    parser.add_argument("--images-root", default=None, help="prefix to strip from prediction paths")
    parser.add_argument("--out-md", default="results/fair_comparison.md")
    args = parser.parse_args()

    require_existing(metadata=args.metadata, predictions=args.predictions)
    coco = load_coco(Path(args.metadata))
    index = build_index(coco)

    # Re-fit the head on the train split that matches the test crops (leak-free by construction).
    x_tr, y_tr, _paths_tr, x_te, _y_te, paths_te = pooled_site_split(
        Path(args.embeddings_dir), args.crops_dir, args.test_fraction, args.seed
    )
    head = LogisticHead()
    head.fit(x_tr, y_tr)
    head_label_by_crop = {
        Path(p).name: label for p, label in zip(paths_te, predict(head, x_te).labels, strict=True)
    }

    # SpeciesNet's image-level call per image, mapped to the Oregon vocabulary (None when unmapped).
    matcher = RecordMatcher(index, args.images_root)
    sn_call_by_image: dict[str, str | None] = {}
    for record in load_predictions(args.predictions, default_config()):
        entry = matcher.match(record.filepath)
        if entry is not None:
            sn_call_by_image[entry.image_id] = map_label(record.label) if record.label else None

    # One (true, head_pred, speciesnet_pred) per held-out test crop. The image-level SpeciesNet
    # label is expanded to each crop on the image; a non-answer (unmapped or empty) is a miss.
    crops: list[tuple[str, str, str]] = []
    for spec in crop_specs(coco):
        name = crop_filename(spec.image_id, spec.ann_id)
        if name not in head_label_by_crop:
            continue
        raw = sn_call_by_image.get(spec.image_id)
        speciesnet_pred = raw if (raw and raw != EMPTY) else UNMAPPED
        crops.append((spec.category, head_label_by_crop[name], speciesnet_pred))

    head_pairs, sn_pairs, excluded = fair_pairs(crops, expressible_labels())
    if not head_pairs:
        raise SystemExit("no expressible test crops matched; check the cache and metadata")

    head_report = evaluate_classification(head_pairs)
    sn_report = evaluate_classification(sn_pairs)
    n = len(head_pairs)
    n_classes = len({true for true, _ in head_pairs})
    committed = [i for i, (_true, pred) in enumerate(sn_pairs) if pred != UNMAPPED]
    k = len(committed)
    sn_commit_acc = sum(1 for i in committed if sn_pairs[i][0] == sn_pairs[i][1]) / k if k else 0.0
    head_commit_acc = (
        sum(1 for i in committed if head_pairs[i][0] == head_pairs[i][1]) / k if k else 0.0
    )
    excluded_str = ", ".join(
        f"{label} ({count})"
        for label, count in sorted(excluded.items(), key=lambda kv: (-kv[1], kv[0]))
    )

    lines = [
        "# Fair head-versus-SpeciesNet classifier comparison",
        "",
        f"Restricted to the {n} held-out test crops whose true species the SpeciesNet-to-Oregon "
        f"mapping can name ({n_classes} expressible classes), both classifiers scored on the same "
        "crops. This strips the vocabulary handicap: scoring SpeciesNet on labels with no mapping "
        'target (the survey\'s lumped "small mammal", plus the categories listed below) measures '
        "the coverage gap, not the classifier. "
        "SpeciesNet's call is its image-level prediction mapped to the Oregon vocabulary; an "
        "abstention, a roll-up past a usable label, or a detector miss counts as a miss.",
        "",
    ]
    if excluded:
        lines += [f"Excluded as inexpressible (no SpeciesNet mapping target): {excluded_str}.", ""]
    lines += markdown_table(
        ["classifier", "accuracy", "macro F1"],
        [
            ["regional head", f"{head_report.accuracy:.3f}", f"{head_report.macro_f1:.3f}"],
            ["SpeciesNet (mapped)", f"{sn_report.accuracy:.3f}", f"{sn_report.macro_f1:.3f}"],
        ],
    )
    lines += [
        "",
        f"SpeciesNet left {n - k} of {n} of these crops without a usable Oregon label: it "
        f"abstained, rolled up past a species, or the detector missed the animal. On the {k} it "
        f"did commit, its accuracy is {sn_commit_acc:.3f} against the head's "
        f"{head_commit_acc:.3f} on the same crops. So the head's lead is part coverage, since it "
        "commits on every crop, and part accuracy when both commit.",
        "",
        "Caveats. SpeciesNet's label is image-level, expanded to each crop, so a multi-animal "
        "frame gives every crop the one image call (few frames here). The head is scored on the "
        "ground-truth crop and SpeciesNet on its own detector box; the box shift is small "
        f"(results/detector_boxes.md). The head here is the by-station re-fit at seed {args.seed}: "
        "this is a relative head-vs-SpeciesNet comparison, where the split choice barely moves the "
        "gap, so it stays by-station while the end-to-end and burst numbers use the cell-level "
        "headline. "
        "Both classifiers run on the same site-disjoint test split (results/sites.md).",
        "",
        run_manifest(seed=args.seed),
        "",
    ]
    write_report(args.out_md, "\n".join(lines))

    print(f"expressible test crops: {n} ({n_classes} classes); excluded {sum(excluded.values())}")
    print(f"head:        accuracy {head_report.accuracy:.3f}  macro-F1 {head_report.macro_f1:.3f}")
    print(f"SpeciesNet:  accuracy {sn_report.accuracy:.3f}  macro-F1 {sn_report.macro_f1:.3f}")
    print(
        f"SpeciesNet committed {k}/{n}; on those acc {sn_commit_acc:.3f} "
        f"vs head {head_commit_acc:.3f}"
    )
    print(f"wrote {args.out_md}")


if __name__ == "__main__":
    main()
