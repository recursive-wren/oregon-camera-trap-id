#!/usr/bin/env python3
"""Extract frozen-backbone embeddings for the exported crops, and cache them.

Runs one forward pass per crop through a frozen DINOv2 backbone and writes an .npz per
split under <out-dir>/<backbone>/. This is the only heavy, GPU-bound step; the head
then trains quickly on the cached vectors.

Needs torch/torchvision (see SETUP.md) plus
pip install -e ".[train]". Run on the GPU machine. The run is resumable: a split whose
.npz already exists is skipped.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from camera_trap_id.backbone import load_backbone, resolve_device
from camera_trap_id.crops import frame_box
from camera_trap_id.embeddings import ManifestRow, read_manifest, save_embeddings
from camera_trap_id.logsetup import setup_logging
from camera_trap_id.progress import progress


def _open_crop(source, frame):
    """Open a crop as RGB and apply the embed-time center framing, or None if it is missing or
    unreadable. Pillow-only (no torch), so the skip-on-missing/corrupt decision can be tested
    without a GPU.
    """
    from PIL import Image

    if not source.exists():
        return None
    try:
        with Image.open(source) as image:
            rgb = image.convert("RGB")  # convert forces a decode, so a truncated file raises here
        if frame < 1.0:  # derive a tighter framing from the superset crop
            rgb = rgb.crop(frame_box(rgb.width, rgb.height, frame))
        return rgb
    except Exception:  # skip unreadable or undecodable crops
        return None


def _embed_rows(rows, crops_dir, preprocess, encode, device, batch_size, frame):
    import torch

    features: list = []
    labels: list[str] = []
    paths: list[str] = []
    batch: list = []  # (preprocessed tensor, manifest row) pairs, appended together

    def flush():
        if not batch:
            return
        tensor = torch.stack([t for t, _ in batch]).to(device)
        with torch.inference_mode():
            out = encode(tensor).float().cpu().numpy()
        features.extend(out)
        labels.extend(row.category for _, row in batch)
        paths.extend(row.path for _, row in batch)
        batch.clear()

    for row in progress(rows, "embedding crops"):
        rgb = _open_crop(crops_dir / row.path, frame)
        if rgb is None:
            continue
        # Append the vector and its row as one pair, so a crop can never enter the features
        # without its label, so the two cannot drift out of alignment.
        batch.append((preprocess(rgb), row))
        if len(batch) >= batch_size:
            flush()
    flush()
    return features, labels, paths


def main() -> None:
    log = setup_logging()
    parser = argparse.ArgumentParser(description="Extract frozen-backbone embeddings.")
    parser.add_argument("--crops-dir", default="outputs/crops", help="export_crops output dir")
    parser.add_argument("--out-dir", default="outputs/embeddings")
    parser.add_argument("--backbone", default="dinov2_vitl14")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--frame",
        type=float,
        default=0.7,
        help="center fraction of the superset crop to embed (1.0 = full, smaller = "
        "tighter); must match the --frame passed to train_head. To compare framings, "
        "use a fresh --out-dir per frame.",
    )
    args = parser.parse_args()

    crops_dir = Path(args.crops_dir)
    manifest = crops_dir / "manifest.csv"
    if not manifest.exists():
        raise SystemExit(f"error: manifest not found: {manifest}. Run export_crops first.")

    by_split: dict[str, list[ManifestRow]] = defaultdict(list)
    for row in read_manifest(manifest):
        by_split[row.split].append(row)

    out_dir = Path(args.out_dir) / args.backbone
    pending = {split: out_dir / f"{split}.npz" for split in by_split}
    pending = {split: path for split, path in pending.items() if not path.exists()}
    if not pending:
        log.info("all splits already extracted; nothing to do")
        return

    device = resolve_device(args.device)
    log.info("loading backbone %s on %s, framing %s ...", args.backbone, device, args.frame)
    model, preprocess = load_backbone(args.backbone, device)
    for split, out_path in pending.items():
        log.info("extracting %s: %d crops", split, len(by_split[split]))
        features, labels, paths = _embed_rows(
            by_split[split], crops_dir, preprocess, model, device, args.batch_size, args.frame
        )
        save_embeddings(out_path, features, labels, paths)
        log.info("%s: %d embeddings -> %s", split, len(labels), out_path)


if __name__ == "__main__":
    main()
