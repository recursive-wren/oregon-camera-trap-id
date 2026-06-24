#!/usr/bin/env python3
"""Smoke test for the SpeciesNet install.

Run this on a CUDA GPU machine, not in CI. It runs SpeciesNet
over a small folder of images, then prints a short summary and the first few
predictions, to confirm the install, the geofence, and the output schema.
"""

from __future__ import annotations

import argparse

from camera_trap_id.config import default_config
from camera_trap_id.pipeline import SpeciesNetPipeline
from camera_trap_id.records import load_predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SpeciesNet on a few images.")
    parser.add_argument("--images", required=True, help="folder with a few test images")
    parser.add_argument("--output", default="outputs/smoke_predictions.json")
    args = parser.parse_args()

    cfg = default_config()
    pipeline = SpeciesNetPipeline(cfg)
    pipeline.predict_folder(args.images, args.output)

    records = load_predictions(args.output, cfg)
    total = len(records)
    empty = sum(1 for r in records if r.is_empty)
    failed = sum(1 for r in records if r.is_failure)
    species = sum(1 for r in records if r.rank == "species")

    print(f"images processed:          {total}")
    print(f"  empty (blank):           {empty}")
    print(f"  failures:                {failed}")
    print(f"  species-level:           {species}")
    print("first predictions:")
    for record in records[:10]:
        print(
            f"  {record.filepath}: {record.common_name} (rank={record.rank}, score={record.score})"
        )

    if total == 0:
        raise SystemExit("No predictions were produced. Check the images folder.")
    if failed == total:
        raise SystemExit(f"Every one of the {total} images failed. Check the install and the GPU.")


if __name__ == "__main__":
    main()
