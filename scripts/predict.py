#!/usr/bin/env python3
"""Batch-predict species over a folder of images.

Run on the machine with the model installed. Runs the SpeciesNet ensemble over every
image under --images (searched recursively) and writes the predictions JSON, through the
shared SpeciesNetPipeline in camera_trap_id/pipeline.py. Resumable: re-running with the
same --output continues where it stopped.
"""

from __future__ import annotations

import argparse

from camera_trap_id.config import PipelineConfig, default_config
from camera_trap_id.logsetup import setup_logging
from camera_trap_id.pipeline import SpeciesNetPipeline


def main() -> None:
    log = setup_logging()
    defaults = default_config()
    parser = argparse.ArgumentParser(description="Run SpeciesNet over a folder of images.")
    parser.add_argument("--images", required=True, help="folder of images, searched recursively")
    parser.add_argument("--output", default="outputs/predictions.json")
    parser.add_argument(
        "--country", default=defaults.country, help="SpeciesNet geofence country (e.g. USA)"
    )
    parser.add_argument(
        "--admin1-region",
        default=defaults.admin1_region,
        help="SpeciesNet geofence admin1 region (e.g. OR)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=defaults.classifier_batch_size,
        help="SpeciesNet classifier batch size",
    )
    parser.add_argument(
        "--model",
        default=defaults.speciesnet_model,
        help="SpeciesNet model name or path (default: the package default model)",
    )
    args = parser.parse_args()

    cfg = PipelineConfig(
        country=args.country,
        admin1_region=args.admin1_region,
        detector_threshold=defaults.detector_threshold,
        classifier_batch_size=args.batch_size,
        speciesnet_model=args.model,
    )
    records = SpeciesNetPipeline(cfg).predict_folder(args.images, args.output)
    log.info("wrote %d predictions to %s", len(records), args.output)


if __name__ == "__main__":
    main()
