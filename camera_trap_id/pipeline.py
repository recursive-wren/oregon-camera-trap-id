"""The SpeciesNet predict path.

The batch runner calls into this module to run SpeciesNet with a fixed geofence and
batch size. The model is invoked through SpeciesNet's documented run_model entry point
with a subprocess, so this module imports cleanly even where SpeciesNet is not installed
(for example in CI). The dependency is only needed at run time on the machine with the GPU.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from camera_trap_id.config import PipelineConfig, default_config
from camera_trap_id.records import DetectionRecord, load_predictions

RUN_MODEL_MODULE = "speciesnet.scripts.run_model"


def build_run_model_command(
    cfg: PipelineConfig,
    predictions_json: str,
    *,
    folders: str | None = None,
    python: str | None = None,
) -> list[str]:
    """Build the SpeciesNet run_model command.

    This is a pure function so the geofence and batch wiring can be unit tested
    without installing or running the model.
    """
    cmd = [
        python or sys.executable,
        "-m",
        RUN_MODEL_MODULE,
        "--predictions_json",
        predictions_json,
        "--batch_size",
        str(cfg.classifier_batch_size),
    ]
    if cfg.country:
        cmd += ["--country", cfg.country]
    if cfg.admin1_region:
        cmd += ["--admin1_region", cfg.admin1_region]
    if cfg.speciesnet_model:
        cmd += ["--model", cfg.speciesnet_model]
    if folders:
        cmd += ["--folders", folders]
    return cmd


class SpeciesNetPipeline:
    """Runs SpeciesNet through the documented run_model path."""

    def __init__(self, cfg: PipelineConfig | None = None) -> None:
        self.cfg = cfg or default_config()

    def predict_folder(self, folder: str, predictions_json: str) -> list[DetectionRecord]:
        """Run SpeciesNet over a folder of images and return normalized records.

        Resumable: re-running with the same predictions_json continues where it
        stopped, because run_model skips images already present in the output.
        """
        Path(predictions_json).parent.mkdir(parents=True, exist_ok=True)
        cmd = build_run_model_command(self.cfg, predictions_json, folders=folder)
        subprocess.run(cmd, check=True)
        return load_predictions(predictions_json, self.cfg)
