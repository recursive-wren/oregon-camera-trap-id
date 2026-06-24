"""Shared configuration for the pipeline.

Both the batch run and the evals read this, so they apply the same model, the same
detector threshold, and the same geofence. Keeping these in one place is what keeps the
batch run and the evals consistent.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PipelineConfig:
    # Geofence. The Oregon Forest Service set is in western Oregon, so restrict
    # predictions to the United States and the state of Oregon.
    country: str = "USA"
    admin1_region: str = "OR"
    # Minimum MegaDetector box confidence to keep a detection in the boxes list, which
    # feeds the n_boxes count. 0.2 is SpeciesNet's typical value. It does not decide
    # empty vs animal (that follows SpeciesNet's own blank label) and is not passed to
    # the model, so it does not change the reported metrics.
    detector_threshold: float = 0.2
    # Classifier batch size. 8 is the SpeciesNet default and fits an 8 GB GPU.
    classifier_batch_size: int = 8
    # None means use the SpeciesNet package default model, which auto-downloads.
    speciesnet_model: str | None = None


def default_config() -> PipelineConfig:
    return PipelineConfig()
