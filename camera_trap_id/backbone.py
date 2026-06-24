"""Load a frozen image backbone and embed crops with it.

This is the one heavy, GPU-bound piece, shared by the embedding extraction script and the
detector-box check so they run the exact same backbone and preprocessing. torch and
torchvision load on first use; install them on the run machine (see SETUP.md).
"""

from __future__ import annotations

import logging
from typing import Any

from camera_trap_id.crops import frame_box

_log = logging.getLogger(__name__)

# Pin the DINOv2 hub repo to an immutable commit so a from-scratch re-embed cannot shift under an
# upstream change. The model name (dinov2_vitl14) resolves to fixed published weights, so this
# mainly guards the entrypoint/architecture code; the embeddings the headline rests on are also
# sha256-pinned in the release cache.
_DINOV2_REF = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"  # facebookresearch/dinov2 main, 2026-06-03

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _choose_device(requested: str, cuda_available: bool) -> str:
    """Resolve a --device request to a concrete "cuda" or "cpu".

    "auto" uses the GPU when present and otherwise falls back to CPU (the caller logs the slowness
    warning); an explicit "cuda" with no GPU is an error rather than a silent fallback, so a
    misconfigured GPU host fails loudly instead of grinding for days on CPU; "cpu" is taken as is.
    Pure (the availability is passed in) so the policy is testable without torch installed.
    """
    if requested == "cpu":
        return "cpu"
    if requested == "cuda":
        if not cuda_available:
            raise SystemExit(
                "error: --device cuda but no CUDA GPU is available. Pass --device cpu to force the "
                "(much slower) CPU path, or run on a GPU host."
            )
        return "cuda"
    if requested == "auto":
        return "cuda" if cuda_available else "cpu"
    raise SystemExit(f"error: unknown --device {requested!r}; expected auto, cuda, or cpu")


def resolve_device(requested: str) -> str:
    """_choose_device against torch.cuda.is_available(), warning on an auto CPU fallback."""
    import torch

    device = _choose_device(requested, torch.cuda.is_available())
    if requested == "auto" and device == "cpu":
        _log.warning("CUDA not available; running on CPU, which is much slower")
    return device


def load_backbone(name: str, device: str) -> tuple[Any, Any]:
    """Return (model, preprocess) for a frozen DINOv2 ViT backbone."""
    import torch
    from torchvision import transforms

    if not name.startswith("dinov2_"):
        raise ValueError(f"unknown backbone {name!r}; expected a dinov2_* model")

    model = torch.hub.load(f"facebookresearch/dinov2:{_DINOV2_REF}", name)
    preprocess = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
        ]
    )
    model.eval().to(device)
    return model, preprocess


def embed_pil_images(
    images: list[Any],
    preprocess: Any,
    encode: Any,
    device: str,
    frame: float = 1.0,
    batch_size: int = 32,
) -> Any:
    """Embed PIL images in batches, center-cropping to `frame` first to match training.

    Batching keeps memory bounded, so this scales to thousands of crops instead of
    stacking them all into one forward pass (which exhausts the GPU and the host RAM).
    """
    import numpy as np
    import torch

    outputs: list = []
    batch: list = []

    def flush() -> None:
        if not batch:
            return
        tensor = torch.stack(batch).to(device)
        with torch.inference_mode():
            outputs.append(encode(tensor).float().cpu().numpy())
        batch.clear()

    for image in images:
        rgb = image.convert("RGB")
        if frame < 1.0:
            rgb = rgb.crop(frame_box(rgb.width, rgb.height, frame))
        batch.append(preprocess(rgb))
        if len(batch) >= batch_size:
            flush()
    flush()
    return np.concatenate(outputs) if outputs else np.empty((0, 0), dtype=np.float32)
