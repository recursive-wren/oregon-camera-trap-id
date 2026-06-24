# Running the models

Running SpeciesNet and the DINOv2 backbone needs a CUDA GPU. CI runs only the
pure-Python paths, so these dependencies are not needed for the tests.

## PyTorch and CUDA

SpeciesNet runs on PyTorch, so the only environment constraint is the PyTorch and CUDA
build. SpeciesNet 5.0.5 requires torch 2.0 or newer (no upper bound declared). Install
the build that matches your GPU and CUDA from pytorch.org before installing this package,
so pip does not pull a default build.

The published numbers were produced with torch 2.7.1 and CUDA 11.8. The run machine's GPU
is Pascal-generation (compute capability 6.1), which current PyTorch no longer supports
(Pascal was dropped in 2.8), so that run used the last build that still did; a newer GPU
uses a current build.

Licensing note: SpeciesNet is Apache-2.0, but it depends on the pinned `yolov5` PyPI
package (declared GPL; Ultralytics' own YOLOv5 is now AGPL-3.0) to run the MegaDetector
v5a detector. That is fine for this open source project. A firm that wanted to embed this
in a closed product should review that dependency.

## Steps

1. Create a Python 3.11 environment.

   ```
   python3.11 -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   ```

2. Install a PyTorch build matching your GPU and CUDA first, so pip does not pull a
   default. Get the exact command from pytorch.org/get-started. The published run used
   the last Pascal-supporting build:

   ```
   pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
   ```

3. Install this package and SpeciesNet.

   ```
   pip install -e ".[run]"
   ```

4. Confirm PyTorch sees the GPU.

   ```
   python -c "import torch; print(torch.cuda.is_available())"
   ```

   Expect `True`. If it prints `False`, the CPU path still works but is much slower. The
   GPU-bound embedding scripts (`extract_embeddings`, `eval_detector_boxes`) auto-detect the
   device: they use the GPU when present and otherwise fall back to CPU with a warning. Pass
   `--device cpu` to force CPU, or `--device cuda` to require a GPU and fail fast if there is
   none. Check that the NVIDIA driver matches your CUDA build if you expected a GPU.

5. Run the smoke test on a few images. The model weights download on first run.

   ```
   python scripts/smoke_test.py --images path/to/a/few/images --output outputs/smoke_predictions.json
   ```

   It prints how many images were processed, how many were called empty, how many
   failed, and the first few predictions. The geofence is fixed to USA and Oregon
   in `camera_trap_id/config.py`.

## Regional classifier (the train extra)

The crop export and head fitting use the `train` extra (`pip install -e ".[train]"`):
numpy, scikit-learn, pillow, tqdm, all light and CPU-only. pyproject pins compatible
ranges; the reported regional numbers were produced with **scikit-learn 1.9.0 and numpy
2.4.4**. For a bit-exact headline (the logistic head's calibration can shift with the
solver defaults across a version range), install against the exact pins in `constraints.txt`:
`pip install -e ".[train]" -c constraints.txt`. Bit-exactness is on the pinned environment;
a different CPU or BLAS build can still shift the low-order digits, which is why the reproduce
CI pins the environment it runs in. The DINOv2 backbone runs through torch (the
same build installed above) and is loaded from `torch.hub` at a pinned commit
(`camera_trap_id/backbone.py`, `_DINOV2_REF`), so a from-scratch re-embed uses the same
architecture and weights rather than whatever is on the repo's default branch; the embeddings
are cached, so the head fitting and the split-seed sweeps run on CPU.

One coupling to keep aligned: the `--frame` passed to `extract_embeddings` (the center
fraction embedded, default 0.7) and the `--pad` from `export_crops` (default 0.4) must match
the `--frame`/`--pad` given to `train_head`, which records them into the saved head so the
detector-box check crops exactly as training did. The defaults already agree; if you
re-embed at a different `--frame`, pass the same value to `train_head`.

## Reproducing from the release cache

To rerun the evaluations without the ~100 GB image set or a GPU, fetch the cached
features and predictions from the release instead of building them. With `gh` installed:

```
make fetch-cache
```

Or download the assets from the repo's Releases page (tag `reproducibility-cache`)
and place them by hand:

- `train.npz`, `test.npz`, `detector_boxes.npz` -> `outputs/embeddings/dinov2_vitl14/`
- `manifest.csv` -> `outputs/crops/`
- `predictions.json` -> `outputs/`
- `oregon_critters.json` -> `data/oregon/`

Then `make reproduce` regenerates every CPU-reproducible results file in one pass (regional,
the split-seed sweep, sequences, end-to-end, the SpeciesNet baseline and the full-set
empty-vs-animal number, the prevalence reweighting, the fair comparison, the held-out-year
split, the location report, and the official-split leakage check); or run the individual targets
(`make regional`, `make split-sweep`, `make eval-sequences`, `make eval-end-to-end`,
`make fair-comparison`, `make evaluate`, `make evaluate-detection`, `make report-locations`, and
`make check-official-split`). All run on CPU. The
deployment evals (end-to-end, sequences)
score a cell-level head on the matching cell-level split, so they sit on the same headline
split as results/regional.md. The targets that re-derive the site-disjoint split from the
cached embeddings read `outputs/crops/manifest.csv`, so the manifest is part of the cache.
`make save-head` (CPU) fits the by-station head the figures and the GPU detector-box check load.
`make eval-detector` reruns on CPU from `detector_boxes.npz`; only its first build (which writes
that cache) and the raw-image chart still need the images and a GPU.

`make fetch-cache` checksum-verifies every asset against `cache.sha256` at the repo root (the
release is integrity-pinned, so a silently truncated or swapped asset is caught); to verify a
manual download, run `sha256sum -c cache.sha256`. The reproduce CI job fetches the same pinned
cache, regenerates the results, and fails on any drift, so the committed numbers stay tied to
the code and the cache rather than to a recorded commit hash.

## Notes

- The batch run is resumable: SpeciesNet skips images already in the predictions file when you
  re-run the same command, and unreadable images are skipped instead of failing the run.
- Training crops are saved as JPEG (quality 90) and re-read for embedding, while serving
  and the GPU detector-box check embed crops in memory. On a frozen backbone that is a small,
  intentional train/serve compression difference, not a correctness issue.
- The saved head (`make save-head`, `make regional`) is a Python pickle. Unpickling runs
  arbitrary code, so load only heads you produced yourself; the release cache does not ship one.
