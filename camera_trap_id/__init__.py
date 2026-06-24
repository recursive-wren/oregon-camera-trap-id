"""Camera-trap species identification for the Pacific Northwest.

Two parts share this package. The first runs Google SpeciesNet over trail-camera
images, drops the empty frames, identifies species, and evaluates on a
location-disjoint split. The second trains a regional classifier (a linear probe on
frozen DINOv2 embeddings) that names this region's
species more reliably than the global model, with calibrated confidence for review.

The pure logic lives here; the command-line entry points live in scripts/. Heavy optional
dependencies (numpy, scikit-learn, torch, matplotlib) load lazily inside the functions that use
them, so the pure-stdlib core imports without them.
"""

__version__ = "0.1.0"
