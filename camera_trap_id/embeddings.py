"""Read the crop manifest and cache the frozen-backbone embeddings.

The embedding extraction is one forward pass per crop through a frozen backbone, so
it is done once and cached. The head training then loads the cached vectors and
fits quickly. This module holds the small, pure pieces: reading the crop manifest
the export script wrote, and saving and loading the embedding cache. The extraction
itself (which needs torch and a GPU) lives in the extract script.
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_log = logging.getLogger(__name__)


@dataclass
class ManifestRow:
    path: str
    split: str
    category: str
    image_id: str
    location: str
    ann_id: str


def read_manifest(path: str | Path) -> list[ManifestRow]:
    """Read the crops manifest CSV written by the export script."""
    with Path(path).open(newline="") as handle:
        return [
            ManifestRow(
                path=row["path"],
                split=row["split"],
                category=row["category"],
                image_id=row["image_id"],
                location=row["location"],
                ann_id=row["ann_id"],
            )
            for row in csv.DictReader(handle)
        ]


def save_embeddings(path: str | Path, features: Any, labels: list[str], paths: list[str]) -> Path:
    """Cache an embedding matrix with its labels and source crop paths to an .npz."""
    import numpy as np

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        features=np.asarray(features, dtype=np.float32),
        labels=np.asarray(labels),
        paths=np.asarray(paths),
    )
    return out


def load_embeddings(path: str | Path) -> tuple[Any, list[str], list[str]]:
    """Load a cached embedding matrix, its labels, and the source crop paths."""
    import numpy as np

    data = np.load(Path(path))
    return data["features"], data["labels"].tolist(), data["paths"].tolist()


def pooled_features_and_locations(
    embeddings_dir: str | Path, crops_dir: str | Path
) -> tuple[Any, list[str], list[str], list[str]]:
    """Pool the cached train and test embeddings into one set, with each crop's raw location.

    A crop's embedding is the same whichever side it was cached under, so the by-site and
    by-year re-splits pool both .npz files and split the pooled set themselves. Returns
    (features, labels, paths, locations), the locations being the raw camera ids from the crop
    manifest (apply site_stem for a by-site split). Exits if the cache is empty.
    """
    import numpy as np

    emb = Path(embeddings_dir)
    x_train, y_train, paths_train = load_embeddings(emb / "train.npz")
    x_test, y_test, paths_test = load_embeddings(emb / "test.npz")
    if not y_train or not y_test:
        raise SystemExit("empty embeddings cache; run extract_embeddings first")
    features = np.concatenate([x_train, x_test])
    labels = list(y_train) + list(y_test)
    paths = list(paths_train) + list(paths_test)
    location_by_path = {
        row.path: row.location for row in read_manifest(Path(crops_dir) / "manifest.csv")
    }
    # Count crops the manifest does not cover instead of silently pooling them under "". They are
    # leak-safe (one stem, so they group together) but a large count means the manifest has drifted
    # from the embeddings, which would distort the by-site split; surface it the way splits.py
    # reports location-less images (train_head warns the same way on its own manifest read).
    unmatched = sum(1 for p in paths if p not in location_by_path)
    if unmatched:
        _log.warning(
            "%d of %d crop paths are missing from the manifest and fall back to one pooled "
            "location; re-export crops so the manifest matches the embeddings if this is more "
            "than a handful",
            unmatched,
            len(paths),
        )
    locations = [location_by_path.get(p, "") for p in paths]
    return features, labels, paths, locations


def pooled_site_split(
    embeddings_dir: str | Path,
    crops_dir: str | Path,
    test_fraction: float,
    seed: int,
    merge_cell: bool = False,
    merge_grid: bool = False,
) -> tuple[Any, list[str], list[str], Any, list[str], list[str]]:
    """Pool the cached train and test embeddings and re-split them by physical site.

    Collapsing a site's paired -G/-T cameras to one stem (camera_trap_id.splits.site_stem)
    and holding out whole sites removes the same-site leak a by-camera split leaves. The
    embeddings are per crop and split-independent, so this needs no re-embedding. Every
    embeddings-based eval shares this, so they all land on the identical leak-free split.
    merge_cell/merge_grid pass through to site_stem: with merge_cell the Coast Range points
    collapse to their cell, the cell-level headline split, so a deployment eval can re-derive
    the same partition a cell-level head trained on (same seed) and stay disjoint from it.
    Returns (x_train, y_train, paths_train, x_test, y_test, paths_test).
    """
    from camera_trap_id.splits import held_out_sites, site_stem

    features, labels, paths, locations = pooled_features_and_locations(embeddings_dir, crops_dir)
    stems = [site_stem(loc, merge_grid=merge_grid, merge_cell=merge_cell) for loc in locations]
    held = held_out_sites(stems, test_fraction, seed)
    train_idx = [i for i, stem in enumerate(stems) if stem not in held]
    test_idx = [i for i, stem in enumerate(stems) if stem in held]
    return (
        features[train_idx],
        [labels[i] for i in train_idx],
        [paths[i] for i in train_idx],
        features[test_idx],
        [labels[i] for i in test_idx],
        [paths[i] for i in test_idx],
    )


def held_out_embeddings(
    by_stem: bool,
    embeddings_dir: str | Path,
    crops_dir: str | Path,
    test_fraction: float = 0.2,
    seed: int = 0,
    merge_cell: bool = False,
    merge_grid: bool = False,
) -> tuple[Any, list[str], list[str]]:
    """The held-out test embeddings: the site-disjoint re-split when by_stem, else test.npz.

    The by-stem path pools the cached crops and re-splits by physical site (pooled_site_split);
    the plain path returns the saved test.npz. merge_cell/merge_grid select the cell-level
    headline partition, matching a cell-level saved head at the same seed. Returns
    (features, labels, paths) either way, so the embeddings-based evals do not repeat the branch.
    """
    if by_stem:
        *_, x_test, y_test, paths_test = pooled_site_split(
            embeddings_dir,
            crops_dir,
            test_fraction,
            seed,
            merge_cell=merge_cell,
            merge_grid=merge_grid,
        )
        return x_test, y_test, paths_test
    return load_embeddings(Path(embeddings_dir) / "test.npz")
