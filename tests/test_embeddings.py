"""Tests for the crop manifest reader and the embedding cache."""

import csv

import pytest

np = pytest.importorskip("numpy")

from camera_trap_id.embeddings import (  # noqa: E402
    held_out_embeddings,
    load_embeddings,
    pooled_features_and_locations,
    read_manifest,
    save_embeddings,
)


def _write_manifest(path):
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "split", "category", "image_id", "location", "ann_id"])
        writer.writerow(["train/deer/A_a1.jpg", "train", "deer", "A", "L1", "a1"])
        writer.writerow(["test/elk/B_a2.jpg", "test", "elk", "B", "L2", "a2"])


def test_read_manifest(tmp_path):
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest)
    rows = read_manifest(manifest)
    assert len(rows) == 2
    assert rows[0].category == "deer" and rows[0].split == "train"
    assert rows[1].location == "L2" and rows[1].ann_id == "a2"


def test_embeddings_round_trip(tmp_path):
    features = np.random.default_rng(0).normal(size=(3, 8))
    labels = ["deer", "elk", "deer"]
    paths = ["a.jpg", "b.jpg", "c.jpg"]
    out = save_embeddings(tmp_path / "train.npz", features, labels, paths)
    assert out.exists()

    loaded_features, loaded_labels, loaded_paths = load_embeddings(out)
    assert loaded_features.shape == (3, 8)
    assert loaded_labels == labels
    assert loaded_paths == paths
    assert np.allclose(loaded_features, features.astype(np.float32))


def test_held_out_embeddings_plain_returns_the_cached_test_npz(tmp_path):
    # Without by_stem it is just the saved test.npz: features, labels, and crop paths.
    save_embeddings(tmp_path / "test.npz", np.array([[1.0], [2.0]]), ["deer", "elk"], ["c1", "c2"])
    x, y, paths = held_out_embeddings(False, tmp_path, tmp_path / "crops")
    assert list(y) == ["deer", "elk"]
    assert list(paths) == ["c1", "c2"]
    assert x.tolist() == [[1.0], [2.0]]


def test_held_out_embeddings_by_stem_re_splits_by_site(tmp_path):
    # by_stem pools train+test and re-splits by physical site from the manifest, holding out
    # round(test_fraction * n_sites) whole sites as the test set.
    save_embeddings(tmp_path / "train.npz", np.array([[1.0], [2.0]]), ["deer", "elk"], ["p1", "p2"])
    save_embeddings(tmp_path / "test.npz", np.array([[3.0], [4.0]]), ["deer", "elk"], ["p3", "p4"])
    crops = tmp_path / "crops"
    crops.mkdir()
    with open(crops / "manifest.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "split", "category", "image_id", "location", "ann_id"])
        for p, loc in [("p1", "S1"), ("p2", "S2"), ("p3", "S3"), ("p4", "S4")]:
            writer.writerow([p, "train", "deer", "i", loc, "a"])

    _x, _y, paths = held_out_embeddings(True, tmp_path, crops, test_fraction=0.5, seed=0)
    assert len(paths) == 2  # round(0.5 * 4 sites) held out
    assert set(paths) <= {"p1", "p2", "p3", "p4"}


def test_pooled_site_split_merge_cell_keeps_a_coast_range_cell_whole(tmp_path):
    # COA ids are COA_<cell>-<point>; with merge_cell the points of one cell collapse to one
    # stem, so a cell is held out whole and its points never split across train and test. That
    # disjointness is what lets a cell-level eval re-derive the partition a cell-level head
    # trained on (same seed) without leaking a training crop into the test set.
    from camera_trap_id.embeddings import pooled_site_split

    save_embeddings(
        tmp_path / "train.npz",
        np.array([[1.0], [2.0], [3.0], [4.0]]),
        ["deer", "deer", "elk", "elk"],
        ["p1", "p2", "p3", "p4"],
    )
    save_embeddings(tmp_path / "test.npz", np.array([[5.0]]), ["bear"], ["p5"])
    crops = tmp_path / "crops"
    crops.mkdir()
    with open(crops / "manifest.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "split", "category", "image_id", "location", "ann_id"])
        for p, loc in [
            ("p1", "COA_1-1"),
            ("p2", "COA_1-2"),
            ("p3", "COA_2-1"),
            ("p4", "COA_2-2"),
            ("p5", "COA_3-1"),
        ]:
            writer.writerow([p, "train", "deer", "i", loc, "a"])

    _x_tr, _y_tr, paths_tr, _x_te, _y_te, paths_te = pooled_site_split(
        tmp_path, crops, test_fraction=0.5, seed=0, merge_cell=True
    )
    train, test = set(paths_tr), set(paths_te)
    assert train.isdisjoint(test)  # disjoint by construction
    # each COA cell's two points land on the same side, never split across the boundary
    for a, b in [("p1", "p2"), ("p3", "p4")]:
        assert (a in train) == (b in train)


def test_pooled_features_and_locations_pools_both_npz_with_raw_locations(tmp_path):
    save_embeddings(tmp_path / "train.npz", np.array([[1.0], [2.0]]), ["deer", "elk"], ["p1", "p2"])
    save_embeddings(tmp_path / "test.npz", np.array([[3.0]]), ["bear"], ["p3"])
    crops = tmp_path / "crops"
    crops.mkdir()
    with open(crops / "manifest.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "split", "category", "image_id", "location", "ann_id"])
        for p, loc in [("p1", "S1"), ("p2", "S2"), ("p3", "S3")]:
            writer.writerow([p, "train", "deer", "i", loc, "a"])

    features, labels, paths, locations = pooled_features_and_locations(tmp_path, crops)
    assert paths == ["p1", "p2", "p3"]  # train rows then test rows
    assert labels == ["deer", "elk", "bear"]
    assert locations == ["S1", "S2", "S3"]  # raw camera ids, not stems
    assert features.shape == (3, 1)


def test_pooled_features_and_locations_exits_on_empty_cache(tmp_path):
    save_embeddings(tmp_path / "train.npz", np.zeros((0, 1)), [], [])
    save_embeddings(tmp_path / "test.npz", np.array([[1.0]]), ["deer"], ["p1"])
    with pytest.raises(SystemExit, match="empty embeddings cache"):
        pooled_features_and_locations(tmp_path, tmp_path / "crops")
