"""Tests for saving a fitted regional head and serving calibrated predictions.

Skipped where numpy or scikit-learn are not installed (the train extra).
"""

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")

from camera_trap_id.heads import LogisticHead  # noqa: E402
from camera_trap_id.serving import (  # noqa: E402
    SavedHead,
    SplitSignature,
    assert_split_matches,
    classify_embeddings,
    load_head,
    save_head,
)


def _fit_head():
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(3, 8)) * 4.0
    x = np.vstack([centers[i] + rng.normal(size=(40, 8)) for i in range(3)])
    y = [f"c{i}" for i in range(3) for _ in range(40)]
    return LogisticHead().fit(x, y), centers


def test_save_head_round_trips_with_its_metadata(tmp_path):
    head, _ = _fit_head()
    path = save_head(
        tmp_path / "head.pkl", head, temperature=0.66, backbone="dinov2_vitl14", frame=0.7, pad=0.4
    )
    saved = load_head(path)
    assert saved.temperature == 0.66
    assert saved.backbone == "dinov2_vitl14"
    assert saved.frame == 0.7
    assert saved.pad == 0.4
    assert set(saved.classes) == {"c0", "c1", "c2"}


def test_classify_embeddings_predicts_confident_labels(tmp_path):
    head, centers = _fit_head()
    saved = load_head(save_head(tmp_path / "head.pkl", head, 1.0, "dinov2_vitl14", 0.7, 0.4))
    # Points sitting on the class centers should be named those classes, confidently.
    preds = classify_embeddings(saved, np.asarray(centers))
    assert [p.label for p in preds] == ["c0", "c1", "c2"]
    assert all(p.confidence > 0.5 for p in preds)


def test_classify_breaks_ties_by_lowest_index_like_predict():
    # On an exact probability tie the served label must match heads.predict (argmax,
    # lowest index), so serving never names a different species than the evaluation.
    class _TiedHead:
        classes_ = ["a", "b"]

        def predict_proba(self, _):
            return np.array([[0.5, 0.5]])

    saved = SavedHead(
        _TiedHead(), temperature=1.0, backbone="x", frame=1.0, pad=0.4, classes=["a", "b"]
    )
    preds = classify_embeddings(saved, np.zeros((1, 4)))
    assert preds[0].label == "a"


_SIG = SplitSignature(by_stem=True, merge_cell=True, merge_grid=False, seed=5, test_fraction=0.2)


def _head_with_split(split):
    return SavedHead(
        head=None, temperature=1.0, backbone="x", frame=0.7, pad=0.4, classes=[], split=split
    )


def test_save_head_records_and_restores_the_split_signature(tmp_path):
    head, _ = _fit_head()
    saved = load_head(save_head(tmp_path / "h.pkl", head, 1.0, "b", 0.7, 0.4, split=_SIG))
    assert saved.split == _SIG


def test_save_head_without_a_split_reads_back_none(tmp_path):
    head, _ = _fit_head()
    saved = load_head(save_head(tmp_path / "h.pkl", head, 1.0, "b", 0.7, 0.4))
    assert saved.split is None


def test_assert_split_matches_passes_on_an_equal_signature():
    # An equal-by-value signature is fine: the eval split matches the head's training split.
    same = SplitSignature(
        by_stem=True, merge_cell=True, merge_grid=False, seed=5, test_fraction=0.2
    )
    assert_split_matches(_head_with_split(_SIG), same)


def test_assert_split_matches_refuses_a_mismatched_split():
    # A cell-level head (merge_cell=True) scored on a by-station split (merge_cell=False) could leak
    # training sites into the test set, so it must exit rather than report a leaked number.
    by_station = SplitSignature(
        by_stem=True, merge_cell=False, merge_grid=False, seed=5, test_fraction=0.2
    )
    with pytest.raises(SystemExit):
        assert_split_matches(_head_with_split(_SIG), by_station)


def test_assert_split_matches_warns_but_allows_a_head_without_a_signature(caplog):
    # A head pickled before the signature existed reads back split=None: skip with a warning,
    # do not block, so old heads stay usable.
    import logging

    with caplog.at_level(logging.WARNING):
        assert_split_matches(_head_with_split(None), _SIG)
    assert "no recorded split signature" in caplog.text
