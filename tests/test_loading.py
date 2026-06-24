"""Test loading predictions and dataset metadata together."""

from pathlib import Path

import pytest

from camera_trap_id.loading import (
    load_records_and_index,
    load_records_and_index_or_exit,
    require_existing,
)

FIXTURES = Path(__file__).parent / "fixtures"
PREDICTIONS = FIXTURES / "sample_predictions.json"
METADATA = FIXTURES / "coco_sample.json"


def test_load_records_and_index():
    records, index = load_records_and_index(PREDICTIONS, METADATA)
    assert len(records) == 6
    assert len(index) == 5


def test_missing_predictions_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="predictions file not found"):
        load_records_and_index(tmp_path / "nope.json", METADATA)


def test_missing_metadata_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="metadata file not found"):
        load_records_and_index(PREDICTIONS, tmp_path / "nope.json")


def test_load_or_exit_returns_records_and_index():
    records, index = load_records_and_index_or_exit(PREDICTIONS, METADATA)
    assert len(records) == 6
    assert len(index) == 5


def test_load_or_exit_turns_a_missing_file_into_systemexit(tmp_path):
    with pytest.raises(SystemExit, match="error: .*not found"):
        load_records_and_index_or_exit(tmp_path / "nope.json", METADATA)


def test_require_existing_passes_for_present_and_none_paths():
    # Present paths and a None (optional, not provided) path are both fine.
    require_existing(predictions=PREDICTIONS, metadata=METADATA, optional=None)


def test_require_existing_exits_on_a_missing_path(tmp_path):
    with pytest.raises(SystemExit, match="metadata file not found"):
        require_existing(predictions=PREDICTIONS, metadata=tmp_path / "nope.json")
