"""Tests for the shared CLI argument helper."""

import argparse

import pytest

from camera_trap_id.cli import add_prediction_io


def test_add_prediction_io_parses_the_shared_flags():
    parser = argparse.ArgumentParser()
    add_prediction_io(parser)
    args = parser.parse_args(["--predictions", "p.json", "--metadata", "m.json"])
    assert args.predictions == "p.json"
    assert args.metadata == "m.json"
    assert args.images_root is None  # optional, defaults to None


def test_add_prediction_io_requires_predictions_and_metadata():
    parser = argparse.ArgumentParser()
    add_prediction_io(parser)
    with pytest.raises(SystemExit):  # argparse exits when a required flag is missing
        parser.parse_args([])
