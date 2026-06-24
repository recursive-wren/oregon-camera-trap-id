"""Tests for resolving LILA dataset URLs from the master table."""

from pathlib import Path

import pytest

from camera_trap_id.lila import (
    _first_value,
    find_dataset,
    image_url,
    parse_lila_table,
    resolve_dataset,
)

TABLE = (Path(__file__).parent / "fixtures" / "lila_table.csv").read_text()


def test_parse_table():
    table = parse_lila_table(TABLE)
    assert set(table) == {"Caltech Camera Traps", "Forest Service Oregon"}


def test_find_oregon():
    row = find_dataset(parse_lila_table(TABLE), "oregon")
    assert row["name"] == "Forest Service Oregon"


def test_resolve_prefers_http_url():
    urls = resolve_dataset(find_dataset(parse_lila_table(TABLE), "oregon"))
    assert urls.metadata_url == "https://az/lila/oregon.json.zip"
    assert urls.image_base_url == "https://az/lila/oregon/"


def test_find_missing_raises():
    with pytest.raises(KeyError):
        find_dataset(parse_lila_table(TABLE), "serengeti")


def test_image_url_joins_cleanly():
    assert image_url("https://az/lila/oregon/", "/L1/A.jpg") == "https://az/lila/oregon/L1/A.jpg"


def test_first_value_tolerates_a_none_key_from_an_over_long_row():
    # csv.DictReader stores surplus columns under a None key; _first_value must skip it
    # rather than crash on None.startswith(...).
    row = {"metadata_url_gcp": "https://x/m.json", None: ["surplus"]}
    assert _first_value(row, "metadata_url") == "https://x/m.json"
