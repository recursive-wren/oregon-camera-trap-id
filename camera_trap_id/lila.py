"""Helpers for locating a LILA dataset's metadata and images.

LILA publishes a master CSV that maps each camera-trap dataset to its metadata
JSON and its image base URL on GCP, AWS, and Azure. These pure helpers parse that
table and build URLs, so the download script resolves current URLs at run time
instead of hard-coding them.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass

LILA_TABLE_URL = "https://lila.science/wp-content/uploads/2023/06/lila_camera_trap_datasets.csv"

# Cloud providers to try, in order, when resolving a URL column.
_CLOUDS = ("gcp", "aws", "azure")


@dataclass(frozen=True)
class DatasetUrls:
    name: str
    metadata_url: str
    image_base_url: str


def parse_lila_table(csv_text: str) -> dict[str, dict[str, str]]:
    reader = csv.DictReader(io.StringIO(csv_text))
    table: dict[str, dict[str, str]] = {}
    for row in reader:
        name = (row.get("name") or "").strip()
        if name:
            table[name] = row
    return table


def find_dataset(table: dict[str, dict[str, str]], keyword: str) -> dict[str, str]:
    keyword = keyword.lower()
    matches = [row for name, row in table.items() if keyword in name.lower()]
    if not matches:
        raise KeyError(f"No LILA dataset matched {keyword!r}")
    if len(matches) > 1:
        names = ", ".join(sorted(r["name"] for r in matches))
        raise KeyError(f"Keyword {keyword!r} matched multiple datasets: {names}")
    return matches[0]


def _first_value(row: dict[str, str], prefix: str) -> str:
    cloud_keys = {f"{prefix}_{cloud}" for cloud in _CLOUDS}
    candidates: list[str] = []
    for cloud in _CLOUDS:
        value = (row.get(f"{prefix}_{cloud}") or "").strip()
        if value:
            candidates.append(value)
    for key, value in row.items():
        # Skip the None key csv.DictReader uses for an over-long row, and the cloud
        # columns the loop above already handled.
        if not isinstance(key, str) or key in cloud_keys:
            continue
        if key.startswith(prefix) and not key.endswith("_relative") and (value or "").strip():
            candidates.append(value.strip())
    if not candidates:
        raise KeyError(f"No column starting with {prefix!r} had a value")
    # Prefer an http(s) URL so urllib can fetch it directly; gs:// and s3:// need
    # their own clients.
    for value in candidates:
        if value.startswith("http"):
            return value
    return candidates[0]


def resolve_dataset(row: dict[str, str]) -> DatasetUrls:
    return DatasetUrls(
        name=row["name"].strip(),
        metadata_url=_first_value(row, "metadata_url"),
        image_base_url=_first_value(row, "image_base_url"),
    )


def image_url(image_base_url: str, relative_path: str) -> str:
    return f"{image_base_url.rstrip('/')}/{relative_path.lstrip('/')}"
