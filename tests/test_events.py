"""Tests for assigning detections to independent events (burst keys)."""

from camera_trap_id.events import event_keys, parse_datetime


def test_event_keys_split_on_time_gap():
    # Two frames seconds apart are one event; a third 40 minutes later is a new event.
    times = ["2020-01-01 08:00:00", "2020-01-01 08:00:03", "2020-01-01 08:40:00"]
    keys = event_keys(["A", "A", "A"], ["deer", "deer", "deer"], times, gap_minutes=30)
    assert keys[0] == keys[1]
    assert keys[2] != keys[0]


def test_event_keys_separate_location_and_species():
    keys = event_keys(
        ["A", "B", "A"],
        ["deer", "deer", "elk"],
        ["2020-01-01 08:00:00"] * 3,
        gap_minutes=30,
    )
    assert len({keys[0], keys[1], keys[2]}) == 3  # different location or species, different event


def test_event_keys_missing_timestamp_is_its_own_event():
    keys = event_keys(["A", "A"], ["deer", "deer"], [None, None])
    assert keys[0] != keys[1]


def test_parse_datetime_handles_iso_variants():
    # The isoformat fallback catches timezone-aware, sub-second, and minute-only stamps
    # so those frames are not silently lost from the burst timeline.
    assert parse_datetime("2019-06-01 05:30:00+02:00").hour == 5  # tz-aware -> naive wall-clock
    assert parse_datetime("2019-06-01T05:30:00.250").hour == 5  # sub-second
    assert parse_datetime("2019-06-01 05:30").hour == 5  # minute precision, no seconds
    assert parse_datetime(None) is None
    assert parse_datetime("not a date") is None
