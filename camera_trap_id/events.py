"""Assign per-frame detections to independent detection events (bursts).

Camera traps fire in bursts, so one animal usually spans many frames a few seconds
apart. Per-burst aggregation (results/sequences.md) needs each frame's event key:
within a (location, species), frames are sorted by time and a new event opens whenever
the gap to the previous frame exceeds gap_minutes. A 30-minute gap is a common default.
A frame with no parseable timestamp becomes its own event.

The sequence eval (scripts/eval_sequences.py) passes a constant in the species slot, so its
bursts group by location and time alone, never the label; the (location, species) form here is
the general case, for callers that legitimately key on a known class.
"""

from __future__ import annotations

from datetime import datetime, timedelta

DEFAULT_GAP_MINUTES = 30

_DATETIME_FORMATS = ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S")


def parse_datetime(value: str | None) -> datetime | None:
    """Parse a metadata datetime, or None if it is missing or unrecognized.

    The two strptime formats cover the dataset's usual layout; the isoformat fallback catches
    the ISO variants (timezone-aware, sub-second, minute-only) so those frames are not silently
    dropped from the burst timeline. Timezone-aware values have their offset dropped (the
    wall-clock reading is kept, not converted), which keeps timestamps comparable within a
    camera's bursts, since each camera records in one fixed offset.
    """
    if not value:
        return None
    for fmt in _DATETIME_FORMATS:
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed.replace(tzinfo=None) if parsed.tzinfo else parsed


def event_keys(
    locations: list[str],
    species: list[str],
    datetimes: list[str | None],
    gap_minutes: int = DEFAULT_GAP_MINUTES,
) -> list[str]:
    """Assign each detection an independent-event key from its location, species, and time.

    Within a (location, species), detections sorted by time open a new event whenever the
    gap to the previous one exceeds gap_minutes. Returns one key per input index, so
    per-crop predictions can be aggregated per event. A detection with no parseable
    timestamp becomes its own event, never merged on a missing time.
    """
    gap = timedelta(minutes=gap_minutes)
    grouped: dict[tuple[str, str], list[tuple[datetime, int]]] = {}
    keys: list[str] = [""] * len(locations)
    for index, (location, sp, value) in enumerate(zip(locations, species, datetimes, strict=True)):
        stamp = parse_datetime(value)
        if stamp is None:
            keys[index] = f"solo:{index}"
        else:
            grouped.setdefault((location, sp), []).append((stamp, index))
    for (location, sp), items in grouped.items():
        items.sort()
        event = 0
        previous = items[0][0]
        for stamp, index in items:
            if stamp - previous > gap:
                event += 1
            keys[index] = f"{location}|{sp}|{event}"
            previous = stamp
    return keys
