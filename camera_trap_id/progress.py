"""A progress wrapper for the long CLI loops.

Uses a tqdm bar (with a rate and an ETA) when tqdm is installed, and falls back to
periodic count lines otherwise.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import TypeVar

T = TypeVar("T")


def progress(items: list[T], desc: str, every: int = 500) -> Iterator[T]:
    """Yield items with a live tqdm bar, or periodic 'desc: i/total' lines."""
    try:
        from tqdm import tqdm

        yield from tqdm(items, desc=desc)
        return
    except ImportError:
        pass

    every = max(1, every)  # guard the modulo below against a zero/negative cadence
    total = len(items)
    for index, item in enumerate(items, 1):
        if index == 1 or index % every == 0 or index == total:
            print(f"{desc}: {index}/{total}", flush=True)
        yield item
