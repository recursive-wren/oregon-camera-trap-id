"""Match a prediction's file path to a dataset image entry.

Predictions carry a file path that may be absolute or prefixed by the images
directory, while the dataset metadata keys images by their relative file name. This
matches the two by relative path, with a basename fallback. The evaluation and
reporting steps join on it, so the logic lives here in one place.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from camera_trap_id.dataset import ImageEntry


def relative_key(filepath: str, images_root: str | None) -> str:
    path = Path(filepath)
    if images_root:
        try:
            return path.relative_to(images_root).as_posix()
        except ValueError:
            pass
    return path.as_posix()


class RecordMatcher:
    """Looks up the dataset image entry for a prediction file path."""

    def __init__(self, index: list[ImageEntry], images_root: str | None = None) -> None:
        self._by_file = {e.file_name: e for e in index}
        # Basename fallback, but only for names that are unique in the index. Camera
        # traps reuse names like IMG_0001.jpg across locations, so guessing on an
        # ambiguous basename would silently attach the wrong location and label.
        # Ambiguous names are left out, so such a path is reported unmatched instead.
        base_counts = Counter(Path(e.file_name).name for e in index)
        self._by_base = {
            Path(e.file_name).name: e for e in index if base_counts[Path(e.file_name).name] == 1
        }
        self._images_root = images_root

    def match(self, filepath: str) -> ImageEntry | None:
        key = relative_key(filepath, self._images_root)
        return (
            self._by_file.get(key)
            or self._by_file.get(filepath)
            or self._by_base.get(Path(filepath).name)
        )
