"""Save a fitted regional head and serve calibrated predictions from it.

Training fits the head on the cached embeddings; the eval and figure scripts need that
same fitted head without retraining. This saves the head together with everything needed
to reproduce training's framing: the temperature, the backbone name, and the crop
framing. At serve time it runs the head, applies the temperature, and turns each
prediction into a label and a calibrated confidence.

The head is pickled, so only load a head file you produced yourself.
"""

import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from camera_trap_id.calibration import apply_temperature

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SplitSignature:
    """Which held-out split a head was trained on, so an eval cannot score it on a different,
    leaky split. by_stem/merge_cell/merge_grid select the site-collapsing and seed/test_fraction
    fix the draw; the head records this at save time and a deployment eval checks it on load. Frozen
    so two signatures compare by value (dataclass __eq__)."""

    by_stem: bool
    merge_cell: bool
    merge_grid: bool
    seed: int
    test_fraction: float


@dataclass
class SavedHead:
    head: Any  # a fitted head exposing predict_proba and classes_
    temperature: float
    backbone: str  # the backbone the embeddings came from, e.g. "dinov2_vitl14"
    frame: float  # the center crop fraction used when embedding, so serving matches training
    pad: float  # the square-crop pad used by export_crops, so serving cuts boxes the same way
    classes: list[str]  # head.classes_, the column order of the probabilities
    # The split the head trained on, so an eval that loads it can refuse a mismatched (leaky) split.
    # Defaults to None, which (as the dataclass class default) is also what a head pickled before
    # this field existed reads back as, so old heads stay loadable.
    split: SplitSignature | None = None


@dataclass
class RegionalPrediction:
    label: str
    confidence: float  # calibrated probability of the predicted label


def save_head(
    path: str | Path,
    head: Any,
    temperature: float,
    backbone: str,
    frame: float,
    pad: float,
    split: SplitSignature | None = None,
) -> Path:
    """Pickle a fitted head with the metadata needed to reproduce training's framing."""
    saved = SavedHead(
        head=head,
        temperature=float(temperature),
        backbone=backbone,
        frame=float(frame),
        pad=float(pad),
        classes=[str(c) for c in head.classes_],
        split=split,
    )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as handle:
        pickle.dump(saved, handle)
    return out


def load_head(path: str | Path) -> SavedHead:
    """Load a head saved by save_head. Only load files you produced (pickle)."""
    with Path(path).open("rb") as handle:
        loaded: SavedHead = pickle.load(handle)
    return loaded


def assert_split_matches(saved: SavedHead, requested: SplitSignature) -> None:
    """Refuse to score a head on a split it was not trained on, which could leak.

    The head records the split it trained on; a deployment eval re-derives a split from its own
    flags. If they differ, the eval's test set may overlap the head's training sites, so this exits
    with a clear message rather than silently reporting a leaked number. A head pickled before the
    signature existed reads back as split=None: warn that the check is skipped instead of blocking,
    so old heads stay usable (re-fit to enable the check).
    """
    recorded = saved.split  # None for heads saved before the signature field existed
    if recorded is None:
        _log.warning(
            "loaded head has no recorded split signature; cannot verify the eval split matches the "
            "head's training split. Re-fit the head (make save-head / make regional) to enable the "
            "check."
        )
        return
    if recorded != requested:
        raise SystemExit(
            "error: this head was trained on a different split than the one being evaluated, which "
            "could leak training sites into the test set.\n"
            f"  head trained on: {recorded}\n"
            f"  eval requested:  {requested}\n"
            "Re-run with matching --by-stem/--merge-cell/--merge-grid/--seed/--test-fraction, or "
            "load the head that matches this eval."
        )


def classify_embeddings(saved: SavedHead, embeddings: Any) -> list[RegionalPrediction]:
    """Run the saved head on a batch of embeddings and return calibrated predictions."""
    import numpy as np

    proba = np.asarray(apply_temperature(saved.head.predict_proba(embeddings), saved.temperature))
    classes = saved.classes  # set from head.classes_ at save time; same column order as proba
    predictions: list[RegionalPrediction] = []
    for row in proba:
        # argmax ties break to the lowest index, matching heads.predict, so serving names the
        # same species the evaluation would.
        best = int(np.argmax(row))
        predictions.append(RegionalPrediction(label=classes[best], confidence=float(row[best])))
    return predictions
