"""The fair head-versus-SpeciesNet classifier comparison, restricted to expressible labels.

The SpeciesNet-to-Oregon mapping (camera_trap_id.mapping.map_label) has no target for some of
this survey's categories, so map_label can never reach them: the lumped "small mammal", and
mapping-table gaps such as red fox, canada jay, and mink. Scoring SpeciesNet on those measures
the mapping's coverage, not the classifier, and flatters the head's apparent lead. The fair
number restricts to the categories the mapping CAN reach (expressible_labels) and scores both
classifiers on the same held-out test crops. SpeciesNet's call is its image-level prediction
mapped to the Oregon vocabulary; a non-answer (an abstention, a roll-up past a usable label, or
a detector miss) counts as a miss, the same as the survey would see.
"""

from __future__ import annotations

from collections import Counter

from camera_trap_id.mapping import (
    CLASS_FALLBACKS,
    FAMILY_TO_OREGON,
    GENUS_TO_OREGON,
    ORDER_TO_OREGON,
    SCIENTIFIC_TO_OREGON,
)


def expressible_labels() -> set[str]:
    """The Oregon categories map_label can output: the SpeciesNet-to-Oregon mapping's reach.

    A category absent here has no mapping target, so map_label can never reach it. Among the
    survey's labeled categories the complement is the lumped "small mammal" plus the mapping-table
    gaps such as red fox, canada jay, mink, owls (strigidae family), and bats (bat species). A
    given comparison's report lists only the inexpressible labels that occur in its scored split,
    so the rarest gaps may not appear there. EMPTY is excluded: it is not an animal label.
    """
    labels: set[str] = set(CLASS_FALLBACKS)
    for table in (SCIENTIFIC_TO_OREGON, GENUS_TO_OREGON, FAMILY_TO_OREGON, ORDER_TO_OREGON):
        labels |= set(table.values())
    return labels


def fair_pairs(
    crops: list[tuple[str, str, str]], expressible: set[str]
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], dict[str, int]]:
    """Split per-crop (true, head_pred, speciesnet_pred) into the two scored pair lists.

    Keeps only crops whose TRUE label is expressible (the restriction that gives SpeciesNet a fair
    shot), and returns (head_pairs, speciesnet_pairs) over the identical crops, plus a count of the
    crops dropped keyed by their inexpressible true label, so the exclusion is visible rather than
    silent.
    """
    head_pairs: list[tuple[str, str]] = []
    speciesnet_pairs: list[tuple[str, str]] = []
    excluded: Counter[str] = Counter()
    for true, head_pred, speciesnet_pred in crops:
        if true not in expressible:
            excluded[true] += 1
            continue
        head_pairs.append((true, head_pred))
        speciesnet_pairs.append((true, speciesnet_pred))
    return head_pairs, speciesnet_pairs, dict(excluded)
