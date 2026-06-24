"""Map SpeciesNet predictions to the Oregon category vocabulary.

SpeciesNet predicts scientific taxa and rolls up to a higher rank when unsure. The
Oregon set labels images with 46 categories that mix species, genus, and family
names plus a few coarse groups. This maps a parsed SpeciesNet label to an Oregon
category in order: a scientific-name override, then a genus rollup, then a family
rollup, then a coarse class fallback. Non-result tokens (animal, no cv result,
vehicle) and anything left over return None and are reported as unmapped, so
coverage is visible.

The tables are keyed on scientific names and ranks, which are stable, rather than
on guessed common-name strings. The genus rollups are valid for western Oregon,
where each listed genus is represented by a single Oregon category; SpeciesNet
rolls up to genus often, so they matter for recall. The tables should keep being
validated and extended against real SpeciesNet runs; the unmapped count shows where.
"""

from __future__ import annotations

from camera_trap_id.labels import SpeciesLabel

EMPTY = "empty"
UNMAPPED = "unmapped"

# Non-taxon results that cannot map to a specific Oregon species category.
_UNMAPPABLE_RANKS = ("animal", "no_cv_result", "vehicle", "unknown")

# Oregon category keyed by the scientific binomial. SpeciesNet stores the genus and
# the species epithet in separate fields, so map_label joins them (genus + epithet).
SCIENTIFIC_TO_OREGON = {
    "odocoileus hemionus": "black-tailed deer",
    "cervus canadensis": "roosevelt elk",
    "puma concolor": "cougar",
    "lynx rufus": "bobcat",
    "ursus americanus": "black bear",
    "canis latrans": "coyote",
    "urocyon cinereoargenteus": "gray fox",
    "procyon lotor": "northern raccoon",
    "didelphis virginiana": "virginia opossum",
    "mephitis mephitis": "striped skunk",
    "spilogale gracilis": "western spotted skunk",
    "aplodontia rufa": "mountain beaver",
    "tamiasciurus douglasii": "douglas squirrel",
    "sciurus griseus": "western gray squirrel",
    "otospermophilus beecheyi": "california ground squirrel",
    "neotamias townsendii": "townsend's chipmunk",
    "tamias townsendii": "townsend's chipmunk",
    "glaucomys oregonensis": "humboldt's flying squirrel",
    "glaucomys sabrinus": "humboldt's flying squirrel",
    "martes americana": "marten",
    "martes caurina": "marten",
    "ixoreus naevius": "varied thrush",
    "cyanocitta stelleri": "stellers jay",
    "turdus migratorius": "american robin",
    "junco hyemalis": "dark-eyed junco",
    "bonasa umbellus": "ruffed grouse",
    "oreortyx pictus": "mountain quail",
    "colaptes auratus": "northern flicker",
    "canis familiaris": "domestic dog",
    "canis lupus familiaris": "domestic dog",
    "homo sapiens": "human",
}

# Oregon category keyed by SpeciesNet genus. Valid for western Oregon, where each
# of these genera is the single Oregon category shown. Genera that are ambiguous in
# the region (for example canis: coyote vs domestic dog) are deliberately omitted.
GENUS_TO_OREGON = {
    "odocoileus": "black-tailed deer",
    "cervus": "roosevelt elk",
    "puma": "cougar",
    "lynx": "bobcat",
    "ursus": "black bear",
    "urocyon": "gray fox",
    "procyon": "northern raccoon",
    "didelphis": "virginia opossum",
    "mephitis": "striped skunk",
    "spilogale": "western spotted skunk",
    "aplodontia": "mountain beaver",
    "tamiasciurus": "douglas squirrel",
    "sciurus": "western gray squirrel",
    "otospermophilus": "california ground squirrel",
    "glaucomys": "humboldt's flying squirrel",
    "neotamias": "townsend's chipmunk",
    "tamias": "townsend's chipmunk",
    "martes": "marten",
    "catharus": "catharus species",
    "neotoma": "neotoma species",
    "poecile": "poecile species",
}

# Oregon category keyed by SpeciesNet family, for the family-level Oregon labels
# plus families that are unambiguous in western Oregon (Ursidae is only black bear).
FAMILY_TO_OREGON = {
    "leporidae": "leporidae family",
    "troglodytidae": "troglodytidae family",
    "picidae": "picidae family",
    "parulidae": "parulidae family",
    "mustelidae": "weasel family",
    "ursidae": "black bear",
}

# Oregon category keyed by SpeciesNet order, for order-level rollups that are
# unambiguous in western Oregon (Lagomorpha is only rabbits, the leporidae label).
ORDER_TO_OREGON = {
    "lagomorpha": "leporidae family",
}

# The class-level fallbacks map_label emits when no keyed table matches: a bird becomes
# "other bird", a reptile or amphibian "reptile or amphibian", an insect or invertebrate
# "invertebrate". Exported as one constant so the fair-comparison and regional roll-up logic
# share a single source of truth for these labels instead of each re-listing them.
CLASS_FALLBACKS = frozenset({"other bird", "reptile or amphibian", "invertebrate"})


def map_label(label: SpeciesLabel) -> str | None:
    """Map one SpeciesNet label to an Oregon category, or None if unmapped."""
    if label.is_blank:
        return EMPTY
    if label.rank in _UNMAPPABLE_RANKS:
        return None
    if label.binomial in SCIENTIFIC_TO_OREGON:
        return SCIENTIFIC_TO_OREGON[label.binomial]
    if label.genus in GENUS_TO_OREGON:
        return GENUS_TO_OREGON[label.genus]
    if label.family in FAMILY_TO_OREGON:
        return FAMILY_TO_OREGON[label.family]
    if label.order in ORDER_TO_OREGON:
        return ORDER_TO_OREGON[label.order]
    if label.class_ == "aves":
        return "other bird"
    if label.class_ in ("reptilia", "amphibia"):
        return "reptile or amphibian"
    if label.class_ == "insecta" or label.common_name.lower() == "invertebrate":
        return "invertebrate"
    return None
