"""Parsing for SpeciesNet taxonomy labels.

SpeciesNet emits a label as a 7-part string separated by semicolons:
"uuid;class;order;family;genus;species;common_name". Non-taxon results such as
"blank", "vehicle", "animal" (detected but unidentified), and "no cv result" are
special tokens that may also fill the taxonomy fields, so they are recognized by
the common name first. When the model is unsure at the species level it rolls the
prediction up to a higher rank, which shows up as empty fields below that rank.
"""

from __future__ import annotations

from dataclasses import dataclass

# Non-taxon result tokens, recognized by common name. The value is the reported
# rank. These take priority over the taxonomy fields, which SpeciesNet sometimes
# fills with the same token (for example "no cv result" in every field).
_SPECIAL_RANKS = {
    "blank": "blank",
    "no cv result": "no_cv_result",
    "animal": "animal",
    "vehicle": "vehicle",
    "unknown": "unknown",
}


@dataclass(frozen=True)
class SpeciesLabel:
    uuid: str
    class_: str
    order: str
    family: str
    genus: str
    species: str
    common_name: str
    raw: str

    @property
    def rank(self) -> str:
        special = _SPECIAL_RANKS.get(self.common_name.lower())
        if special:
            return special
        if self.species:
            return "species"
        if self.genus:
            return "genus"
        if self.family:
            return "family"
        if self.order:
            return "order"
        if self.class_:
            return "class"
        return "unknown"

    @property
    def is_blank(self) -> bool:
        return self.rank == "blank"

    @property
    def is_vehicle(self) -> bool:
        return self.rank == "vehicle"

    @property
    def is_human(self) -> bool:
        return self.common_name.lower() == "human"

    @property
    def is_animal(self) -> bool:
        # A biological detection that is not a human, blank, vehicle, or non-result.
        if self.rank in ("blank", "vehicle", "no_cv_result", "unknown") or self.is_human:
            return False
        return bool(self.class_) or self.rank == "animal"

    @property
    def binomial(self) -> str:
        # SpeciesNet stores the genus and the species epithet in separate fields;
        # the scientific binomial is the two joined.
        return f"{self.genus} {self.species}".strip()


def parse_species_label(label: str) -> SpeciesLabel:
    parts = label.split(";")
    if len(parts) == 7:
        fields = parts
    elif len(parts) == 1:
        # A bare token such as "blank"; keep it as the common name only.
        fields = ["", "", "", "", "", "", parts[0]]
    elif len(parts) < 7:
        fields = parts + [""] * (7 - len(parts))
    else:
        fields = parts[:7]
    uuid, class_, order, family, genus, species, common = fields
    return SpeciesLabel(
        uuid=uuid.strip(),
        class_=class_.strip().lower(),
        order=order.strip().lower(),
        family=family.strip().lower(),
        genus=genus.strip().lower(),
        species=species.strip().lower(),
        common_name=common.strip(),
        raw=label,
    )
