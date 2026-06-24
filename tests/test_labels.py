"""Tests for SpeciesNet label parsing."""

from camera_trap_id.labels import parse_species_label

DEER = "uuid-1;mammalia;artiodactyla;cervidae;odocoileus;hemionus;mule deer"
GENUS = "uuid-2;mammalia;artiodactyla;cervidae;odocoileus;;deer"
BLANK = "uuid-b;;;;;;blank"
VEHICLE = "uuid-v;;;;;;vehicle"
HUMAN = "uuid-h;mammalia;primates;hominidae;homo;sapiens;human"
ANIMAL = "uuid-a;;;;;;animal"
# SpeciesNet fills every field of the no-result token with the same string.
NO_CV = "uuid-n;no cv result;no cv result;no cv result;no cv result;no cv result;no cv result"
# A real genus rollup as SpeciesNet emits it: genus filled, species empty.
CERVUS = "uuid-c;mammalia;cetartiodactyla;cervidae;cervus;;cervus species"


def test_species_label():
    lab = parse_species_label(DEER)
    assert lab.rank == "species"
    assert lab.common_name == "mule deer"
    assert lab.is_animal
    assert not lab.is_blank
    assert not lab.is_human


def test_genus_rollup():
    lab = parse_species_label(GENUS)
    assert lab.rank == "genus"
    assert lab.is_animal


def test_blank():
    lab = parse_species_label(BLANK)
    assert lab.is_blank
    assert lab.rank == "blank"
    assert not lab.is_animal


def test_vehicle():
    lab = parse_species_label(VEHICLE)
    assert lab.is_vehicle
    assert not lab.is_animal


def test_human_is_not_counted_as_animal():
    lab = parse_species_label(HUMAN)
    assert lab.is_human
    assert not lab.is_animal
    assert lab.rank == "species"


def test_bare_token():
    lab = parse_species_label("blank")
    assert lab.is_blank


def test_binomial_joins_genus_and_epithet():
    assert parse_species_label(DEER).binomial == "odocoileus hemionus"
    assert parse_species_label(BLANK).binomial == ""


def test_animal_token_is_animal():
    lab = parse_species_label(ANIMAL)
    assert lab.rank == "animal"
    assert lab.is_animal
    assert not lab.is_blank


def test_no_cv_result_is_special_not_species():
    lab = parse_species_label(NO_CV)
    assert lab.rank == "no_cv_result"
    assert not lab.is_animal
    assert not lab.is_blank


def test_real_genus_rollup():
    lab = parse_species_label(CERVUS)
    assert lab.rank == "genus"
    assert lab.genus == "cervus"
    assert lab.is_animal


def test_short_label_pads_missing_fields_at_the_end():
    # Fewer than 7 semicolon parts: the present fields fill from the front (uuid, class, order)
    # and the rest, including the common name, are padded empty. Pins the labels.py fallback.
    lab = parse_species_label("uuid-x;mammalia;rodentia")
    assert lab.class_ == "mammalia"
    assert lab.order == "rodentia"
    assert lab.family == "" and lab.species == "" and lab.common_name == ""
    assert lab.rank == "order"


def test_overlong_label_keeps_the_first_seven_fields():
    # More than 7 parts: keep the first seven, so a stray trailing field is dropped and the
    # common name stays field seven. Pins the labels.py fallback.
    lab = parse_species_label("u;mammalia;carnivora;canidae;canis;latrans;coyote;extra;more")
    assert lab.common_name == "coyote"
    assert lab.species == "latrans"
    assert lab.rank == "species"
