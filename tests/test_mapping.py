"""Tests for mapping SpeciesNet labels to Oregon categories.

SpeciesNet stores the genus and the species epithet in separate fields (e.g. genus
"odocoileus", species "hemionus"), so these fixtures use that real shape.
"""

from camera_trap_id.labels import parse_species_label
from camera_trap_id.mapping import map_label

DEER = "u;mammalia;artiodactyla;cervidae;odocoileus;hemionus;mule deer"
COUGAR = "u;mammalia;carnivora;felidae;puma;concolor;cougar"
COYOTE = "u;mammalia;carnivora;canidae;canis;latrans;coyote"
VARIED_THRUSH = "u;aves;passeriformes;turdidae;ixoreus;naevius;varied thrush"
BLANK = "u;;;;;;blank"
CATHARUS = "u;aves;passeriformes;turdidae;catharus;;thrush"
RABBIT = "u;mammalia;lagomorpha;leporidae;sylvilagus;bachmani;brush rabbit"
RAVEN = "u;aves;passeriformes;corvidae;corvus;corax;common raven"
SHREW = "u;mammalia;eulipotyphla;soricidae;sorex;vagrans;vagrant shrew"
CERVUS = "u;mammalia;cetartiodactyla;cervidae;cervus;;cervus species"
ANIMAL = "u;;;;;;animal"
NO_CV = "u;no cv result;no cv result;no cv result;no cv result;no cv result;no cv result"
BEAR_FAMILY = "u;mammalia;carnivora;ursidae;;;bear family"
LAGOMORPHA = "u;mammalia;lagomorpha;;;;lagomorpha order"
GARTER_SNAKE = "u;reptilia;squamata;colubridae;thamnophis;sirtalis;common garter snake"
RED_LEGGED_FROG = "u;amphibia;anura;ranidae;rana;aurora;northern red-legged frog"
GROUND_BEETLE = "u;insecta;coleoptera;carabidae;;;ground beetle"
INVERTEBRATE = "u;arthropoda;;;;;invertebrate"


def _map(label: str):
    return map_label(parse_species_label(label))


def test_binomial_from_genus_and_epithet():
    # The binomial is genus + epithet; both mammals and birds must map this way.
    assert _map(DEER) == "black-tailed deer"
    assert _map(COUGAR) == "cougar"
    assert _map(COYOTE) == "coyote"
    assert _map(VARIED_THRUSH) == "varied thrush"


def test_blank_maps_to_empty():
    assert _map(BLANK) == "empty"


def test_genus_rollup():
    assert _map(CATHARUS) == "catharus species"


def test_regional_genus_rollup_to_species():
    assert _map(CERVUS) == "roosevelt elk"


def test_family_rollup():
    assert _map(RABBIT) == "leporidae family"


def test_class_fallback_for_other_bird():
    # A bird not in the table falls through to the coarse "other bird".
    assert _map(RAVEN) == "other bird"


def test_unmapped_returns_none():
    assert _map(SHREW) is None


def test_non_result_tokens_unmapped():
    assert _map(ANIMAL) is None
    assert _map(NO_CV) is None


def test_region_unambiguous_family_and_order_rollups():
    assert _map(BEAR_FAMILY) == "black bear"
    assert _map(LAGOMORPHA) == "leporidae family"


def test_class_fallback_for_reptile_and_amphibian():
    # Herps are not in the per-taxon table, so both roll up to one coarse class.
    assert _map(GARTER_SNAKE) == "reptile or amphibian"
    assert _map(RED_LEGGED_FROG) == "reptile or amphibian"


def test_class_fallback_for_invertebrates():
    # An insect by class, and the generic "invertebrate" token by common name.
    assert _map(GROUND_BEETLE) == "invertebrate"
    assert _map(INVERTEBRATE) == "invertebrate"
