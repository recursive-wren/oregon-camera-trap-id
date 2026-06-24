"""Tests for the fair head-versus-SpeciesNet comparison helpers."""

from camera_trap_id.fair_comparison import expressible_labels, fair_pairs


def test_expressible_labels_excludes_labels_with_no_mapping_target():
    expressible = expressible_labels()
    # Categories the mapping can reach (a scientific, genus, family, or class target):
    for label in ["roosevelt elk", "leporidae family", "catharus species", "other bird", "marten"]:
        assert label in expressible
    # Categories with no mapping target: the lumped functional group, owls, bats.
    for label in ["small mammal", "strigidae family", "bat species"]:
        assert label not in expressible
    assert "empty" not in expressible  # not an animal label


def test_fair_pairs_keeps_expressible_truths_and_counts_the_rest():
    expressible = {"roosevelt elk", "black bear"}
    crops = [
        ("roosevelt elk", "roosevelt elk", "roosevelt elk"),  # both right
        ("black bear", "black bear", "unmapped"),  # head right, SpeciesNet abstained
        ("small mammal", "neotoma species", "unmapped"),  # inexpressible true label, dropped
        ("small mammal", "small mammal", "unmapped"),  # inexpressible true label, dropped
    ]
    head_pairs, speciesnet_pairs, excluded = fair_pairs(crops, expressible)
    assert head_pairs == [("roosevelt elk", "roosevelt elk"), ("black bear", "black bear")]
    assert speciesnet_pairs == [("roosevelt elk", "roosevelt elk"), ("black bear", "unmapped")]
    assert excluded == {"small mammal": 2}  # the same crops drop from both sides, counted
