"""Tests for the held-out evaluation orchestration."""

from camera_trap_id.dataset import ImageEntry
from camera_trap_id.evaluation import _resolve_label, run_evaluation
from camera_trap_id.labels import parse_species_label
from camera_trap_id.mapping import UNMAPPED
from camera_trap_id.records import DetectionRecord
from camera_trap_id.splits import Split

DEER = "u;mammalia;artiodactyla;cervidae;odocoileus;hemionus;mule deer"
BLANK = "u;;;;;;blank"
SHREW = "u;mammalia;eulipotyphla;soricidae;sorex;vagrans;vagrant shrew"
ELK_GENUS = "u;mammalia;cetartiodactyla;cervidae;cervus;;cervus species"
COYOTE = "u;mammalia;carnivora;canidae;canis;latrans;coyote"
COUGAR = "u;mammalia;carnivora;felidae;puma;concolor;cougar"


def _entries():
    return [
        ImageEntry("1", "L1/A.jpg", "L1", "2019-06-01 05:00:00", "s1", 0, ["black-tailed deer"], 1),
        ImageEntry("2", "L2/C.jpg", "L2", "2019-06-02 22:00:00", "s2", 0, ["empty"], 0),
        ImageEntry("3", "L3/D.jpg", "L3", "2019-06-03 18:00:00", "s3", 0, ["small mammal"], 1),
    ]


def _records():
    return [
        DetectionRecord(
            filepath="root/L1/A.jpg",
            is_empty=False,
            is_failure=False,
            common_name="mule deer",
            rank="species",
            score=0.9,
            label=parse_species_label(DEER),
            n_detections=1,
            boxes=[[0, 0, 1, 1]],
        ),
        DetectionRecord(
            filepath="root/L2/C.jpg",
            is_empty=True,
            is_failure=False,
            common_name="blank",
            rank="blank",
            score=0.99,
            label=parse_species_label(BLANK),
            n_detections=0,
            boxes=[],
        ),
        DetectionRecord(
            filepath="root/L3/D.jpg",
            is_empty=False,
            is_failure=False,
            common_name="shrew",
            rank="species",
            score=0.5,
            label=parse_species_label(SHREW),
            n_detections=1,
            boxes=[[0, 0, 1, 1]],
        ),
    ]


def test_evaluate_all_when_no_split():
    result = run_evaluation(_records(), _entries(), split=None, images_root="root")
    assert result.n_evaluated == 3
    assert result.n_unmapped == 1  # the shrew is not in the mapping yet
    assert result.unmapped_labels == {"vagrant shrew": 1}
    assert abs(result.classification.accuracy - 2 / 3) < 1e-9
    # The deer and the empty both committed and are correct; the shrew is unmapped.
    assert result.n_committed == 2
    assert result.committed_accuracy == 1.0
    assert result.detection.tp == 2
    assert result.detection.tn == 1


def test_split_restricts_to_test_locations():
    split = Split(train_locations=["L2", "L3"], test_locations=["L1"])
    result = run_evaluation(_records(), _entries(), split=split, images_root="root")
    assert result.n_evaluated == 1


def test_bootstrap_cis_are_off_by_default():
    result = run_evaluation(_records(), _entries(), split=None, images_root="root")
    assert result.accuracy_ci is None
    assert result.macro_f1_ci is None


def test_bootstrap_cis_when_requested():
    result = run_evaluation(_records(), _entries(), split=None, images_root="root", n_bootstrap=200)
    assert result.accuracy_ci is not None
    assert result.macro_f1_ci is not None
    assert abs(result.accuracy_ci.point - result.classification.accuracy) < 1e-9
    assert result.accuracy_ci.low <= result.accuracy_ci.point <= result.accuracy_ci.high


def test_confidence_curve_at_zero_threshold_matches_committed():
    result = run_evaluation(_records(), _entries(), split=None, images_root="root")
    point = result.confidence_curve[0]
    assert point.threshold == 0.0
    assert point.n == result.n_committed
    assert abs(point.coverage - result.n_committed / result.n_evaluated) < 1e-9
    assert point.accuracy == result.committed_accuracy


def test_record_without_a_matching_image_is_counted_unmatched():
    extra = DetectionRecord(
        filepath="root/L9/missing.jpg",  # no entry in the index has this path
        is_empty=False,
        is_failure=False,
        common_name="mule deer",
        rank="species",
        score=0.8,
        label=parse_species_label(DEER),
        n_detections=1,
        boxes=[[0, 0, 1, 1]],
    )
    result = run_evaluation(_records() + [extra], _entries(), split=None, images_root="root")
    assert result.n_unmatched == 1
    assert result.n_evaluated == 3  # the unmatched record is not scored


def test_animal_named_above_species_rank_is_an_abstention():
    entries = _entries() + [
        ImageEntry("4", "L4/E.jpg", "L4", "2019-06-04 12:00:00", "s4", 0, ["black-tailed deer"], 1)
    ]
    genus_only = DetectionRecord(
        filepath="root/L4/E.jpg",
        is_empty=False,
        is_failure=False,
        common_name="cervus species",
        rank="genus",  # named only to genus, not species
        score=0.7,
        label=parse_species_label(ELK_GENUS),
        n_detections=1,
        boxes=[[0, 0, 1, 1]],
    )
    result = run_evaluation(_records() + [genus_only], entries, split=None, images_root="root")
    assert result.n_abstained == 1


def _multi_species_entries():
    return [ImageEntry("M", "L1/M.jpg", "L1", None, None, 0, ["black-tailed deer", "coyote"])]


def _record(filepath, label, common_name):
    return DetectionRecord(
        filepath=filepath,
        is_empty=False,
        is_failure=False,
        common_name=common_name,
        rank="species",
        score=0.9,
        label=parse_species_label(label),
        n_detections=1,
        boxes=[[0, 0, 1, 1]],
    )


def test_multi_species_credits_any_present_species():
    # A deer-and-coyote frame: the model says coyote, which is present, so it counts
    # as correct even though "black-tailed deer" sorts first.
    rec = _record("root/L1/M.jpg", COYOTE, "coyote")
    result = run_evaluation([rec], _multi_species_entries(), split=None, images_root="root")
    assert result.n_evaluated == 1
    assert result.n_multi_species == 1
    assert result.classification.accuracy == 1.0
    assert result.classification.confusion[("coyote", "coyote")] == 1


def test_multi_species_miss_charges_the_first_species():
    # The model names cougar, which is not in the frame, so it is a miss charged to
    # the first present species by name.
    rec = _record("root/L1/M.jpg", COUGAR, "cougar")
    result = run_evaluation([rec], _multi_species_entries(), split=None, images_root="root")
    assert result.classification.accuracy == 0.0
    assert result.classification.confusion[("black-tailed deer", "cougar")] == 1


def test_single_species_accuracy_excludes_multi_species_frames():
    entries = [
        ImageEntry("1", "L1/A.jpg", "L1", None, None, 0, ["black-tailed deer"]),
        ImageEntry("2", "L1/B.jpg", "L1", None, None, 0, ["coyote"]),
        ImageEntry("3", "L2/C.jpg", "L2", None, None, 0, ["black-tailed deer", "coyote"]),
    ]
    records = [
        _record("root/L1/A.jpg", DEER, "mule deer"),  # single, correct
        _record("root/L1/B.jpg", COUGAR, "cougar"),  # single, wrong
        _record("root/L2/C.jpg", COYOTE, "coyote"),  # multi, correct via any-match
    ]
    result = run_evaluation(records, entries, split=None, images_root="root")
    assert result.n_multi_species == 1
    assert result.single_species_accuracy == 0.5  # 1 of the 2 single-species frames
    assert abs(result.classification.accuracy - 2 / 3) < 1e-9


def test_resolve_label_mapped_hit_commits_with_score():
    true, predicted, unmapped_name, score = _resolve_label(_records()[0], _entries()[0])
    assert unmapped_name is None
    assert score == 0.9
    assert predicted in _entries()[0].species  # credited against a present species
    assert true == predicted


def test_resolve_label_unmapped_tallies_name_and_does_not_commit():
    true, predicted, unmapped_name, score = _resolve_label(_records()[2], _entries()[2])
    assert predicted == UNMAPPED
    assert unmapped_name == "vagrant shrew"
    assert score is None
    assert true == "small mammal"  # charged to the first present species by name


def test_resolve_label_credits_any_present_species():
    rec = _record("root/L1/M.jpg", COYOTE, "coyote")
    true, predicted, unmapped_name, score = _resolve_label(rec, _multi_species_entries()[0])
    assert (true, predicted) == ("coyote", "coyote")
    assert unmapped_name is None
    assert score == 0.9
