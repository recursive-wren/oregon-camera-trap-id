"""Render an EvaluationResult as JSON-ready data and as a markdown report.

These two pure functions turn the metrics from run_evaluation into the artifacts
the evaluate script writes: a JSON-serializable dict and a markdown string. They
live here, apart from the script, so they can be imported and tested directly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from camera_trap_id.bootstrap import Interval
from camera_trap_id.evaluation import EvaluationResult
from camera_trap_id.markdown import coverage_table, markdown_table
from camera_trap_id.metrics import DetectionReport, median
from camera_trap_id.numeric import safe_div


def _interval_json(interval: Interval | None) -> dict[str, float] | None:
    if interval is None:
        return None
    return {"point": interval.point, "low": interval.low, "high": interval.high}


def _detection_lines(d: DetectionReport) -> list[str]:
    """The precision/recall/f1 line and the raw tp/fp/fn/tn line, shared by the renderers."""
    return [
        f"Precision {d.precision:.3f}, recall {d.recall:.3f}, f1 {d.f1:.3f}.",
        f"tp={d.tp} fp={d.fp} fn={d.fn} tn={d.tn}.",
    ]


def write_report(path: str | Path, text: str) -> Path:
    """Write `text` to `path`, creating parent directories first. Returns the path written."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    return out


def _ranked_unmapped(result: EvaluationResult) -> list[tuple[str, int]]:
    """SpeciesNet labels that did not map to an Oregon category, most frequent first."""
    return sorted(result.unmapped_labels.items(), key=lambda kv: kv[1], reverse=True)


def to_json(result: EvaluationResult) -> dict[str, Any]:
    c = result.classification
    d = result.detection
    return {
        "n_evaluated": result.n_evaluated,
        "n_unmatched": result.n_unmatched,
        "n_unmapped": result.n_unmapped,
        "n_abstained": result.n_abstained,
        "n_committed": result.n_committed,
        "committed_accuracy": result.committed_accuracy,
        "n_multi_species": result.n_multi_species,
        "single_species_accuracy": result.single_species_accuracy,
        "accuracy_ci": _interval_json(result.accuracy_ci),
        "macro_f1_ci": _interval_json(result.macro_f1_ci),
        "confidence_curve": [
            {"threshold": p.threshold, "coverage": p.coverage, "accuracy": p.accuracy, "n": p.n}
            for p in result.confidence_curve
        ],
        "unmapped_labels": dict(_ranked_unmapped(result)),
        "classification": {
            "n": c.n,
            "accuracy": c.accuracy,
            "macro_f1": c.macro_f1,
            "weighted_f1": c.weighted_f1,
            "per_class": [
                {
                    "label": m.label,
                    "precision": m.precision,
                    "recall": m.recall,
                    "f1": m.f1,
                    "support": m.support,
                }
                for m in c.per_class
            ],
            "confusion": [[t, p, n] for (t, p), n in sorted(c.confusion.items())],
        },
        "detection": {
            "tp": d.tp,
            "fp": d.fp,
            "fn": d.fn,
            "tn": d.tn,
            "precision": d.precision,
            "recall": d.recall,
            "f1": d.f1,
        },
        "calibration": {
            "ece": result.calibration.ece,
            "mce": result.calibration.mce,
            "bins": [
                {
                    "lower": b.lower,
                    "upper": b.upper,
                    "count": b.count,
                    "confidence": b.confidence,
                    "accuracy": b.accuracy,
                }
                for b in result.calibration.bins
            ],
        }
        if result.calibration
        else None,
    }


def to_markdown(result: EvaluationResult, top: int = 50, manifest: str | None = None) -> str:
    c = result.classification
    d = result.detection
    lines = [
        "# Evaluation",
        "",
        f"Evaluated {result.n_evaluated} test images.",
        f"Unmatched to metadata: {result.n_unmatched}. Unmapped predictions: {result.n_unmapped}.",
    ]
    if manifest:
        lines += ["", manifest]
    # Mirror the guard in the detection section: the "empties lift it" note is only true
    # on a split that holds empties. On an animal-only split (the site-disjoint one) it
    # would contradict the same report, which states 0 empties below.
    if d.tn + d.fp > 0:
        frame_note = (
            f"over all {result.n_evaluated} frames, empty frames included "
            "(the easy class, which lifts it)"
        )
    else:
        frame_note = (
            f"over all {result.n_evaluated} animal frames (this split holds no empty frames)"
        )
    lines += [
        "",
        "## Species classification",
        f"End-to-end accuracy {c.accuracy:.3f} {frame_note}; macro F1 {c.macro_f1:.3f}, "
        f"weighted F1 {c.weighted_f1:.3f}, unmapped counts as a miss.",
    ]
    if result.accuracy_ci and result.macro_f1_ci:
        acc, mf1 = result.accuracy_ci, result.macro_f1_ci
        lines.append(
            f"95% CI (site bootstrap): accuracy [{acc.low:.3f}, {acc.high:.3f}], "
            f"macro F1 [{mf1.low:.3f}, {mf1.high:.3f}]."
        )
    lines += [
        f"SpeciesNet committed a usable Oregon label on {result.n_committed} of "
        f"{result.n_evaluated} frames; accuracy on those {result.committed_accuracy:.3f}.",
        f"Abstained or rolled up past a usable label: {result.n_unmapped}.",
    ]
    if result.n_multi_species:
        lines.append(
            f"{result.n_multi_species} test frames hold more than one species; a prediction "
            f"counts as correct if it names any present, and single-species accuracy on the "
            f"rest is {result.single_species_accuracy:.3f}."
        )
    else:
        lines.append(
            "No test frame holds more than one species, so the figure above is already the "
            "per-frame species accuracy."
        )
    lines += [""]
    per_class = sorted(c.per_class, key=lambda m: m.support, reverse=True)[:top]
    lines += markdown_table(
        ["category", "precision", "recall", "f1", "support"],
        (
            [m.label, f"{m.precision:.3f}", f"{m.recall:.3f}", f"{m.f1:.3f}", str(m.support)]
            for m in per_class
        ),
    )
    lines += [
        "",
        "## Confidence and coverage",
        "Raise the prediction-score cutoff to auto-accept fewer frames at higher",
        "accuracy. Coverage is the fraction of frames auto-accepted; the rest go to",
        "human review.",
        "",
    ]
    lines += coverage_table(result.confidence_curve)
    if result.calibration:
        cal = result.calibration
        lines += [
            "",
            "## Calibration",
            f"Expected calibration error {cal.ece:.3f}, max {cal.mce:.3f}. A calibrated "
            f"score of 0.9 means right about 90 percent of the time.",
            "",
        ]
        lines += markdown_table(
            ["confidence bin", "n", "mean confidence", "accuracy"],
            (
                [
                    f"{b.lower:.1f}-{b.upper:.1f}",
                    str(b.count),
                    f"{b.confidence:.3f}",
                    f"{b.accuracy:.3f}",
                ]
                for b in cal.bins
                if b.count
            ),
        )
    lines += ["", "## Empty vs animal detection"]
    if d.tn + d.fp == 0:
        lines.append(
            f"This test split holds no empty frames ({d.tp + d.fn} animals, 0 empties), so "
            "empty-versus-animal detection is not measurable on it. Empty-filtering is a "
            "frozen-detector property; it is measured on a split that contains empties instead."
        )
    else:
        lines += _detection_lines(d)
    lines += [
        "",
        "## Top unmapped predictions",
        "SpeciesNet labels that did not map to an Oregon category. Taxa here are",
        "mapping gaps to close; 'animal' and 'no cv result' are genuine abstentions.",
        "",
    ]
    ranked_unmapped = _ranked_unmapped(result)
    lines += markdown_table(
        ["speciesnet label", "count"],
        ([name, str(count)] for name, count in ranked_unmapped[:top]),
    )
    lines.append("")
    return "\n".join(lines)


def detection_to_markdown(result: EvaluationResult, manifest: str | None = None) -> str:
    """Render the empty-vs-animal detection metric on its own, for the full image set.

    Species classification over empty frames is meaningless, so the full-set evaluation
    is reported here as the detection block alone: the detector's first job, dropping
    empty frames before the regional head runs, scored over every frame. The site-disjoint
    species split is animal-only, so this is the one place the empty filter is measurable.
    The caveat is baked into the artifact so the number cannot be read without it.
    """
    d = result.detection
    n = d.tp + d.fp + d.fn + d.tn
    animals, empties = d.tp + d.fn, d.tn + d.fp
    lines = [
        "# Empty vs animal detection (full set)",
        "",
        f"Scored over all {n} frames ({animals} animals, {empties} empties): the "
        "detector's first job, dropping empty frames before the regional head runs. The "
        "site-disjoint species split is animal-only by construction: its crops come only from "
        "ground-truth animal boxes, so an empty frame yields no crop and cannot enter that "
        "split. The dataset's empties are also at physically separate deployments: "
        "`make check-empty-split` confirms no camera or site holds both empty and animal "
        "frames, so the empty filter is a clean cross-site figure, measured here on the full "
        "set rather than on that split.",
        "",
        "Read it for what it is. This separates animal-site frames from empty-only-site "
        "frames; it does not measure the harder within-camera case (a wind trigger, then "
        "later an animal at the identical background). MegaDetector is used as-is, frozen, "
        "and this is a cross-site figure, not a held-out deployment. Positives are animal "
        "frames: precision is the share of animal-flagged frames that hold an animal, recall "
        "the share of animals the detector found.",
    ]
    if manifest:
        lines += ["", manifest]
    lines += ["", *_detection_lines(d), ""]
    return "\n".join(lines)


def end_to_end_markdown(
    n_total: int,
    n_found: int,
    n_correct: int,
    macro_f1: float,
    by_support: list[tuple[str, int, int, int]] | None = None,
    manifest: str | None = None,
) -> str:
    """Render the animal-stream end-to-end number: detector recall folded into the head.

    n_total is every animal crop in the held-out test set; n_found is how many a detector box
    localized (IoU threshold); n_correct is how many of those the head then named right; macro_f1
    is the end-to-end macro-F1 (detector misses scored as recall misses). The animals the detector
    misses count as errors, which the classification headline sets aside. by_support rows are
    (bucket, total, found, correct). The scope limit (empties unmeasurable here) is written into
    the artifact so the number cannot be read without it.
    """
    recall = safe_div(n_found, n_total)
    found_acc = safe_div(n_correct, n_found)
    e2e = safe_div(n_correct, n_total)
    missed = n_total - n_found
    lines = [
        "# End-to-end species ID on the animal stream",
        "",
        f"Of the {n_total} animal crops in the held-out test set, a detector box localized "
        f"{n_found} (recall {recall:.3f}); the head then named {n_correct} of those right "
        f"({found_acc:.3f} on the found animals), so the detector-plus-head pipeline identifies "
        f"{e2e:.3f} of test animals end to end, with end-to-end macro-F1 {macro_f1:.3f}. That "
        f"sits below the head's localized numbers because the {missed} animals the detector never "
        "boxes count here as misses, where the classification headline sets them aside "
        "(results/detector_boxes.md).",
        "",
        "This is the animal stream only. Within-camera empty rejection is not in this number: "
        "the held-out test sites hold no empty frames (results/detection.md), so the pipeline's "
        "behaviour on the wind-triggered empties that dominate a real deployment is unmeasured "
        "here. The classification term uses the head on ground-truth crops; its detector-box "
        "accuracy equals its ground-truth-box accuracy on the by-station split "
        "(results/detector_boxes.md), a per-crop shift taken to carry to this cell-level split, "
        "so the box shift is folded in.",
    ]
    if by_support:
        lines += ["", "End to end by training support:"]
        lines += markdown_table(
            ["support", "test animals", "detector recall", "end-to-end accuracy"],
            (
                [b, str(t), f"{f / t:.3f}" if t else "n/a", f"{c / t:.3f}" if t else "n/a"]
                for b, t, f, c in by_support
            ),
        )
    if manifest:
        lines += ["", manifest]
    lines.append("")
    return "\n".join(lines)


def sequences_markdown(
    n_crops: int,
    n_events: int,
    crops_per_event: float,
    timed: int,
    gap_minutes: int,
    per_crop_accuracy: float,
    per_crop_macro_f1: float,
    per_event_accuracy: float,
    per_event_macro_f1: float,
    manifest: str | None = None,
) -> str:
    """Render the burst (detection-event) aggregation: one soft-voted call per burst.

    Bursts are reconstructed from each crop's location and timestamp (no species label, so the
    grouping cannot leak the answer) and the head's calibrated per-crop probabilities are
    averaged over each burst. Every number comes from the caller, so the table cannot drift
    from the run that produced it.
    """
    acc_lift = (per_event_accuracy - per_crop_accuracy) * 100
    f1_lift = (per_event_macro_f1 - per_crop_macro_f1) * 100
    lines = [
        "# Sequence (burst) aggregation",
        "",
        "Camera traps fire bursts, so the same animal spans several frames. A common "
        "accuracy lever is to soft-vote a classifier's per-crop probabilities across a burst "
        "and commit one call per burst. This dataset has no sequence-id field, so bursts are "
        "reconstructed from each crop's location and timestamp: detections at the same location "
        f"within a {gap_minutes}-minute gap are one burst. The grouping uses no species label, "
        "not the true one, which would leak the answer into the burst boundaries, and not the "
        "predicted one, which would be a no-op. Location and time is all it uses, the way a "
        f"detector alone groups at deployment, and {timed} of {n_crops} test crops carried a "
        "timestamp.",
        "",
        "The probabilities are the head's calibrated (temperature-scaled) scores, the same "
        "surface the coverage table thresholds on, so the burst vote and the operating point "
        "agree.",
        "",
    ]
    lines += markdown_table(
        ["unit", "count", "accuracy", "macro F1"],
        [
            [
                "per crop",
                f"{n_crops} crops",
                f"{per_crop_accuracy:.3f}",
                f"{per_crop_macro_f1:.3f}",
            ],
            [
                "per burst",
                f"{n_events} bursts",
                f"{per_event_accuracy:.3f}",
                f"{per_event_macro_f1:.3f}",
            ],
        ],
    )
    lines += [
        "",
        f"The bursts average {crops_per_event:.2f} crops, and aggregating them moves accuracy "
        f"by {acc_lift:+.1f} points and macro F1 by {f1_lift:+.1f} (from the unrounded scores), "
        "the useful direction: a burst outvotes a single shaky crop. Because the grouping is "
        "label-free, the lift is the burst structure doing the work, not boundaries keyed to "
        "the answer.",
    ]
    if manifest:
        lines += ["", manifest]
    lines.append("")
    return "\n".join(lines)


def _band(values: list[float]) -> tuple[float, float, float]:
    """(median, min, max) of a list of draws, for a split-seed sweep band.

    Uses the shared median (camera_trap_id.metrics.median), which averages the two middle
    draws for an even count, so the cell-level sweep's even number of seeds is not biased to
    the upper-middle order statistic.
    """
    ordered = sorted(values)
    return median(values), ordered[0], ordered[-1]


def _middle_90(values: list[float]) -> tuple[float, float]:
    """The 5th and 95th percentile of a list of draws (the middle-90% band)."""
    ordered = sorted(values)
    n = len(ordered)
    return ordered[int(0.05 * n)], ordered[min(n - 1, int(0.95 * n))]


def split_variance_markdown(
    cell_accuracies: list[float],
    cell_macro_f1s: list[float],
    station_accuracies: list[float],
    station_macro_f1s: list[float],
    headline_seed: int,
    test_fraction: float,
    manifest: str | None = None,
) -> str:
    """Render the split-seed sweep: how the headline moves when different sites land in test.

    cell_* are the cell-level draws (whole Coast Range cells held out, the headline split);
    station_* are the finer by-station draws (no cell merge). Bands are computed from the passed
    draws so the tables cannot drift from the run, and the headline is read from the cell-level
    sweep at headline_seed, so it equals results/regional.md by construction.
    """
    cell_acc_med, cell_acc_lo, cell_acc_hi = _band(cell_accuracies)
    cell_f1_med, cell_f1_lo, cell_f1_hi = _band(cell_macro_f1s)
    st_acc_med, st_acc_lo, st_acc_hi = _band(station_accuracies)
    st_f1_med, st_f1_lo, st_f1_hi = _band(station_macro_f1s)
    st_acc_p5, st_acc_p95 = _middle_90(station_accuracies)
    st_f1_p5, st_f1_p95 = _middle_90(station_macro_f1s)
    head_acc, head_f1 = cell_accuracies[headline_seed], cell_macro_f1s[headline_seed]
    lines = [
        "# Split-seed variance (which sites land in test)",
        "",
        "The headline holds out whole sites, and for the Oregon Coast Range whole sampling "
        "cells. The 95% CIs in results/regional.md and results/sites.md are bootstraps on one "
        "such split; this sweep answers the other question a deployer asks, how far the headline "
        "moves when a different set of cells is held out. It re-splits the cached embeddings "
        "across seeds under the same site-disjoint rule, refits the linear head each time, and "
        "reports how far accuracy and macro-F1 move. CPU only, no re-embedding.",
        "",
        "## The headline band: cell-level draws",
        "",
        f"{len(cell_accuracies)} cell-level draws (`split_sweep.py --by-stem --merge-cell`, "
        f"seeds 0-{len(cell_accuracies) - 1}; whole Coast Range cells and whole sites elsewhere "
        "held out):",
        "",
    ]
    lines += markdown_table(
        ["metric", "median", f"range ({len(cell_accuracies)} draws)"],
        [
            ["accuracy", f"{cell_acc_med:.3f}", f"[{cell_acc_lo:.3f}, {cell_acc_hi:.3f}]"],
            ["macro F1", f"{cell_f1_med:.3f}", f"[{cell_f1_lo:.3f}, {cell_f1_hi:.3f}]"],
        ],
    )
    lines += [
        "",
        f"The reported headline is seed {headline_seed}, {head_acc:.3f} accuracy and "
        f"{head_f1:.3f} macro-F1 (results/regional.md). Read the across-draw band as the spread "
        "to expect when a different set of cells lands in test; it is wider than the by-station "
        "bootstrap (results/sites.md) because clustering by cell stops counting the "
        "four-to-five correlated points per Coast Range cell as independent draws.",
        "",
        "## The finer by-station sweep",
        "",
        f"The same sweep at by-station granularity (no cell merge), {len(station_accuracies)} "
        f"site-disjoint splits (test_fraction {test_fraction:g}):",
        "",
    ]
    lines += markdown_table(
        ["metric", "median", "range", "middle 90%"],
        [
            [
                "accuracy",
                f"{st_acc_med:.3f}",
                f"[{st_acc_lo:.3f}, {st_acc_hi:.3f}]",
                f"[{st_acc_p5:.3f}, {st_acc_p95:.3f}]",
            ],
            [
                "macro F1",
                f"{st_f1_med:.3f}",
                f"[{st_f1_lo:.3f}, {st_f1_hi:.3f}]",
                f"[{st_f1_p5:.3f}, {st_f1_p95:.3f}]",
            ],
        ],
    )
    lines += [
        "",
        f"The by-station median ({st_acc_med:.3f} / {st_f1_med:.3f}) sits just above the "
        f"cell-level median ({cell_acc_med:.3f} / {cell_f1_med:.3f}): holding out whole cells "
        "instead of whole stations costs almost nothing on the point estimate, the small "
        "residual spatial-proximity advantage the by-station split still had. So the point "
        "estimate is stable across the cell-versus-station choice; what the cell treatment changes "
        "is the width of the interval, not the number it sits around.",
        "",
        "Reproduce with `python scripts/split_sweep.py --by-stem --merge-cell` (cell-level) and "
        "`--by-stem` (by-station); CPU, needs the crops manifest and the embeddings cache.",
    ]
    if manifest:
        lines += ["", manifest]
    lines.append("")
    return "\n".join(lines)
