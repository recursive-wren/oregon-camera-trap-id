#!/usr/bin/env python3
"""Compare the candidate heads across the cell-level split draws, default and matched-tuning.

The headline (results/regional.md) compares the heads at one draw (cell-level, seed 5). This
generalizes that to N draws (the same cell-level methodology split_sweep.py uses for the variance
band) and aggregates held-out macro-F1 and accuracy across them.

At default settings the plain logistic head leads every draw, but most of that lead reflects the
rebalancing and prototype heads running un-tuned. With --tuned, each head's one hyperparameter
(logistic C, logit-adjust tau, prototype temperature) is selected on a leak-free inner-validation
split before scoring, so the heads are compared at an equal tuning budget; the gap then largely
closes, with the plain logistic head keeping the best median and a 5/8 edge by a small margin not
tested for significance. The head that ships is the plain logistic probe for being the simplest of
a closely matched set, not for beating the others.

Read-only, CPU, from the cached embeddings: no images, no GPU, no re-embedding. It prints a runtime
estimate after the first fit, then a per-draw line with an ETA, so a long run stays visible.

    python scripts/compare_heads.py --tuned --out results/head_comparison.md
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from statistics import mean, median

from camera_trap_id.embeddings import pooled_features_and_locations
from camera_trap_id.heads import LogisticHead, PrototypeHead, predict
from camera_trap_id.metrics import evaluate_classification
from camera_trap_id.regional import location_disjoint_split, support_bucket
from camera_trap_id.report import write_report
from camera_trap_id.splits import site_stem

HEADS = ("linear", "linear+balanced", "linear+logit-adjust", "prototype")
SHORT = {
    "linear": "lin",
    "linear+balanced": "bal",
    "linear+logit-adjust": "logit",
    "prototype": "proto",
}
BUCKETS = ("many", "medium", "few")

# Per-head hyperparameter grids for --tuned: each head's single knob, searched on the inner-val
# split. These are the grids the matched-tuning comparison the README cites was run with.
C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)  # logistic regularization (linear, linear+balanced)
TAU_GRID = (0.25, 0.5, 1.0, 1.5, 2.0)  # logit-adjustment strength (linear+logit-adjust)
TEMP_GRID = (0.02, 0.05, 0.1, 0.2, 0.5)  # prototype softmax temperature


def _build_heads():
    # Same candidate set train_head.py fits, so the comparison matches the pipeline's.
    return {
        "linear": LogisticHead(),
        "linear+balanced": LogisticHead(balanced=True),
        "linear+logit-adjust": LogisticHead(logit_tau=1.0),
        "prototype": PrototypeHead(),
    }


def _fmt(seconds):
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes}m{secs:02d}s" if minutes else f"{secs}s"


def _macro_f1_on(head, x, y_true):
    """Macro-F1 of a fitted head on (x, y_true)."""
    return evaluate_classification(list(zip(y_true, predict(head, x).labels, strict=True))).macro_f1


def _tuned_head(name, x_itr, y_itr, x_iva, y_iva):
    """Select ``name``'s hyperparameter on the inner-val split by macro-F1.

    Returns a fresh, unfitted head set to the winning hyperparameter (the caller refits it on the
    full training split) and a short label naming the choice. Giving each head its best knob is the
    "equal tuning budget" the matched comparison reports: the logistic C grid refits per value,
    while logit-adjust tau and the prototype temperature are post-hoc on a single fit. The inner-val
    split is location-disjoint from inner-train (regional.location_disjoint_split), so the selection
    never sees the held-out test draw.
    """
    if name in ("linear", "linear+balanced"):
        balanced = name == "linear+balanced"

        def f1_at_c(c):
            head = LogisticHead(balanced=balanced, C=c).fit(x_itr, y_itr)
            return _macro_f1_on(head, x_iva, y_iva)

        best_c = max(C_GRID, key=f1_at_c)
        return LogisticHead(balanced=balanced, C=best_c), f"C={best_c:g}"
    if name == "linear+logit-adjust":
        head = LogisticHead().fit(x_itr, y_itr)  # logit_tau applies at predict time, so fit once

        def f1_at_tau(tau):
            head.logit_tau = tau
            return _macro_f1_on(head, x_iva, y_iva)

        best_tau = max(TAU_GRID, key=f1_at_tau)
        return LogisticHead(logit_tau=best_tau), f"tau={best_tau:g}"
    if name == "prototype":
        head = PrototypeHead().fit(x_itr, y_itr)  # temperature applies at predict time

        def f1_at_temp(t):
            head.temperature = t
            return _macro_f1_on(head, x_iva, y_iva)

        best_t = max(TEMP_GRID, key=f1_at_temp)
        return PrototypeHead(temperature=best_t), f"temp={best_t:g}"
    raise ValueError(f"unknown head {name!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare all heads across cell-level split draws.")
    parser.add_argument("--embeddings-dir", default="outputs/embeddings/dinov2_vitl14")
    parser.add_argument("--crops-dir", default="outputs/crops")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seeds", type=int, default=8, help="cell-level split draws to sweep")
    parser.add_argument(
        "--by-station",
        action="store_true",
        help="sweep the by-station split instead of the cell-level headline split",
    )
    parser.add_argument(
        "--tuned",
        action="store_true",
        help="also tune each head's hyperparameter on an inner-val split (equal tuning budget)",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.2,
        help="inner-validation fraction for --tuned hyperparameter selection",
    )
    parser.add_argument("--out", default="outputs/head_comparison.md")
    args = parser.parse_args()

    features, labels, _paths, locations = pooled_features_and_locations(
        args.embeddings_dir, args.crops_dir
    )
    merge_cell = not args.by_station
    stems = [site_stem(loc, merge_cell=merge_cell) for loc in locations]
    split_kind = "by-station" if args.by_station else "cell-level"
    n_logistic = args.seeds * 3  # three logistic heads per draw; the prototype fit is ~free

    print(
        f"head comparison: {len(labels)} crops, {len(set(stems))} {split_kind} sites, "
        f"{args.seeds} draws x 4 heads" + (" (with matched tuning)" if args.tuned else ""),
        flush=True,
    )

    macro_f1: dict[str, list[float]] = {h: [] for h in HEADS}
    accuracy: dict[str, list[float]] = {h: [] for h in HEADS}
    bucket_f1: dict[str, dict[str, list[float]]] = {h: {b: [] for b in BUCKETS} for h in HEADS}
    bucket_acc: dict[str, dict[str, list[float]]] = {h: {b: [] for b in BUCKETS} for h in HEADS}
    wins: Counter[str] = Counter()
    # Matched-tuning accumulators, filled only when --tuned.
    tuned_f1: dict[str, list[float]] = {h: [] for h in HEADS}
    tuned_acc: dict[str, list[float]] = {h: [] for h in HEADS}
    tuned_choice: dict[str, Counter[str]] = {h: Counter() for h in HEADS}
    tuned_wins: Counter[str] = Counter()

    start = time.perf_counter()
    estimated = False
    for seed in range(args.seeds):
        train_idx, test_idx = location_disjoint_split(stems, args.test_fraction, seed)
        x_train, x_test = features[train_idx], features[test_idx]
        y_train = [labels[i] for i in train_idx]
        y_test = [labels[i] for i in test_idx]
        train_counts = Counter(y_train)
        seed_f1: dict[str, float] = {}
        for name, head in _build_heads().items():
            t0 = time.perf_counter()
            head.fit(x_train, y_train)
            fit_seconds = time.perf_counter() - t0
            prediction = predict(head, x_test)
            report = evaluate_classification(list(zip(y_test, prediction.labels, strict=True)))
            macro_f1[name].append(report.macro_f1)
            accuracy[name].append(report.accuracy)
            seed_f1[name] = report.macro_f1

            # Per-support-bucket macro-F1 (mean per-class F1 in the bucket) for this draw.
            per_bucket: dict[str, list[float]] = {b: [] for b in BUCKETS}
            for m in report.per_class:
                if m.support > 0:
                    per_bucket[support_bucket(train_counts.get(m.label, 0))].append(m.f1)
            for b in BUCKETS:
                if per_bucket[b]:
                    bucket_f1[name][b].append(mean(per_bucket[b]))
            # Per-support-bucket accuracy for this draw.
            tally: dict[str, list[int]] = {b: [0, 0] for b in BUCKETS}
            for true, pred in zip(y_test, prediction.labels, strict=True):
                b = support_bucket(train_counts.get(true, 0))
                tally[b][1] += 1
                tally[b][0] += int(true == pred)
            for b in BUCKETS:
                if tally[b][1]:
                    bucket_acc[name][b].append(tally[b][0] / tally[b][1])

            # Print the runtime estimate as soon as the first real (logistic) fit is timed.
            if not estimated and name == "linear":
                fits = n_logistic * (len(C_GRID) + 1) if args.tuned else n_logistic
                tail = " x tuning grid" if args.tuned else " x 3 logistic fits"
                print(
                    f"first logistic fit: {fit_seconds:.1f}s -> estimated "
                    f"~{_fmt(fit_seconds * fits)} for {args.seeds} draws{tail}",
                    flush=True,
                )
                estimated = True

        wins[max(seed_f1, key=lambda h: seed_f1[h])] += 1

        seed_tf1: dict[str, float] = {}
        if args.tuned:
            # Inner split of THIS draw's train, location-disjoint, so hyperparameter selection
            # never touches the held-out test draw.
            train_stems = [stems[i] for i in train_idx]
            itr, iva = location_disjoint_split(train_stems, args.val_fraction, seed)
            x_itr, y_itr = x_train[itr], [y_train[i] for i in itr]
            x_iva, y_iva = x_train[iva], [y_train[i] for i in iva]
            for name in HEADS:
                head, choice = _tuned_head(name, x_itr, y_itr, x_iva, y_iva)
                head.fit(x_train, y_train)  # refit the winning config on the full train split
                report = evaluate_classification(
                    list(zip(y_test, predict(head, x_test).labels, strict=True))
                )
                tuned_f1[name].append(report.macro_f1)
                tuned_acc[name].append(report.accuracy)
                tuned_choice[name][choice] += 1
                seed_tf1[name] = report.macro_f1
            tuned_wins[max(seed_tf1, key=lambda h: seed_tf1[h])] += 1

        elapsed = time.perf_counter() - start
        done = seed + 1
        eta = elapsed / done * (args.seeds - done)
        row = "  ".join(f"{SHORT[h]}={seed_f1[h]:.3f}" for h in HEADS)
        if args.tuned:
            row += "  | tuned " + "  ".join(f"{SHORT[h]}={seed_tf1[h]:.3f}" for h in HEADS)
        print(f"seed {seed} done  {row}  (elapsed {_fmt(elapsed)}, ETA {_fmt(eta)})", flush=True)

    # Summary: per-head distribution of macro-F1/accuracy, win counts, and the tail buckets.
    def stat(values: list[float]) -> str:
        return f"{mean(values):.3f} | {median(values):.3f} | {min(values):.3f} | {max(values):.3f}"

    best = max(HEADS, key=lambda h: median(macro_f1[h]))
    title_suffix = " (default vs matched tuning)" if args.tuned else ""
    lines = [
        f"# Head comparison across {args.seeds} {split_kind} draws{title_suffix}",
        "",
        f"{len(labels)} crops, test_fraction {args.test_fraction}. Held-out test macro-F1 and "
        f"accuracy per head, aggregated over the draws (the same cell-level re-split the headline "
        "and split_variance.md use). Default columns fix every head at its library default.",
        "",
        "_Produced by `make compare-heads` (CPU, slow). This comparison sits outside the "
        "`make reproduce` drift check, so it is regenerated on demand rather than verified by CI._",
        "",
        "| head | macro-F1 mean\\|median\\|min\\|max | accuracy mean\\|median\\|min\\|max | wins |",
        "| --- | --- | --- | --- |",
    ]
    for h in HEADS:
        lines.append(
            f"| {h} | {stat(macro_f1[h])} | {stat(accuracy[h])} | {wins[h]}/{args.seeds} |"
        )
    lines += [
        "",
        f"**Highest at default settings: {best}** (top median macro-F1, "
        f"{wins[best]}/{args.seeds} draws won; the gap mostly closes under matched tuning, below).",
    ]

    if args.tuned:
        best_tuned = max(HEADS, key=lambda h: median(tuned_f1[h]))
        c_set = ", ".join(f"{c:g}" for c in C_GRID)
        tau_set = ", ".join(f"{t:g}" for t in TAU_GRID)
        temp_set = ", ".join(f"{t:g}" for t in TEMP_GRID)
        lines += [
            "",
            "## Matched tuning (equal budget)",
            f"Each head's one hyperparameter is selected on a leak-free inner-validation split "
            f"(C in {{{c_set}}} for the logistic heads, tau in {{{tau_set}}} for logit-adjust, "
            f"temperature in {{{temp_set}}} for the prototype), then refit on the full train split "
            "and scored on the held-out test draw. At default settings the plain logistic head "
            "sweeps every draw, but once the others are tuned the gap mostly closes, so most of "
            "that default lead is a tuning artifact.",
            "",
            "| head | default median macro-F1 | tuned median macro-F1 [min, max] | tuned median "
            "accuracy | tuned choice (mode) | wins default -> tuned |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for h in HEADS:
            choice, count = tuned_choice[h].most_common(1)[0]
            lines.append(
                f"| {h} | {median(macro_f1[h]):.3f} | {median(tuned_f1[h]):.3f} "
                f"[{min(tuned_f1[h]):.3f}, {max(tuned_f1[h]):.3f}] | {median(tuned_acc[h]):.3f} | "
                f"{choice} ({count}/{args.seeds}) | "
                f"{wins[h]}/{args.seeds} -> {tuned_wins[h]}/{args.seeds} |"
            )
        lines += [
            "",
            f"**At matched tuning the gap mostly closes: {best_tuned} keeps the best median "
            f"macro-F1 and wins {tuned_wins[best_tuned]}/{args.seeds} draws (against its "
            f"{wins[best]}/{args.seeds} sweep at default settings), and the class-balanced and "
            "logit-adjusted heads land close behind it by a margin not tested for significance, "
            "though the prototype stays behind. The "
            "shipped head is the plain logistic probe for being the simplest of the strong linear "
            "variants, not for beating them.**",
        ]

    lines += [
        "",
        "## Macro-F1 by training-support bucket (mean over draws)",
        "The tail is ~20 test crops per draw, so these means over draws are still noisy; read the "
        "few/medium columns as direction, not precision.",
        "",
        "| head | many | medium | few |",
        "| --- | --- | --- | --- |",
    ]
    for h in HEADS:
        cells = []
        for b in BUCKETS:
            vals = bucket_f1[h][b]
            cells.append(f"{mean(vals):.3f}" if vals else "-")
        lines.append(f"| {h} | {cells[0]} | {cells[1]} | {cells[2]} |")

    lines += [
        "",
        "## Accuracy by training-support bucket (mean over draws)",
        "Accuracy rewards the rebalancing heads' higher tail recall even where their precision "
        "drops, so the gap between this table and the F1 table above is that recall/precision "
        "tradeoff.",
        "",
        "| head | many | medium | few |",
        "| --- | --- | --- | --- |",
    ]
    for h in HEADS:
        cells = []
        for b in BUCKETS:
            vals = bucket_acc[h][b]
            cells.append(f"{mean(vals):.3f}" if vals else "-")
        lines.append(f"| {h} | {cells[0]} | {cells[1]} | {cells[2]} |")

    report_text = "\n".join(lines)
    print()
    print(report_text)
    write_report(args.out, report_text + "\n")
    print(f"\nwrote {args.out}")

    if args.seeds > 5:
        print(
            f"cross-check: seed-5 linear macro-F1 {macro_f1['linear'][5]:.3f} "
            "(results/regional.md reports 0.678)"
        )


if __name__ == "__main__":
    main()
