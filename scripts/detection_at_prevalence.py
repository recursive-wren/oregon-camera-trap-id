#!/usr/bin/env python3
"""Detection precision/recall reweighted to a realistic empty-frame prevalence.

results/detection.md scores empty-vs-animal detection at this dataset's own base rate, which is
mostly animals: the survey's animal-site frames against separate empty-only sites. A deployed
survey is the opposite, mostly empty triggers, and every false positive is a frame a human has to
clear. Recall does not depend on that mix; precision does. This holds the detector's measured
per-side rates fixed and reports precision/recall/F1 at several empty fractions, so the number can
be read at a deployment-like prevalence rather than the survey's.

Reads the counts in outputs/detection.json (written by `make evaluate-detection`); no images and
no model:

    python scripts/detection_at_prevalence.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from camera_trap_id.markdown import markdown_table
from camera_trap_id.metrics import precision_at_prevalence
from camera_trap_id.provenance import run_manifest
from camera_trap_id.report import write_report

# Deployment-like empty fractions to report alongside the observed one.
_TARGETS = (0.5, 0.75, 0.9, 0.95, 0.99)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Detection precision/recall/F1 reweighted to target empty prevalences."
    )
    parser.add_argument("--detection-json", default="outputs/detection.json")
    parser.add_argument("--out-md", default="results/detection_prevalence.md")
    args = parser.parse_args()

    try:
        d = json.loads(Path(args.detection_json).read_text())["detection"]
    except FileNotFoundError:
        raise SystemExit(
            f"error: {args.detection_json} not found; run make evaluate-detection first"
        ) from None
    tp, fp, fn, tn = d["tp"], d["fp"], d["fn"], d["tn"]
    total = tp + fp + fn + tn
    observed = (tn + fp) / total if total else 0.0

    rows = []
    for p in sorted({observed, *_TARGETS}):
        precision, recall, f1 = precision_at_prevalence(tp, fp, fn, tn, p)
        tag = f"{p:.3f}" + (" (observed)" if abs(p - observed) < 1e-9 else "")
        rows.append([tag, f"{precision:.3f}", f"{recall:.3f}", f"{f1:.3f}"])

    lines = [
        "# Detection at a realistic empty prevalence",
        "",
        f"results/detection.md scores empty-vs-animal detection at this dataset's base rate, where "
        f"empties are {observed:.1%} of frames. A deployed survey is mostly empty, so precision, "
        "which depends on the empty share, is the number that moves; recall does not. Holding the "
        "detector's measured per-side rates fixed (the true-positive rate on animals and the "
        "false-positive rate on empties), this is precision/recall/F1 at several empty fractions. "
        "At the observed fraction it equals results/detection.md exactly.",
        "",
        f"Observed counts: tp={tp}, fp={fp}, fn={fn}, tn={tn} (empty fraction {observed:.3f}).",
        "",
    ]
    lines += markdown_table(["empty fraction", "precision", "recall", "f1"], rows)
    lines += [
        "",
        "Recall is flat because it is a property of the animal side alone; precision falls as "
        "empties dominate, since the same false-positive rate now lands on far more frames. This "
        "is still the frozen MegaDetector's cross-site behavior (animal sites versus empty-only "
        "sites), not the harder within-camera false trigger results/detection.md describes; read "
        "it as how the precision would shift with prevalence, not a measured within-camera number.",
        "",
        run_manifest(),
        "",
    ]
    write_report(args.out_md, "\n".join(lines))
    print(f"empty fraction observed {observed:.3f}; wrote {args.out_md}")
    for row in rows:
        print("  ".join(row))


if __name__ == "__main__":
    main()
