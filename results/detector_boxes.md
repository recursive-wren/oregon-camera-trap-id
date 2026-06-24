# Detector boxes (deployment distribution)

The regional head is trained and scored on ground-truth COCO boxes (see results/regional.md), but in deployment it runs on MegaDetector boxes, which sit and crop a little differently. scripts/eval_detector_boxes.py --by-stem matches each detector box to a ground-truth box by IoU (>= 0.5) to borrow the label, cuts the crop the way the head was trained, and scores the head on both boxes for the same animals, which isolates the box shift from the detected-subset effect. It runs on the same site-disjoint split as the headline.

On the 14,631 test animals the detector found and localized:

| boxes | accuracy | top-label ECE |
| --- | --- | --- |
| ground truth | 0.916 | 0.053 |
| detector | 0.916 | 0.052 |

Accuracy by support, ground-truth -> detector: many 0.920 -> 0.919 (14,565 crops), medium 0.268 -> 0.268 (56), few 0.000 -> 0.000 (10).

The top-label ECE here (about 0.05) is on the by-station seed-0 split, the detector-matched subset, and the by-station saved head; the headline 0.009 (results/regional.md) is the cell-level seed-5 head on its full test set. Both are temperature-scaled, so the gap is the split, subset, and head instance, not the calibration method.

The box shift costs essentially nothing here and does not move calibration, so the headline accuracy on ground-truth boxes carries over to detector boxes. This covers the box shift, not the detector's misses: the matched subset scores 0.916 on ground-truth boxes against 0.892 on the full test set because it leaves out the animals the detector did not find, which are a separate question. Empty-versus-animal detection is the detector's other job; the site-disjoint test holds no empty crops by construction (crops come only from ground-truth animal boxes), and the dataset's empties are at physically separate deployments (make check-empty-split confirms no camera or site holds both empty and animal frames), so that metric is measured on the full set instead, where MegaDetector separates animals from empties at F1 0.975 (results/detection.md, reproduce with make evaluate-detection).

Reproduce on a GPU machine with `python scripts/eval_detector_boxes.py --by-stem` (after saving the by-stem head with `python scripts/train_head.py --by-stem --save-head outputs/regional_head.pkl`; see SETUP.md).
