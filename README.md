# Oregon camera-trap species ID

[![CI](https://github.com/recursive-wren/oregon-camera-trap-id/actions/workflows/ci.yml/badge.svg)](https://github.com/recursive-wren/oregon-camera-trap-id/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)

**What this is:** a reproducible, leakage-controlled computer-vision pipeline that identifies
wildlife in a western Oregon camera-trap survey. SpeciesNet's MegaDetector localizes each
animal and a frozen-DINOv2 linear probe names it, evaluated on a site-disjoint split (whole
physical sites, and Coast Range sampling cells, held out) so background cannot leak between
train and test.

| headline (detail and caveats below) | value |
| --- | --- |
| end-to-end macro-F1 / accuracy on the animal stream, held-out sites (empties excluded) | **0.62 / ~0.77** |
| classifier macro-F1 / accuracy, given a localized animal | **0.68 / ~0.87** |
| empty-vs-animal detection precision / recall (cross-site) | **0.99 / 0.96** |
| reproduce the headline numbers on CPU | `make fetch-cache && make reproduce` |

## Results at a glance

A frozen-backbone linear probe specialized to a western Oregon camera-trap survey, evaluated
on a site-disjoint split.

- **End to end on the animal stream:** ~0.77 of held-out test animals identified. MegaDetector
  finds them, the head names them, detector misses counted as misses; empties excluded, within
  this survey (results/end_to_end.md; Scope).
- **Classifier, given a localized animal:** ~0.68 macro-F1 / 0.87 accuracy at a near-median site
  draw (seed 5), cross-draw spread [0.64, 0.72] / [0.83, 0.89] (results/split_variance.md). On ground-truth
  boxes (the classification sub-task), which is why it sits above the end-to-end number.
- **Leak-free split:** whole physical sites held out (Coast Range by sampling cell), each site's
  co-located -G/-T/-B cameras kept together so background can't leak across train and test (the
  dense Andrews grid, a small fraction of crops, is bounded as a sensitivity check; see results/sites.md).
- **Reproducible:** the CPU-reproducible numbers rerun from a ~670 MB sha256-pinned cache
  (`make fetch-cache && make reproduce`); a CI job regenerates those results files and fails
  on drift (the slower matched-tuning comparison reruns on CPU via `make compare-heads`).

The rest of this README is the detail and caveats behind these numbers. The second part, a
regional classifier specialized to this survey's species, exists because the global model
abstains or rolls up to genus/family on more than a third of the animals here (see Regional
classifier).

## Scope and limitations

Read these numbers as within-survey cross-site generalization, not demonstrated
deployment readiness.

- **What is shown:** the head holds up on whole sites (and, for the Coast Range, whole
  sampling cells) held out within this one Forest Service survey, reproduced on CPU.
- **Not shown: a new survey, region, or season.** Every held-out unit comes from this survey,
  so the numbers measure cross-site generalization, not transfer to a different deployment. The
  closest probe, a held-out-year split on the same cameras, already drops accuracy from about
  0.85 in the strongest year to the low 0.70s in the held-out years (results/hja_year_split.md),
  so a genuinely new survey would drop further. That transfer test needs a second dataset and is
  future work.
- **Not shown: the empty-dominated frame stream.** The headline is the animal stream, after
  empties are filtered. Real deployments are mostly empty frames, and the frozen detector's
  fixed false-positive rate then lands on far more of them: reweighted to a 90%-empty
  prevalence its precision falls from 0.99 to about 0.56 (results/detection_prevalence.md).
  This survey's empties also sit at physically separate, empty-only sites
  (`make check-empty-split`), so within-camera empty rejection cannot be trained or validated
  here at all.

## How it works

The base pipeline builds on two open, pretrained pieces and trains nothing itself.
(The regional classifier added later trains one linear head on frozen embeddings; the
backbone is not fine-tuned. See Regional classifier.)

- Detection and classification: Google SpeciesNet (Apache-2.0), MegaDetector to find
  animals, then its global classifier, geofenced to Oregon.
- Data: the Forest Service Oregon set on LILA, listed as "Oregon Critters". About
  99,909 images under a permissive license, with bounding boxes and 46 labeled
  categories. The cameras were deployed by the U.S. Forest Service under the
  Northwest Forest Plan Effectiveness Monitoring Program.

The steps are: download the data, run SpeciesNet over the images, normalize the
predictions, and evaluate on a held-out split. The batch run resumes
after an interruption and skips unreadable files instead of failing. See SETUP.md
for the run machine. The model needs a CUDA GPU; the published run used PyTorch 2.7 and CUDA
11.8.

## Regional classifier

SpeciesNet is a global model that hedges: on this survey it leaves more than a third of test
animals (37%) without a usable species, rolling up to "rodent"/"cervidae family" or abstaining
(the SpeciesNet section below has the why). The regional classifier replaces only its classifier
stage, keeping the MegaDetector front-end. The head is a linear probe (logistic regression) on frozen DINOv2
ViT-L/14 embeddings (Apache-2.0): each ground-truth crop is embedded once through the frozen
backbone, the head fit on the cached vectors, no fine-tuning. A frozen probe suffices here because
the backbone is a strong self-supervised model and these animal crops sit close to its pretraining
distribution; a weaker backbone or a larger domain shift would call for fine-tuning instead. The
full head comparison is in results/regional.md, with the equal-budget (matched-tuning) comparison in
results/head_comparison.md.

The split holds out whole physical sites, both paired -G/-T cameras together, since the Coast
Range co-locates them and a by-camera split would leak a site's background across train and test
(the dataset's own image-level split isn't even location-disjoint: 99.5% of its test animal
images sit at a camera that also appears in training, so it can't be used; see
results/official_split.md, regenerated and drift-checked by `make reproduce`). Head selection
used validation macro-F1 on a held-out-by-site
slice of the training sites (so selection and calibration are leak-free too). The plain logistic
probe leads every draw at default settings, but most of that lead over the class-balancing and
logit-adjustment heads is a tuning artifact: at an equal tuning budget, each head's one
hyperparameter picked on validation, the three land close (tuned median macro-F1 0.692, 0.674,
and 0.682, a spread I did not test for significance) and the plain probe's 8/8 sweep falls to 5/8
(results/regional.md; results/head_comparison.md, the slower `make compare-heads` job, which sits
outside the reproduce drift check). The plain probe keeps the best median and the most draws, but
by a small margin. The cosine-prototype head stays behind. So the plain logistic probe ships for
being the simplest of the closely matched linear variants, not for beating them. It is
scored on 40 labels, whose F1s average 0.695; the headline 0.678 is sklearn's macro-F1 over 41
labels, the extra one a label the head predicts but no test crop carries, counted zero
(results/regional.md). The headline holds out whole Coast Range cells (seed 5, near the
cross-draw median). The by-station variant behind the figures and the detector-box check instead holds out
184 of 921 physical-site stems (results/sites.md, results/split_variance.md).

The swap is a vocabulary-and-protocol fit, not a claim the head is a better classifier in the
abstract: SpeciesNet's taxonomy cannot emit the survey's lumped "small mammal" (~7% of test
animals) and hedges many animals to coarse roll-ups, leaving a large share without a usable label
where the head commits one. The fair, same-crops head-vs-SpeciesNet comparison is in the
SpeciesNet section below (results/fair_comparison.md), not the headline.

The head's own numbers are in results/regional.md and its site-disjoint split in results/sites.md:
about 0.87 accuracy and 0.68 macro-F1 at the typical site draw. The single-draw cell bootstrap
CI is accuracy [0.839, 0.905], macro-F1 [0.623, 0.747] (results/regional.md); across cell-level
re-draws the spread is [0.83, 0.89] accuracy and [0.64, 0.72] macro-F1 (results/split_variance.md).

Accuracy by how many training crops a species had:

| training crops | species | test crops | accuracy |
| --- | --- | --- | --- |
| many (>=100) | 36 | 21,276 | 0.873 |
| medium (20-99) | 2 | 13 | 0.462 |
| few (<20) | 2 | 8 | 0.000 |

The medium and few rows rest on 13 and 8 test crops, so read them as indicative rather than precise.

Per species, the head is strong on the common fauna and weaker on the rare tail, a
representative slice below (the full table is in results/regional.md):

| species | precision | recall | f1 | test crops |
| --- | --- | --- | --- | --- |
| catharus species (thrushes) | 0.97 | 0.97 | 0.97 | 3885 |
| townsend's chipmunk | 0.91 | 0.91 | 0.91 | 2614 |
| roosevelt elk | 0.86 | 0.67 | 0.75 | 1629 |
| douglas squirrel | 0.83 | 0.91 | 0.87 | 1619 |
| varied thrush | 0.96 | 0.94 | 0.95 | 1564 |
| small mammal | 0.85 | 0.85 | 0.85 | 1549 |
| black-tailed deer | 0.63 | 0.88 | 0.73 | 1153 |
| black bear | 0.94 | 0.94 | 0.94 | 836 |
| bobcat | 0.80 | 0.92 | 0.86 | 585 |
| neotoma species (woodrats) | 0.58 | 0.30 | 0.39 | 204 |
| other bird | 0.18 | 0.11 | 0.13 | 94 |
| canada jay | 0.00 | 0.00 | 0.00 | 7 |

The common species hold precision and recall together; elk and black-tailed deer trade recall for
precision where they overlap (elk recall 0.67, deer precision 0.63); the genuine failures are the
rare tail. The "other bird" near-zero is a labeling artifact, not a vision miss; it is the
dataset's catch-all for unidentified birds, so the head's specific calls (thrush, flicker) score
wrong against a generic label (audit: results/label_quality.md).

Because it commits on every crop, the head's detections are real species rather than a pile
of "unidentified animal", and the catharus thrushes are the
single largest bar:

![Species detected by the regional head, held-out test set](docs/regional_species.png)

Where the mistakes go, and how to operate the head per species, are the two diagnostics below:
a row-normalized confusion matrix (which species the head collapses into which), and
precision-recall curves for the low-support tail (so a survey can pick an operating point per
species rather than one global cutoff). Both render from the saved head and the cached
embeddings with `make plot-regional-diagnostics`. These diagnostic figures, and the
species-count chart above, are rendered on the by-station seed-0 split (the saved head),
not the cell-level seed-5 draw the per-species table above reports, so the low-support counts
differ slightly (canada jay n=3 here versus 7 in the table).

![Regional head confusion matrix, row-normalized, held-out test set](docs/confusion_matrix.png)

![Regional head precision-recall curves, low-support species](docs/precision_recall.png)

The head commits on every crop, but its confidence ranks the calls well enough to auto-accept the
confident ones and route the rest to review. Top-label ECE is 0.009 after temperature scaling
(T=0.87, fit on validation), so the score is well calibrated overall. It is mildly underconfident
at the high cutoffs, where realized accuracy edges above the score, so the cutoff works as a
conservative floor: accept everything scoring at least 0.90 and accuracy is 0.976
(results/regional.md). The evidence is the coverage table below, beyond a single ECE number:

| score >= | coverage | accuracy |
| --- | --- | --- |
| 0.00 | 1.00 | 0.873 |
| 0.80 | 0.78 | 0.967 |
| 0.90 | 0.70 | 0.976 |
| 0.95 | 0.63 | 0.981 |

At a 0.90 cutoff the head auto-labels 70 percent of crops at 97.6 percent accuracy and sends the
rest to review, a 30 percent pile holding about 87 percent of its mistakes. Set the operating
threshold against the across-draw spread (results/split_variance.md) rather than this single draw.

That 30 percent is of the animal detections, not of every frame: in a real survey the detector
clears the empty-dominated stream before the head runs, which would push the review share lower,
but this dataset can't show that (its empties sit at separate sites; see Scope and limitations).

Soft-voting the head's calibrated calls across each detection burst lifts both accuracy and
macro-F1; bursts are grouped by location and time only, with no species
label, so the lift is burst structure rather than boundaries keyed to the truth (results/sequences.md).
The burst lift and the end-to-end fold-in are both on the cell-level headline split (seed 5); the
detector-box shift is GPU-only and by-station, but it is ~0 (results/detector_boxes.md).

Which accuracy is which, since several appear above:

| number | what it measures |
| --- | --- |
| ~0.87 acc, 0.68 macro-F1 | the headline: seed 5, near the median across cell-level site-disjoint draws (results/split_variance.md) |
| ~0.77 | detector plus head end to end on the headline split, every animal the detector missed counted a miss (results/end_to_end.md) |
| per burst | the head's calls soft-voted across each detection burst, on the headline split (results/sequences.md) |
| detector-box shift ~0 | per crop on detector boxes versus ground-truth boxes; by-station, GPU (results/detector_boxes.md) |

Which macro-F1 is which, since several appear above too:

| number | what it measures |
| --- | --- |
| 0.68 | the headline: median across cell-level site-disjoint draws, every species weighted equally (results/regional.md) |
| 0.62 | detector plus head end to end on the headline split, every animal the detector missed counted a miss (results/end_to_end.md) |
| 0.729 | the head (by-station, seed 0) on the 16,010 crops the SpeciesNet-to-Oregon mapping can express, same crops as the SpeciesNet comparison (results/fair_comparison.md) |
| 0.77 | over the 33 species with at least 20 test crops, the few-shot tail (under 20 crops) set aside (results/regional.md) |

Three caveats:

- The headline is on ground-truth boxes; the end-to-end ~0.77 (table above) folds in the
  detector's misses (it localizes 0.86 of the test animals at IoU>=0.5, a stricter per-animal
  recall than the 0.96 frame-level empty-vs-animal recall above), and the ground-truth-vs-detector
  box shift is ~0 (results/detector_boxes.md).
  Animal stream only; empties are out of scope (see Scope and limitations).
- The long tail is not solved. Accuracy (0.873) is volume-weighted on a test set that is 99.9
  percent common species; macro-F1 (0.678) weights every species equally, so the few-shot tail
  drags it down. Over the 33 species with at least 20 test crops macro-F1 is 0.77
  (results/regional.md). A survey targeting rare species still needs human review on the tail.
- The test labels are taken as given. The "other bird" audit (results/label_quality.md)
  found the dataset's curated bird folders carry genuine mislabels (distant deer labeled a
  bird), and only that class was checked, so label noise of unknown sign and size sits under
  every other number too.

## SpeciesNet: the MegaDetector front-end, and why the classifier is swapped

The head sits behind SpeciesNet's MegaDetector, which it reuses unchanged. On the full image set
the detector separates animals from empties at precision 0.992, recall 0.958, F1 0.975
(results/detection.md); read that as a cross-site figure, animal sites versus empty-only sites,
not the harder within-camera case (a wind trigger, then a later deer at the same background),
which this dataset cannot measure. Those rates are at this survey's base rate, which is mostly
animals; reweighted to a deployment-like 90-percent-empty prevalence the precision falls to about
0.56 while recall is unchanged (results/detection_prevalence.md, make detection-at-prevalence),
since the same false-positive rate then lands on far more frames.

The classifier is the stage the head replaces, because SpeciesNet's global classifier does not
fit this survey's protocol: the lumped "small mammal" it cannot emit and the coarse roll-ups
it hedges to, detailed above. Run end to end on the test animals, it leaves about 37 percent
without a usable species label, its per-class precisions staying high while recall falls; it
declines to commit rather than naming the wrong species. That protocol gap is why a
survey-specific head is swapped in. A fair head-versus-SpeciesNet classifier number,
restricted to the 16,010 test crops whose true species the SpeciesNet-to-Oregon mapping can
express and scored on the same crops, is in
results/fair_comparison.md (make fair-comparison): 0.895 accuracy and 0.729 macro-F1 for the head
against 0.373 and 0.375 for SpeciesNet, which leaves about 40 percent of even those crops without
a usable label. On the 60 percent it does commit, the head still leads 0.944 to 0.626 on the same
crops, so the gap is coverage and accuracy both, not the vocabulary handicap. The two sides are
not matched on training: the head is fit on this survey's crops, while SpeciesNet is run as-is
(geofenced to Oregon, not retrained here), so this is a survey-specialized head against an
off-the-shelf generalist on the target distribution, not one classifier beating another at equal
adaptation. That is strict per-crop scoring with abstentions counted as misses; SpeciesNet's full
per-image breakdown across all categories is in results/metrics.md.

The full SpeciesNet run produced 99,631 observations (the 99,909 downloaded images less the
unreadable ones skipped on the run), of which 99,629 carry the metadata scored for
empty-vs-animal detection (results/detection.md). The head supplies the species SpeciesNet rolls
up to "unidentified animal"; its per-species results are in results/regional.md and
docs/regional_species.png. The full SpeciesNet run is resumable.

## Running the pipeline

See SETUP.md for the environment. The steps run with make (override paths like
`make predict IMAGES=/path/to/images`):

```
make download     # pull the images (tens of GB; or make download DEST=/mnt/hdd/oregon)
make predict      # run SpeciesNet over the images
make evaluate     # held-out metrics, written to outputs/
make all          # predict, evaluate (images already downloaded)
```

The regional classifier adds three steps. They need the train extra and
torch (SETUP.md), plus a GPU, and they cache their work, so a re-run
only redoes what changed:

```
make crops        # cut labeled animal crops from the ground-truth boxes
make embed        # frozen DINOv2 embeddings, cached per split (the long step)
make regional     # fit and evaluate the head, writes results/regional.md
make skeleton     # tiny end-to-end run first, to check the wiring before the long one
```

Or call a script directly, for example:

```
python scripts/predict.py --images data/oregon/images --output outputs/predictions.json
```

scripts/smoke_test.py is a quick sanity check on a few images. The data tools use
only the standard library; predict, evaluate, and plots need the model
or the analysis extra installed.

What reruns without the full dataset: `pip install -e ".[dev]"` then `make check` runs the unit
tests (no images, no GPU). `make fetch-cache` pulls the ~670 MB release cache (checksum-verified
against `cache.sha256`) and `make reproduce` regenerates every CPU-reproducible results file from
it in one pass; install the pins (`pip install -e ".[train]" -c constraints.txt`) so the
calibration-sensitive headline reproduces exactly on the pinned environment (SETUP.md). The reproduce CI job runs the same
pass and fails on any drift, so the committed results always match the code and cache. Producing
the cache is the only heavy GPU step (the ~100 GB LILA download, crops, and one DINOv2
pass); the GPU-only detector-box check, the matched-tuning head comparison (`make compare-heads`,
CPU but slow), and the hand-written audits (results/sites.md, results/label_quality.md) sit
outside the regenerate-and-diff check.

## Development

```
pip install -e ".[dev]"
pre-commit install     # optional: run the checks on every commit
make check             # ruff lint, format check, mypy, and pytest with coverage
```

The main package (`camera_trap_id`) is type-checked (mypy, disallow-untyped-defs) and ships a py.typed marker; scripts/ and tests/ are outside the mypy scope.
The numerical arrays are typed Any, since numpy is not in the type-check environment, so
the checking covers the data handling and reporting rather than the array math. CI runs
lint, format, type, and test on every push.

## Notes

- The species-to-category mapping is hand-built and keyed on scientific names and
  western-Oregon ranges. Predictions that are ambiguous (for example "cervidae
  family", which spans deer and elk here) are left unmapped and counted as misses
  rather than guessed. A few rare categories (for example red fox, 7 test images)
  are not yet in the mapping table and also count as misses; they are left out
  instead of being added by hand to fit the test split. The mapping and the full unmapped
  breakdown are
  in camera_trap_id/mapping.py and results/metrics.md.

## Models and data

- SpeciesNet: https://github.com/google/cameratrapai, Apache-2.0. It depends on the
  `yolov5` PyPI package it pins (declared GPL; Ultralytics' own YOLOv5 is now AGPL-3.0)
  to run its detector. That is fine for this open source project. A firm embedding it
  in a closed product should review that dependency.
- Dataset: LILA "Oregon Critters" / Forest Service Oregon,
  https://lila.science/datasets/, Community Data License Agreement (permissive variant).
  Cite as: Appel CL, Lesmeister DB, Kay J, Hallerud M, Tosa MI, Levi T. "Oregon Critters: a
  computer vision model for multispecies wildlife detection from two camera trap modalities."
  In review. Contact for the data: Cara Appel.

## License

The code is under the MIT license (see LICENSE). SpeciesNet is Apache-2.0 and the
dataset is under the Community Data License Agreement; both are noted under Models
and data above.
