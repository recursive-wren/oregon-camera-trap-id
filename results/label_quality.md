# Label quality: the "other bird" zero

The regional head's worst class is "other bird": in the cell-level headline (results/regional.md) it scores 0.11 recall and 0.13 F1 on 94 test crops, the lowest of any class. That near-zero is a labeling problem, not a vision failure, and this is the audit behind it. The diagnostic reproduces on the standard by-station split (`--by-stem`), where "other bird" is 71 crops at 0.03 recall, the same near-zero; the finding is the label, not the split. Reproduce it with `python scripts/diagnose_confusion.py --species "other bird" --by-stem` (where the head sends the crops), `--dump-examples 12` to pull the crops out and look, and `make inspect-annotations SPECIES="other bird"` (what the dataset records at the source).

## What the head does with them

"other bird" is the dataset's catch-all for birds it did not identify to species. On that by-station diagnostic split the head sends the 71 test crops to specific birds: varied thrush (21), catharus species (17), northern flicker (15), american robin (6), steller's jay (6), and a short tail. So 65 of 71 go to a named bird species, at a median 0.85 confidence. It puts a median 0.068 probability on the true class "other bird": there is no coherent visual signature for "a bird we did not name," so the head cannot represent the bucket and always commits to a species. The crops are small (median side 438px against 693 for varied thrush and 937 for the test set, so smaller, more distant birds) and concentrated at one camera (ORSNAP02, 57 of 71).

## Why the number looks bad and is not a vision error

The head sees birds and names them; the label is the generic "other bird," so any specific call scores wrong regardless of whether the species guess is right. That is a label-granularity miss: 95 percent of the head's predictions on this class are bird species, and the recall is near zero only because the bucket is unlearnable, not because the model mistakes birds for something else.

## A genuine mislabel, now in train

The dataset's curated `OtherBird` folders also contain real non-bird mislabels. Under a by-camera split, "other bird" was dominated by an ORSNAP01 deployment whose crops the head called black-tailed deer at 0.97; `inspect_annotations.py` confirmed the dataset records those as "other bird" on small boxes, in the `OtherBird` folder. They are distant deer labeled a bird, model right and ground truth wrong. Under the site-disjoint split they land in train, so they are training-label noise rather than test errors, but they establish that the labels are taken as given and carry some unaudited noise. The metric is reported against the labels as given; selectively correcting only the errors that flatter the model would bias the evaluation.

## Magnitude

Small. In the cell-level headline the 94 "other bird" crops are 0.4 percent of the 21,297 test crops, so accuracy is unchanged to three digits. Macro F1 weights every class equally, so dropping this one near-zero class would move the headline from 0.678 to about 0.69 (and the by-station audit's own macro-F1 from 0.712 to about 0.73). One accounting note reconciles the two figures: the headline macro-F1 is sklearn's over the 41 labels in true-or-predicted, while the per-species table in results/regional.md lists the 40 with a test crop, which average 0.695; the gap is a label the head predicts on some crop that no test crop carries, scored zero. The value of the audit is not a better headline; it is knowing that the worst class is a labeling artifact, and being able to show it.
