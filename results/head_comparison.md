# Head comparison across 8 cell-level draws (default vs matched tuning)

92391 crops, test_fraction 0.2. Held-out test macro-F1 and accuracy per head, aggregated over the draws (the same cell-level re-split the headline and split_variance.md use). Default columns fix every head at its library default.

_Produced by `make compare-heads` (CPU, slow). This comparison sits outside the `make reproduce` drift check, so it is regenerated on demand rather than verified by CI._

| head | macro-F1 mean\|median\|min\|max | accuracy mean\|median\|min\|max | wins |
| --- | --- | --- | --- |
| linear | 0.679 | 0.677 | 0.636 | 0.716 | 0.864 | 0.867 | 0.830 | 0.885 | 8/8 |
| linear+balanced | 0.626 | 0.629 | 0.590 | 0.668 | 0.846 | 0.843 | 0.827 | 0.864 | 0/8 |
| linear+logit-adjust | 0.585 | 0.586 | 0.550 | 0.610 | 0.821 | 0.818 | 0.799 | 0.843 | 0/8 |
| prototype | 0.552 | 0.555 | 0.520 | 0.567 | 0.749 | 0.741 | 0.719 | 0.777 | 0/8 |

**Highest at default settings: linear** (top median macro-F1, 8/8 draws won; the gap mostly closes under matched tuning, below).

## Matched tuning (equal budget)
Each head's one hyperparameter is selected on a leak-free inner-validation split (C in {0.01, 0.1, 1, 10, 100} for the logistic heads, tau in {0.25, 0.5, 1, 1.5, 2} for logit-adjust, temperature in {0.02, 0.05, 0.1, 0.2, 0.5} for the prototype), then refit on the full train split and scored on the held-out test draw. At default settings the plain logistic head sweeps every draw, but once the others are tuned the gap mostly closes, so most of that default lead is a tuning artifact.

| head | default median macro-F1 | tuned median macro-F1 [min, max] | tuned median accuracy | tuned choice (mode) | wins default -> tuned |
| --- | --- | --- | --- | --- | --- |
| linear | 0.677 | 0.692 [0.635, 0.747] | 0.870 | C=10 (6/8) | 8/8 -> 5/8 |
| linear+balanced | 0.629 | 0.674 [0.641, 0.707] | 0.857 | C=100 (7/8) | 0/8 -> 2/8 |
| linear+logit-adjust | 0.586 | 0.682 [0.639, 0.743] | 0.868 | tau=0.25 (6/8) | 0/8 -> 1/8 |
| prototype | 0.555 | 0.555 [0.520, 0.567] | 0.741 | temp=0.02 (8/8) | 0/8 -> 0/8 |

**At matched tuning the gap mostly closes: linear keeps the best median macro-F1 and wins 5/8 draws (against its 8/8 sweep at default settings), and the class-balanced and logit-adjusted heads land close behind it by a margin not tested for significance, though the prototype stays behind. The shipped head is the plain logistic probe for being the simplest of the strong linear variants, not for beating them.**

## Macro-F1 by training-support bucket (mean over draws)
The tail is ~20 test crops per draw, so these means over draws are still noisy; read the few/medium columns as direction, not precision.

| head | many | medium | few |
| --- | --- | --- | --- |
| linear | 0.753 | 0.400 | 0.004 |
| linear+balanced | 0.715 | 0.464 | 0.206 |
| linear+logit-adjust | 0.706 | 0.216 | 0.099 |
| prototype | 0.658 | 0.265 | 0.149 |

## Accuracy by training-support bucket (mean over draws)
Accuracy rewards the rebalancing heads' higher tail recall even where their precision drops, so the gap between this table and the F1 table above is that recall/precision tradeoff.

| head | many | medium | few |
| --- | --- | --- | --- |
| linear | 0.869 | 0.296 | 0.002 |
| linear+balanced | 0.849 | 0.672 | 0.258 |
| linear+logit-adjust | 0.823 | 0.758 | 0.331 |
| prototype | 0.751 | 0.635 | 0.239 |
