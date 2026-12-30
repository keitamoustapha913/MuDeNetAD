# Can the two sides predict the appearance between them?

The [component vote](SITE_PART_VOTE.md) declined connectors because detailed templates disagreed on healthy examples. At seed 42, 61 logical connector photos still had empty predictions. The physical size of a component can be informative even when its texture varies.

## What the detector learns

The [comparison](normal_parts/site_span_votes.py) uses a pair of separated regions found in healthy photos and the appearance groups discovered from whole-photo color histograms. It orients the pair along the axis of greatest separation. One network uses a color histogram from the central half of the gap to predict the group. Two more predict the same group from a size measurement on each side. The size is the largest number of colorful pixels in a column on that side. Otsu thresholding on training images separates large and small differences between color channels. A control assigns each side to the nearest group median size.

The central classifier must reproduce the training groups. The two sides and center must agree on every training and validation photo. Only connectors qualified. At seed 42 the median size pairs for the three groups were (37, 37), (25, 25) and (62, 62) pixels.

When the votes disagree, the detector highlights the colorful material between the two sides and the difference between the smallest and largest expected sizes under the competing votes. Columns with at least 65% of the local maximum locate each side. The wide version extends each difference mask by half its width on both sides. These rules and the decision to study paired regions were informed by benchmark errors. The model receives no product names or supplied coordinates.

Damage can change a size or color beyond the range of normal parts. The size check requires both sizes to be within the healthy ranges of their respective predicted groups. The color check compares distance to the predicted group's training median histogram against the largest healthy distance. Neither check uses test photos for calibration.

## Five-product comparison

Pairs show seeds 42 and 7. Pooled Dice includes healthy predictions. All rows flagged 55 / 49 healthy photos. The first four alternatives use the direct size control. Subsequent alternatives use neural predictions and the wide outline. Only the last row can replace a nonempty prediction.

| Policy | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Hits / 993 |
|---|---:|---:|---:|---:|
| Previous strong learned part vote | 71.866 / 70.386 | 34.677 / 35.808 | 68.444 / 66.808 | 573 / 566 |
| All foreground | 71.934 / 70.478 | 34.434 / 35.497 | 68.454 / 66.830 | 597 / 591 |
| Gap alone | 71.952 / 70.486 | 34.644 / 35.765 | 68.515 / 66.890 | 591 / 585 |
| Gap plus size differences | 72.120 / 70.674 | 34.561 / 35.707 | 68.645 / 67.045 | 596 / 590 |
| Wide differences | 72.145 / 70.705 | 34.431 / 35.604 | 68.642 / 67.057 | 596 / 590 |
| Neural | 72.145 / 70.705 | 34.209 / 35.604 | 68.567 / 67.057 | 601 / 590 |
| Size check | 72.180 / 70.739 | 34.465 / 35.640 | 68.679 / 67.092 | 595 / 589 |
| Color check | 72.145 / 70.705 | 34.416 / 35.770 | 68.618 / 67.095 | 599 / 589 |
| Both checks | 72.180 / 70.739 | 34.677 / 35.805 | 68.730 / 67.130 | 593 / 588 |
| Both checks first | 72.225 / 70.744 | 34.397 / 35.753 | 68.760 / 67.139 | 593 / 589 |

We retained both checks on empty predictions for the comparison with the previous stage. This recovered 18 / 20 logical connectors and two structural connectors per run. Mean logical Dice per connector rose from 22.233 / 22.256% to 29.827 / 30.618%. Prioritizing the new warning improved pooled logical Dice slightly but reduced structural Dice. The direct and neural size votes achieved the same pooled logical score before the checks. The experiment does not establish a neural advantage.

## Reproduction

We refitted the new classifiers on cached grids and layouts, combining them with prior per-image counts. Direct and neural results matched the prototype for every photo, and applying both checks independently reproduced the gated counts.

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -u -m normal_parts.site_inventory_route --spans ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{splicing_connectors,pushpins}
```
