# Let the predictors inspect the same location

The [previous confidence experiment](SITE_TRUST.md) kept only pixels that two pairs of networks independently flagged. On breakfast box 065 one pair found the damage and another pair missed the warning entirely. We tested whether the networks could agree on the shape once directed to the same location.

## Separating the warning from the outline

For each component, four pairs of networks predict local appearance and uncertainty. Each pair has a separate reliability model fitted to false alarms on healthy components. Any trusted pair can raise a warning if it exceeds its healthy validation maximum. We choose the location and smoothing width with the largest ratio to that maximum.

All four pairs then outline that same location. Each uses its own response at the selected point and the previous 65% relative cutoff. We keep the intersection of their connected regions, including the opinions of pairs that did not raise the warning. Only blank incoming predictions are eligible. The procedure takes images and prior masks without using product names. The existing component detector qualified only on breakfast boxes.

## What did the comparison show?

| Method | Mean structural Dice per damaged box, run 42 | Run 7 | Complete misses, runs 42 / 7 |
|---|---:|---:|---:|
| Previous two-pair agreement | 53.46% | 56.50% | 18 / 14 |
| Average all eight scores before calibration | 53.20% | 56.39% | 18 / 14 |
| Neural outline with fixed 0.50 cutoff | 53.95% | 56.97% | 16 / 13 |
| Neural outline with synthetic validation cutoff, seed 42 | 53.70% | 56.80% | 16 / 13 |
| Neural outline with synthetic validation cutoff, seed 7 | 53.69% | 56.81% | 16 / 13 |
| Four outlines at one location | 54.02% | 56.98% | 16 / 13 |

The neural comparison learned from artificial light and dark marks on healthy crops. Its inputs describe local prediction errors, differences between networks and distance to the warning. Both starts selected a cutoff of 0.70 by mean Dice on simulated validation marks near the strongest response. That setting transferred poorly to some real defects. We retained the four-way intersection for the experimental report. Its cutoff and combination rule remain engineered choices.

## How much damage did the new warnings cover?

| Box | Marked pixels | Predicted pixels | Overlap | Dice |
|---|---:|---:|---:|---:|
| 013 | 6,417 | 618 | 178 | 5.06% |
| 053 | 3,070 | 1,698 | 926 | 38.84% |
| 065 | 746 | 477 | 328 | 53.64% |

Box 013 already had an earlier warning in run 7. On 065 the mean-score control marked 3,594 pixels, including 672 damaged pixels. The intersection improved precision at the expense of coverage. Box 013 remains almost entirely missed despite leaving the complete-miss count.

## Removing each pair

| Omitted surface seeds | Mean structural Dice on boxes, run 42 | Run 7 | Complete misses, runs 42 / 7 |
|---|---:|---:|---:|
| 42, 7 | 54.04% | 56.99% | 16 / 13 |
| 13, 31 | 53.82% | 56.94% | 16 / 13 |
| 17, 23 | 53.53% | 56.55% | 18 / 14 |
| 37, 53 | 53.99% | 56.97% | 16 / 13 |

The warning on 065 survived all four omissions, although its outline grew to 2,890 pixels without the second pair. Both new warnings depended on the third pair. In an exploratory check, two further pairs with seeds 101 and 103, then 107 and 109, also failed to independently trigger on 013 or 053. These extra pairs are outside the reported ensemble and archived counts.

Across all five products the two incoming runs share the same review. Physical misses fell from 33 / 28 to 31 / 27 of 432. No healthy or logical predictions changed. The larger ensemble increases computation. These are retrospective comparisons using the same benchmark that guided development.

## Reproduction

The first command refits the component detectors, predictors and controls from healthy photographs. The second audits archived overlaps and ground-truth areas. Earlier stages are represented by stored per-photo counts.

```bash
roots=(juice_bottle breakfast_box screw_bag pushpins splicing_connectors)
python -m normal_parts.site_zone_check "${roots[@]}"
python -m normal_parts.site_zone_results "${roots[@]}"
```

For inference, call `Zone.learn(train, val)` on arrays of healthy images. When it returns a model, `model.refine(image, previous_mask)` leaves an existing warning untouched. The default fit skips the synthetic outline classifiers.
