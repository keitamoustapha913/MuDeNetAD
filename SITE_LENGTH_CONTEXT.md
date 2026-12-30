# Is a part the wrong length, or is its surface damaged?

A damaged patch on a screw can fool a detector that estimates length from the total number of visible pixels. In one bag the old warning marked 15,388 pixels for a defect covering 805. We now line up each part and ask two questions. Does the pair have the expected lengths? Where does the surface differ from normal examples?

## Training and prediction

The optional `--length-context` review follows [paired views](SITE_PAIRED_VIEWS.md). It requires a qualified inventory with two recurring lengths. Only screw bags supplied that evidence. It uses no product names or annotated defects for training.

1. The existing length detector found clear pairs in 223 of 360 normal training photos. It identified two lengths of 56 and 82 pixels on half-size images. We aligned the two parts to median templates. Each aligned midpoint receives its provisional class from the automatically generated length mask.
2. A small neural classifier uses brightness, local contrast and variation along each part to predict the probability of the longer class. We expect the two probabilities to add to one. If the sum differs from one by more than 0.95 and an unresolved length warning exists, mark the two intervals where the lengths differ. This limits how much normal material gets highlighted.
3. When the difference is below 0.25, we look for damage instead. With both template correlations above 0.6, we inspect the section common to both lengths at full resolution. Every four pixels we compare color, brightness variation and repeating texture with normal windows at the same or adjacent positions. We use the third nearest example. The cutoff is the validation median plus six median absolute deviations. If the worse part's average exceeds this cutoff, we mark just its unusual intervals.
4. If that check finds nothing, a [network that predicts the opening from the exterior](SITE_COMPACT_CORE.md) checks the compact parts. We require positive exterior evidence and a brighter opening than the maximum positive prediction error on the normal training and validation crops. The prediction uses the radius of the learned template.

The review only changes empty predictions or warnings whose area still matches the recorded local length warning. Matching areas cannot guarantee matching masks. The thresholds, feature scaling, texture analysis and outline shapes are engineered. Test errors informed these decisions.

## What worked

We first tried requiring a length warning in at least three of four reflected views. Structural Dice improved to 65.433 / 62.590%, but the detector lost four logical hits at seed 42 and one at seed 7. We discarded that rule. The new review retains all previous logical hits.

| Step | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Mean Dice per damaged photo (%) |
|---|---:|---:|---:|---:|
| Previous | 94.287 / 90.663 | 61.843 / 59.871 | 93.664 / 90.065 | 49.132 / 48.642 |
| Length intervals | 94.776 / 90.992 | 61.843 / 59.871 | 94.140 / 90.386 | 49.132 / 48.642 |
| Local surface | 94.767 / 90.978 | 65.505 / 63.511 | 94.220 / 90.467 | 53.076 / 52.153 |
| Compact opening | 94.767 / 90.978 | 67.979 / 63.665 | 94.288 / 90.470 | 54.192 / 53.269 |

Pairs give seeds 42 and 7. On the 805-pixel example the second run now marks 941 pixels, overlapping 726. The first run previously missed it and now overlaps 789 pixels. On another example the opening check reduced a 9,852-pixel warning to 377 pixels, overlapping 339 of 364 defective pixels.

The review increased physical hits from 59 / 58 to 65 / 62 of 82. Logical hits stayed at 117 / 109 of 137. Healthy alarms stayed at 3 / 1 of 122. The surface check added misplaced warnings on one and two previously missed logical photos. Structural Dice still falls short of 85% in both runs.

## Reproduction

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.site_inventory_route --length-context .artifacts/cross/screw_bag
```

A fresh command-line run refitted the inventory and reproduced all four columns on the 341 screw bag photographs at both seeds. A separate replay of the length check after adding shape guards preserved every row.

## Reviewing an apparent extra part

Use `--surplus-profiles` in place of `--length-context` for the additional comparison. This stage reuses the active candidates from the original neural inventory. It only acts when there is exactly one more candidate than expected and the original compact warning area still matches the incoming area.

We sample brightness along rays from each candidate's center and compare how it changes with distance and angle. Fourier magnitudes let a rotated part retain its description. We standardize the features using normal training examples and measure the distance to the fifth nearest normal example. The largest distance on normal validation images sets the cutoff.

If exactly one candidate exceeds the cutoff, check its template correlation. A weak candidate can be a reflection or a piece of background. Clear the surplus alarm in that case. If the template still supports the candidate, outline just that unfamiliar part. The training bank, inventory and threshold come from normal images. The representation, neighbor count and decision rules are engineered.

| Check | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Healthy alarms |
|---|---:|---:|---:|---:|
| Incoming | 94.767 / 90.978 | 67.979 / 63.665 | 94.288 / 90.470 | 3 / 1 |
| Reject weak outlier | 94.798 / 91.007 | 69.109 / 64.701 | 94.319 / 90.498 | 2 / 0 |
| Also isolate strong outlier | 94.798 / 91.007 | 69.883 / 65.411 | 94.339 / 90.517 | 2 / 0 |

Only two images changed per seed. The review cleared a 4,551-pixel warning on healthy bag 063. On damaged bag 072 it retained all 966 previously overlapping pixels while reducing the prediction from 4,551 to 1,517 pixels. The number of individual defects located did not increase. Mean structural Dice reached 54.708 / 53.785%.

We refitted the compact detector and the new normal reference, then replayed the review against the length experiment's counts. All three columns agreed with the prototype for every bag. The small number of changed images makes this weak evidence for generalization.
