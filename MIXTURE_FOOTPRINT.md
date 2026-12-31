# Following a visible material boundary after a mixture warning

When one ingredient disappears from a mixture, the remaining ingredient may still occupy much of its usual region. The previous detector highlighted the entire learned region. On 22 breakfast photos it returned the same 51,890 pixels despite substantial variation in the boundary between the two adjacent materials.

## Why the first approach failed

Reusing the low-resolution region classifier gave inconsistent results. For example, on logical 014 at seed 42, keeping pixels above 0.5 within the expected region reduced Dice from 83.5% to 71.9%. The coarse classifier uses neighborhoods that can include several materials. We switched to a finer classifier using color and texture at three scales. With the same probability cutoff, Dice on 014 reached 90.2%.

A second problem arises when an entire material disappears. On logical 037, blindly trimming to visible material reduced Dice from 97.2% to 21.7%. The correct location in this case is the expected region. Evidence of substantial remaining material is essential.

## Decision learned from healthy photos

1. Reuse the material discovery and adjacency checks. Only regions that share a boundary with another discovered material qualify. Isolated regions can have several separate items where trimming away an absent item would obscure the violation.
2. Train a separate [material classifier](normal_parts/material_extent.py) for each side. The interior supplies positive examples and nearby exterior patches supply negative examples. Only healthy training photos enter the optimizer.
3. On healthy validation photos, measure the fraction of the expected region where the network assigns probability above 0.5. Set the minimum coverage to the first quartile minus 1.5 times the interquartile range, with a lower bound of 50%.
4. Apply this check last, and only if the previous mask exactly equals one learned region. If coverage meets the minimum, return the visible portion inside that region. Otherwise keep the expected mask. Empty, partial, unrelated and multi-region predictions pass through unchanged.

The coverage statistic, adjacency test, sampling scheme and decision to refine whole regions are engineered. The classifier receives no product names, manually entered positions or anomaly annotations.

## Results at seeds 42 and 7

| Measure | Before | After |
|---|---:|---:|
| Mean Dice on the 22 changed photos | 86.21% / 86.21% | 93.18% / 93.62% |
| Breakfast mean logical Dice | 86.20% / 86.45% | 88.05% / 88.41% |
| Breakfast pooled logical Dice | 89.68% / 89.71% | 91.16% / 91.28% |
| Breakfast pooled combined Dice | 89.58% / 89.61% | 90.69% / 90.79% |
| Five-product pooled logical Dice | 92.23% / 92.12% | 92.54% / 92.46% |
| Five-product pooled combined Dice | 91.86% / 91.77% | 92.14% / 92.07% |

All 22 changed photos improved at both seeds. Together they lost 16,402 / 18,961 correct pixels while removing 169,565 / 181,138 incorrectly highlighted healthy pixels. There were no structural changes. All 15 pooled thresholds held. Overlap remained 973 / 972 out of 993 defective photos with no alarms on 575 healthy photos.

These are incremental comparisons on a retrospective development benchmark. The replay uses earlier counts for unchanged stages. It checks annotation size, intersection and predicted area against the old values. Counts alone cannot prove spatial equality. The live detector checks equality pixel by pixel and never loads archived predictions.

## Rotation control

We rotated the training, validation and test images counterclockwise by 90 degrees, refit the material discovery and boundary networks, then reversed the predicted masks for scoring. The rediscovered region had 99.68% intersection over union with its original orientation. On logical photos 003 through 024 mean Dice improved from 86.15% to 92.83% / 92.09%. In this isolated check, each of those 22 improved and the other 17 whole-region examples stayed unchanged. The control supplies the rediscovered region as the prior. It tests the boundary step alone on the same photographs in a different orientation.

## Reproduction

Use the environment and roots from [the five-product notes](LIVE_INVENTORY.md).

```bash
python -m normal_parts.mixture_footprint_check "${roots[@]}"
python -m normal_parts.mixture_footprint_check --rotate "${roots[1]}"
for seed in 42 7
do
    python -m normal_parts.live_composition_check "$seed" "${roots[@]}"
done
```

The isolated audit tries every discovered shared region as a hypothetical prior on every test photograph. An entry on a healthy photo is a conditional outline, not an alarm. Each changed pair contains annotated size, intersection and predicted size before and after refinement. The archive retains the pairs that matched the previous final predictions. For the unrefined pipeline use `--without-mixture-footprints`.
