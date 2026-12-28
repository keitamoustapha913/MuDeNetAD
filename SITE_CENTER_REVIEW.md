# Finding small defects on moving surfaces

After the [radial texture check](SITE_RADIAL_TEXTURE.md), the standalone detector completely missed 40 and 43 of 90 damaged breakfast boxes. Several marks were small enough to make little difference to pooled Dice.

## What changed?

When the previous prediction is empty, the detector examines the centers it learned from healthy photos. It uses two existing neural objectives from the hybrid experiments. Each run now fits its own networks on its own landmarks.

1. [Reconstruct local color and contrast](SITE_MANIFOLD.md) on 351 healthy training images. The largest healthy validation error varied from 98.52 to 60.47 across runs. Replacing the maximum with the 99th percentile of the 186 component peaks reduced the limits to 65.03 and 58.64. We exclude centers below the first percentile of validation confidence.
2. If reconstruction did not fire, [predict each patch from its neighbors](SITE_SURROUND.md). We train on every other healthy training photo and compare three window sizes with their respective maxima on 62 healthy validation boxes. The weakest retained center triggered every additional healthy alarm. We now require this center to exceed the limit at two or more scales and reach the lower quartile of the weakest healthy validation scores.
3. For each accepted peak, trace a connected patch. The final option raises the required fraction of peak strength from 25% to 35% for reconstruction and from 65% to 75% for neighborhood prediction.

Percentiles, the rank rule and outline choices are engineered. Test failures informed these comparisons. Agreement at two scales means two strong peaks on the same component, which may occur at different locations.

## Breakfast-box structural localization

Pairs give seeds 42 and 7. Pooled scores include false alarms on healthy photos.

| Check | Pooled Dice (%) | Mean per damaged photo (%) | Complete misses of 90 | Healthy alarms of 102 |
|---|---:|---:|---:|---:|
| Previous | 78.78 / 79.90 | 35.99 / 34.27 | 40 / 43 | 6 / 5 |
| Reconstruction maximum | 78.78 / 80.12 | 35.99 / 39.39 | 40 / 36 | 6 / 5 |
| Reconstruction percentile | 78.96 / 80.12 | 40.33 / 39.39 | 34 / 36 | 6 / 5 |
| Also use neighborhoods | 78.82 / 80.08 | 45.10 / 42.93 | 25 / 29 | 11 / 7 |
| Guard weakest center | 78.98 / 80.14 | 44.94 / 42.00 | 26 / 31 | 6 / 5 |
| Tighter outlines | 79.02 / 80.21 | 44.86 / 42.37 | 26 / 31 | 6 / 5 |

The final option recovered 14 and 12 damaged photos without changing healthy or logical predictions. Tighter outlines lost part of the mark on 047. In the first run the overlap shrank from 1,776 to 917 of 2,391 pixels. Combined Dice on boxes reached 83.60% and 82.89%.

Across five products the standalone detector reached 67.63% and 66.97% structural Dice, 87.58% and 87.23% combined Dice and unchanged logical Dice of 89.69% and 89.40%. Complete physical misses fell from 210 in both runs to 196 and 198.

## Verification

We refit both surface networks for each seed using the previous landmark detectors. Direct inference reproduced all five options on every box compared with cached fields and points, covering 2,750 mask comparisons. We reused earlier counts for the other four products. The full command follows.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --centers
python -m unittest tests.test_site_center_review
```
