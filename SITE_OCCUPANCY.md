# Learning how far a component extends in different directions

A circle treats every direction around a center equally. Fruit can sit against a wall or touch the next piece, so the same distance can be normal in one direction and surprising in another. The [previous check](SITE_EXCESS.md) could only use distance once it had identified a search area.

We trained a small neural network to answer a question at each location in the search area. Given the nearest component center and the location in the photograph, how likely is this spot to contain colorful material?

## How it learns

1. Use the same compartment, healthy landmark training and count checks as the distance comparison. The input never includes a product name.
2. Sample every fifth pixel in each direction. The network receives two offsets from the nearest center, scaled by the learned component size, and two image coordinates scaled by the longer image side. It never sees the pixel's color as an input.
3. Learn to predict whether saturation exceeds the level estimated from healthy photos. This teaches the network a typical footprint without tracing fruit by hand.
4. Interpolate the scores back to the full image. Look for connected patches of colorful material where the model expects very little. Measure how surprising healthy colored pixels can be using the median of per-photo 99th percentiles. Compare with the 98th percentile as a sensitivity check.
5. Require a larger patch than any observed in healthy training and validation. As before, only replace a previous prediction if the candidate is more than twice as large.

The network replaces the circular boundary. The search area, color representation, confidence checks and replacement policy still involve manual choices. Absolute coordinates may also make the model sensitive to a different camera setup.

## Reproduction

Set the roots array to the juice_bottle, breakfast_box, screw_bag, pushpins and splicing_connectors directories.

```bash
python -m normal_parts.site_occupancy_check "${roots[@]}"
python -m normal_parts.site_occupancy_results "${roots[@]}"
python -m unittest tests.test_site_occupancy tests.test_site_excess
```

The first command refits both seeds, reports validation errors and compares proposed pixel counts with the archive. The second applies the new method to the same [starting predictions](SITE_SILHOUETTE.md) as the distance experiment and checks the source annotation areas. Earlier stages use saved counts. This experiment replaces the distance check and should run directly after the silhouette review.

## What improved

Only breakfast boxes qualified in either run. The table gives seeds 42 and 7. We compared predicted probabilities with actual material presence on the same sampled pixels across all 62 healthy validation boxes. Lower mean squared error is better. These images also help set the alarm threshold, so this measures prediction before thresholding on validation data.

| Predictor | Mean squared error |
|---|---:|
| Fraction of healthy training images with material at this pixel | 0.09414 / 0.09410 |
| Fraction at this distance from a center, rounded to one pixel | 0.04676 / 0.04554 |
| Neural prediction from offsets and position | 0.04277 / 0.04135 |

The network reduced error by 8.5% and 9.2% relative to distance alone. A second fit reproduced the archived test proposal counts in both runs.

| Method | Pooled box structural Dice | Mean Dice per damaged box |
|---|---:|---:|
| Previous distance check | 88.96% / 88.34% | 62.44% / 63.27% |
| Neural, 98th percentile | 89.00% / 88.33% | 62.57% / 63.38% |
| Neural, 99th percentile | 89.00% / 88.46% | 62.54% / 64.08% |

The 99th percentile improved pooled and mean Dice over the previous distance check in both runs. Box 010 improved from 93.85% and 93.72% to 95.03% and 94.88%. Box 017 improved from 67.27% and 66.93% to 74.88% and 79.17%. The second run also changed 008 from 29.30% to 93.23% and 016 from 74.47% to 70.89%. On 016 it found more damaged pixels but included too much healthy material.

No healthy alarms, logical predictions or complete miss counts changed. We examined benchmark failures and compared settings on those same photos. A blind test is still needed, and only one product exercised this check.
