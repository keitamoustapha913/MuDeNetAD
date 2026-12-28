# Finding two parts of a split

Small dark marks are common on healthy fruit. A model trained on [simulated surface marks](SITE_SCAR.md) still missed several splits. We inspected the mistakes and found that shadows, stems and cavities can produce stronger individual warnings than a damaged surface.

## What we tried

We trained a convolutional network on 1,536 crops sampled from the region where the earlier model discovered repeated objects. A third stayed healthy. We drew irregular, tapered cuts on the others, varying curvature, width, shadow and bright edges. The network predicts which pixels changed. The region and scale come from the earlier model. Only the breakfast boxes qualified.

Looking for the strongest single warning was unreliable. A separate classifier trained on naturally dark patches and simulated cuts also flagged ordinary cavities. We therefore investigated whether several separated parts of a split could support one another.

1. Smooth the network predictions. Weight the square root of the local prediction by the difference between the strongest and weakest color channels, averaged over a neighborhood.
2. Keep up to 32 local peaks. Consider pairs separated by one to two estimated radii. The scale comes from the earlier surface check and was 64 pixels here.
3. Score each pair by its weaker peak. Compare the strongest pair with the maximum on 62 healthy validation images.
4. Sample 16 points between the peaks. Reject the pair if the smoothed color difference drops below the median from the healthy training region. This checks for a gap in the colored surface. It cannot prove the peaks belong to the same object.
5. Around each peak, follow the connected response above a tenth of its local value, within half a radius. Preserve all earlier nonempty masks.

The training images were healthy. People designed the synthetic damage, pairing, spacing, surface check and outline rules after examining benchmark failures. We compared several outline thresholds. The results are retrospective.

## Results

| Breakfast box stage | Mean structural Dice per damaged photo (%) | Complete misses of 90 | Healthy alarms of 102 |
|---|---:|---:|---:|
| Previous | 50.99 / 48.26 | 23 / 28 | 6 / 5 |
| Single peak | 50.99 / 49.63 | 23 / 26 | 6 / 8 |
| Pair | 51.98 / 49.66 | 21 / 26 | 6 / 6 |
| Pair with surface check | 51.98 / 49.66 | 21 / 26 | 6 / 5 |

Seed 42 recovered 052 and 056 with 60.07% and 29.15% Dice. Seed 7 recovered 053 and 056 with 69.38% and 56.03% Dice. The first run marked 1,540 pixels on 056 and only 408 overlapped the damage. Pooled structural Dice on boxes fell slightly from 86.5117% to 86.5113% in this run. In the second it rose from 86.1564% to 86.2380%. The final check changed no healthy or logical predictions.

Refitting the network reproduced its weights exactly for each seed. The new implementation reproduced the counts from the experimental fields for 118 and 124 previously empty predictions. Other predictions were carried forward from the [shuffle replay](SITE_SHUFFLE.md). Only 056 improved in both runs. These are limited data for assessing generalization.

## Reproduction

Compare shuffle_location, split_single, split_pair and split_surface.

```sh
python -m unittest tests.test_site_split
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --split
```
