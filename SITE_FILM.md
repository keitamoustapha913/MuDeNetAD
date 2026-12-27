# Learning broad surface changes from translucent overlays

On breakfast box 013, the [previous review](SITE_ZONE.md) covered only 178 of 6,417 marked pixels in the first run. A strip crossed the fruit, leaving the underlying texture visible. Local prediction errors were strong in a few places along the strip. Following a single peak captured very little of its extent.

## How the training example works

We generate a curved strip at a random angle, position and width on a healthy component crop. We blend in a gray value at 9–36% opacity and soften the edges. We know the strip's shape because we drew it. No actual defect annotations enter training.

An eight-layer convolutional feature extractor uses several spacings between its filters to see both fine detail and more distant changes. It receives brightness, two color channels and their differences from three neighborhood averages. A final layer predicts a score at each location on a 48 by 48 grid. Three of the nine crops in each batch remain clean.

For the main experiment we average the scores of two networks trained with seeds 42 and 7. We sum the positive scores on each component to measure how much evidence supports a change. The limit is the higher of two healthy-data measurements.

- The maximum on validation crops and reliable training crops.
- The tenth percentile on artificial overlays drawn on healthy validation crops.

The first limit was 158.03, and the second was 1,387.41. Using the first alone with the earlier confidence filter added five healthy alarms. Using all training crops placed the limit at 1,963.77 because of one poorly localized component. The simulated examples provide a separate way to calibrate the expected strength of an extended change.

## Why learn where the components occur?

Severe damage made the landmark detector uncertain on box 048. The component scored 0.20, below the weakest accepted validation landmark at 1.40. Its location matched healthy training landmarks exactly.

We store the positions of reliable neural detections on healthy training photos. For each expected validation landmark, we measure the distance to the nearest stored position. The largest distance was 9.42 pixels. We apply that tolerance to new detections, even when their appearance makes the detector uncertain. This rejected an unrelated region on healthy box 023 while accepting the damaged component on 048.

We project the connected positive region nearest the strongest interior response. The new proposal replaces the earlier mask only if it covers more pixels. That rule can replace a correct warning with an incorrect one.

## Results

| Damaged box | Previous Dice, run 42 | Previous Dice, run 7 | Updated Dice in both | Marked pixels | Predicted pixels | Overlap |
|---|---:|---:|---:|---:|---:|---:|
| 013 | 5.06% | 21.23% | 92.22% | 6,417 | 6,877 | 6,130 |
| 036 | 69.58% | 53.64% | 88.11% | 6,525 | 5,916 | 5,481 |
| 048 | 0.80% | 53.76% | 83.68% | 7,209 | 5,217 | 5,199 |
| 070 | 69.25% | 69.66% | 89.57% | 10,239 | 8,555 | 8,417 |

Both incoming runs use the same new surface models. Only these four damaged photos changed. Mean structural Dice per damaged box rose from 54.02% / 56.98% to 56.35% / 58.70%. All four already had some overlap, so the complete-miss count stayed at 16 / 13 on boxes and 31 / 27 across all products. Healthy alarms stayed at nine of 575.

## What changes with other training starts?

The second pair, trained with seeds 13 and 31, also improved the four outlines. With the same calibration procedure, its threshold was 1,834.24. It incorrectly replaced a good warning on damaged box 021 with an unrelated 3,944-pixel region. Including even poorly located training crops in the calibration instead raised its threshold to 2,051.83 and prevented this error. With matched calibration, mean structural Dice per damaged box was 55.66% and 58.09%, with 17 and 14 complete misses. The archived results distinguish the matched calibration from that alternative.

Only breakfast boxes met the existing landmark eligibility criteria. The other four products retained their previous masks. The strip generator, cutoff percentile and larger-mask rule were chosen during retrospective development. The location check uses nearest neighbors of neural landmarks. This experiment does not establish fully neural reasoning or generalization to unseen products.

## Reproduction

The first command learns from the extracted healthy photographs and checks both archives of proposal counts. The second combines archived earlier results, verifies source annotation areas and tests sensitivity to removing one photo.

```bash
roots=(juice_bottle breakfast_box screw_bag pushpins splicing_connectors)
python -m normal_parts.site_film_check "${roots[@]}"
python -m normal_parts.site_film_results "${roots[@]}"
```

For inference, call `Film.learn(train, val)` with healthy image arrays. If a model is returned, call `model.refine(image, previous_mask)`. No product name or hand-specified component coordinates are required.
