# Finding a puncture by learning which surroundings fit a surface

The [repeated-error predictor](MARK_PREDICTION.md) needs two strong points. On breakfast photo 061 the [contrast search](MARK_CONTRAST.md) returned a single point inside the puncture. Its small dark center looked similar to a healthy dimple or a seam. Many visually similar healthy examples had a nearby boundary where two pieces met. This suggested asking whether the center made sense given a wider neighborhood.

## Training from healthy pairs

For each candidate, sample 48 evenly spaced points on each of 11 circles of radii 0, 3, 6, 9, 12, 16, 22, 30, 40, 50 and 60 pixels. Concatenate the mean and standard deviation of each color channel. The zero-radius samples all refer to the central pixel.

The network receives the seven inner profiles paired either with their real four outer profiles or with another draw's outer profiles. It learns to distinguish these examples using 8,424 healthy training candidates. We shift the outer profiles by one row in a randomly sampled batch. Some swapped pairs can still be visually compatible. Neither defect labels nor fruit locations enter this training.

A high mismatch score alone sometimes identified healthy material boundaries. We multiply the raw logit by the distance in color between the center and the average of the two closest exterior rings, divided by one plus their mean within-ring standard deviation. This gives less weight to a difference when nearby material already varies widely. We require more than twice the highest weighted score on healthy validation images. Nonpositive calibration disables the check.

We inspect only otherwise empty masks after the existing repeated-error check. Inside a disk of radius half the patch width we keep pixels closer in color to the center than to the exterior average, retaining the connected component touching the center. This rule uses no fixed foreground color.

## What changed on the benchmark

Pairs give seeds 42 and 7. These controls use the same search locations on 62 healthy validation and 102 healthy test images. The puncture score is for the point inside the annotation on photo 061.

| Evidence | Validation maximum | Healthy test maximum | Score on 061 |
|---|---:|---:|---:|
| Color contrast alone | 16.99 / 16.99 | 18.17 / 18.17 | 10.02 / 10.02 |
| Neural mismatch alone | 5.67 / 6.41 | 9.00 / 9.34 | 5.81 / 3.91 |
| Weighted mismatch | 25.97 / 18.05 | 35.51 / 20.80 | 58.23 / 39.22 |

The validation maximum alone gave three healthy alarms per seed for the network and one for the weighted method. Doubling the weighted limit kept all healthy test photos clear and recovered the puncture at both seeds. The prediction covered 189 of 216 annotated pixels and included 79 healthy pixels, giving **78.10% Dice**. We recovered the same counts after turning the input by 90, 180 and 270 degrees and undoing the turn on output.

Two extra fits on the same extracted healthy profiles also located the puncture. Seed 13 gave the same 189 correct pixels out of 268 predicted. Seed 97 included 533 pixels with 189 correct, dropping to 50.47% Dice. Neither raised a healthy test alarm. This sensitivity limits the precision claim.

Fresh fits from the photographs reproduced every isolated proposal count and both limits for the breakfast collection. The [isolated proposals](normal_parts_mark_context_results.json) include a wrong location on structural 077 at both seeds. Earlier stages already supplied masks on 077, 048 and 046. Only 061 changed in the full replay.

| Measurement | Previous | With context |
|---|---:|---:|
| Breakfast structural misses out of 90 | 8 / 8 | 7 / 7 |
| Breakfast mean structural Dice | 66.35% / 65.64% | 67.22% / 66.51% |
| Five-product mean structural Dice | 74.74% / 74.60% | 74.92% / 74.79% |
| Five-product pooled structural Dice | 88.576% / 88.598% | 88.579% / 88.600% |
| Defective images with overlap out of 993 | 974 / 973 | 975 / 974 |

All 15 pooled thresholds held in the replay. Only breakfast boxes qualified for this surface search. The other categories retained their previous results. This is a retrospective one-image gain. Benchmark failures influenced the ring spacing, split point, score weighting, margin and outline comparisons. The learned mismatch and engineered checks work together. A fresh complete evaluation and a blind test remain separate checks.

## Reproduction

Use the environment and ordered roots in [the five-product setup](LIVE_INVENTORY.md). The first command measures the original single model on its own. The live detector now uses [candidate voting](MARK_CONTEXT_STABILITY.md). The second compares complete predictions with the recorded counts. Add `--without-mark-context` to the second command for the previous detector.

```bash
for seed in 42 7
do
    python -m normal_parts.mark_context_check "$seed" "${roots[@]}" --single --allow-partial
    python -m normal_parts.live_composition_check "$seed" "${roots[@]}"
done
python -m unittest tests.test_mark_context tests.test_mark_prediction
```
