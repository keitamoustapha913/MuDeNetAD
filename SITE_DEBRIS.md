# Finding material left outside the expected inventory

The [edge reconstruction checkpoint](SITE_INDENT.md) missed all 4,985 marked pixels in screw-bag photo 068. The earlier component detector located the familiar pieces. Two additional pieces had darker surfaces and weak evidence for the familiar circular pattern. Looking only for bright metal or changes to the expected count missed the extra material.

## Learn from the detector's own examples

On every fourth healthy training photo, combine the existing compact component and elongated part predictions into a foreground mask. These masks supply approximate training labels. A convolutional network learns to predict this foreground from local contrast and changes in edge direction at several scales. We vary log contrast during training. Absolute brightness is excluded. The neural network can recognize detail on darker surfaces, but it can also learn mistakes in the approximate labels.

On a photo with no prior warning, look for connected regions where the network sees material outside the estimated inventory. Discount evidence next to existing parts and ignore the enclosure perimeter. Rank regions by the sum of their distance-weighted probabilities.

An alignment error can leave part of a normal screw outside its predicted mask. At seed 42 a single healthy validation photo produced a raw score of 2,997. This exceeded the response to every previously missed defect. The adjusted score subtracts 1.5 times the shortfall between the median healthy foreground area and the current estimated area, with no penalty for positive excess. Calibrate each score against its own maximum on 60 healthy validation images. Accept the strongest region if either score passes. The distance rule, penalty and decision to combine the scores are engineered and informed by retrospective experiments.

## Screw-bag replay

Pairs give seeds 42 and 7. Pooled scores include healthy alarms.

| Stage | Logical Dice (%) | Structural Dice (%) | Mean per damaged photo (%) | Complete physical misses |
|---|---:|---:|---:|---:|
| Previous | 94.00 / 93.96 | 66.81 / 65.39 | 53.02 / 55.06 | 17 / 15 |
| Raw score | 94.00 / 94.00 | 66.81 / 67.22 | 53.02 / 56.85 | 17 / 13 |
| Adjusted score | 94.04 / 94.00 | 69.56 / 66.78 | 56.51 / 55.99 | 13 / 14 |
| Either score | 94.04 / 94.00 | 69.56 / 67.22 | 56.51 / 56.85 | 13 / 13 |

Both fits recovered logical photos 060 and 064 and structural photos 066 and 068. On 068 the two masks recovered 2,517 and 3,281 annotated pixels. Seed 42 also recovered structural photos 059 and 065. The adjustment alone lost the new warning on 066 at seed 7. The raw score preserved it. Healthy alarms stayed at 13 and 14. Combined Dice reached 93.60% and 93.54%.

## Verification

A second fit regenerated the training masks using the same upstream models. Both calibration limits and both component decisions matched across all 341 photos per seed. A separate pass verified the combined mask against their pixelwise union on all 682 evaluations. Upstream predictions were cached.

With earlier counts for the other four products, pooled structural Dice reached 80.90% and 80.34%. Complete structural misses fell to 100 and 103 of 432. Both runs still passed 12 of 15 product targets. The two fits differ substantially in calibration. A full rerun and blind testing remain necessary.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --debris
python -m unittest tests.test_site_debris tests.test_site_enclosure
```
