# Can the other object predict where this one should end?

The [length presence experiment](SITE_FAMILY_COMPLETION.md) warned about most of a screw bag when a length was absent. A short screw in place of a long one needs a much smaller warning. This diagnostic separates evidence of a missing object from disagreement about its endpoint.

## Learning the comparison

Only screw bags qualified for the compact template and two recurring lengths. We reused the [dense endpoint detector](normal_parts/extent_dense.py) with lengths discovered on every third healthy training photo. Repeated contour agreement gave training coordinates in 163 of 360 photos. We trained the center and endpoint networks separately at seeds 42 and 7.

Each object becomes an aligned strip of 106 positions. A position is occupied if it precedes the measured endpoint. The [new comparison](normal_parts/site_profile_completion.py) hides each strip and predicts occupancy from the other strip using the same weights learned on four other product collections in the [set experiment](SITE_SET_COMPLETION.md). Healthy target training pairs supply the reference profiles and evidence for choosing predictors. The local control takes the closest normal length independently. The direct control subtracts the visible profile from the expected inventory at every position.

We keep compact alarms first. A weak second detection triggers the broad inventory mask. A strong third detection invokes the existing extra-object outline. Otherwise we project only intervals where observed occupancy disagrees with the prediction by more than 0.5. The minimum number of changed positions is calibrated separately per method using healthy validation pairs, copies of the other endpoint and synthetic endpoints spread across the strip. We maximize the difference between synthetic detection rate and healthy alarm rate. Using the 95th percentile of healthy disagreement alone previously gave 130 and 90 hits, motivating this calibration.

## Logical localization on screw bags

Pairs give seeds 42 and 7. Pooled Dice includes healthy false positives. Mean Dice includes zeros for missed defective photos.

| Method | Pooled Dice (%) | Mean Dice (%) | Any overlap / 137 | Healthy alarms / 122 |
|---|---:|---:|---:|---:|
| Previous joint presence | 57.261 / 57.261 | 30.677 / 30.677 | 80 / 80 | 7 / 7 |
| Independent lengths | 79.095 / 79.939 | 46.911 / 46.527 | 99 / 100 | 26 / 23 |
| Transferred prediction | 79.574 / 80.406 | 66.769 / 67.040 | 132 / 132 | 14 / 18 |
| Direct subtraction | 79.568 / 80.407 | 67.120 / 67.402 | 133 / 134 | 17 / 19 |

The endpoint comparison itself handled 62 logical photos in each run, overlapping 57. It produced 8 and 12 healthy alarms. Earlier decisions accounted for the other six healthy alarms per seed. The weak second detection marked 14 and 13 logical photos, including all 12 remaining large masks above 30,000 pixels, with no healthy alarms. Mask area alone cannot establish the true defect type.

Context helped substantially compared with independent lengths. Direct subtraction had slightly higher mean Dice and more healthy alarms. These results do not establish an advantage for neural reasoning over a direct inventory check. The paired detector still relies on two length modes, engineered alignment, and hand-designed rules for missing and extra objects.

## Standalone five-product results

| Method | Pooled logical Dice (%) | Mean Dice (%) | Any overlap / 561 | Healthy alarms / 575 |
|---|---:|---:|---:|---:|
| Previous joint presence | 32.771 / 33.037 | 12.396 / 12.552 | 182 / 183 | 33 / 32 |
| Transferred profiles | 39.351 / 39.795 | 21.210 / 21.432 | 234 / 235 | 40 / 43 |

The four unchanged collections use the earlier region predictions. We replayed both fitted endpoint models on validation and test images, reloaded the annotations and matched all 259 screw-bag rows per seed. The five-product summary reuses the other four collections' cached scores. This retrospective logical experiment does not evaluate structural damage or change the stronger hybrid detector.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --profiles "${roots[@]}"
python -m unittest discover -s tests -p 'test_site_*completion*.py'
```

Profile columns are independent, transferred and direct. The routed aggregate uses transferred prediction.
