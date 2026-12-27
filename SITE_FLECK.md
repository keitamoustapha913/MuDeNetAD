# What did the surface network notice before making its decision?

A network trained to outline simulated damage can score a real defect as healthy even when its internal response is unusual. We measured how far the features just before the final prediction differ from those of healthy components. This recovered small parts of three additional damaged breakfast boxes across two runs.

## Comparing the layers

We reuse the [component surface training procedure](SITE_BRUISE.md). Within each learned crop, we sample healthy features and estimate their mean and covariance. Regularized whitening downweights directions with large natural variation. We take the length of the resulting feature vector, smooth over three by three positions and require a score above the healthy validation maximum. We keep the earlier minimum center confidence check. We follow the connected region above one third of the local maximum and map it back to the original photograph.

Only empty masks remaining after the [thin shadow and material checks](SITE_RECOVER.md) are eligible. Each pair below gives seeds 42 and 7. A wrong location means newly highlighted pixels with zero intersection on a defective photo.

| Features | Additional correct localizations | Wrong locations | Additional healthy alarms |
|---|---:|---:|---:|
| Early local features | 0 / 0 | 0 / 3 | 0 / 1 |
| Wider context | 1 / 1 | 0 / 3 | 0 / 0 |
| All features together | 2 / 0 | 0 / 3 | 0 / 0 |
| Last hidden layer | 1 / 2 | 0 / 0 | 0 / 0 |

The last hidden layer produced the most consistent improvement across runs. Its correct detections were different photos in the two runs, so the evidence for any individual recovery is weak. These comparisons informed selection and require blind replication.

| Seed | Photo | Marked pixels | Predicted pixels | Overlap |
|---|---|---:|---:|---:|
| 42 | 055 | 678 | 264 | 262 |
| 7 | 060 | 506 | 500 | 387 |
| 7 | 069 | 1,191 | 582 | 547 |

## Results

| Measurement | Seed 42 | Seed 7 |
|---|---:|---:|
| Mean structural Dice per damaged box | 42.96% → 43.57% | 45.48% → 47.03% |
| Structural misses out of 90 boxes | 33 → 32 | 29 → 27 |
| Pooled box structural Dice | 86.91% → 86.92% | 86.39% → 86.42% |
| Structural misses across all 432 damaged products | 65 → 64 | 65 → 63 |
| Healthy alarms across 575 products | 9 | 9 |

Both runs passed all 15 pooled thresholds. Removing one photo at a time left 13 and 12 thresholds consistently above target. The five-product audit checks annotation areas and score arithmetic. Earlier stages use archived counts.

## Reproduce

The first two commands fit the component detector and the surface network from healthy images and check the selected feature representation against saved counts. The final command compares all representations and verifies the annotation areas.

```sh
python -m normal_parts.site_fleck_check "$BOX" 42
python -m normal_parts.site_fleck_check "$BOX" 7
python -m normal_parts.site_fleck_results "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
```
