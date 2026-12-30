# How much localization does a small grid lose?

The [expected-region experiment](SITE_EXPECTED_REGIONS.md) left small defects hard to outline. We separated three questions. Can a grid represent the shape? Can the detector find the right part of the image? Does using finer detail after an alarm improve the outline?

## Best possible mean Dice per defective photo

For this diagnostic alone we use annotations to rank grid cells by the fraction of each cell that is defective. We check the Dice of each prefix in that ranking. The [whole-region bound](SITE_CROP_IDENTITY.md#how-much-of-the-defect-can-the-proposed-regions-cover) explains why this finds the optimum. The calculation uses actual working-resolution pixel areas, including partial cells on nonsquare photos. Each number is a ceiling on mean per-photo Dice for binary nearest-neighbor grid masks. It is not a prediction or a pooled Dice score.

| Product | Logical 32 | Logical 128 | Structural 16 | Structural 32 | Structural 64 | Structural 128 |
|---|---:|---:|---:|---:|---:|---:|
| Juice bottle | 91.36% | 97.48% | 60.16% | 75.90% | 86.29% | 92.82% |
| Breakfast box | 94.06% | 98.46% | 62.83% | 77.39% | 87.15% | 93.41% |
| Screw bag | 83.88% | 95.90% | 48.90% | 68.94% | 82.71% | 90.75% |
| Splicing connectors | 87.78% | 96.77% | 54.69% | 73.03% | 85.48% | 91.93% |
| Pushpins | 77.96% | 93.38% | 32.30% | 53.35% | 71.89% | 84.91% |
| All five | 87.07% | 96.44% | 52.28% | 70.10% | 82.93% | 90.89% |

Even ideal 128 by 128 masks fall slightly short of 85% mean structural Dice on pushpins. Conversely, 32 by 32 cells could already represent most logical screw-bag annotations well. Poor logical results there cannot be explained by output resolution alone.

## A network that learns color deviations

The [experiment](normal_parts/site_grid_resolution.py) measures brightness and two color differences on a 128 by 128 image. Healthy training photos supply the mean, standard deviation and observed range at each location. A three-dimensional distance transform measures how far a color falls from any occupied bin in the training palette. Bins are four intensity units wide for brightness and three for each difference. The network receives seven log-compressed measurements, three standardized deviations, three distances outside the local range and one palette distance.

Each source reserves its last 48 healthy photos for unchanged examples and three synthetic variants. We change color, move a region within a photo or copy the same location from another healthy photo. The fine network trains on one 32 by 32 crop per example containing a random edited pixel when possible. The coarse network averages features and labels over four by four blocks, using the entire photo at 32 by 32. Thus training context and sampling also change. To isolate output aggregation we compare the same fine network before and after averaging its logits in four by four blocks.

Every fold fits the classifier on four products and learns reference statistics and thresholds from healthy images of the fifth. We rotate the target through all five. Alarm seeds must exceed the maximum on healthy validation images. Warnings grow through connected positive logits. Pairs show seeds 42 and 7.

| Method | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Mean combined Dice (%) | Defects overlapped | Healthy alarms |
|---|---:|---:|---:|---:|---:|---:|
| Coarse network | 21.98 / 22.93 | 10.82 / 11.45 | 20.93 / 21.83 | 10.19 / 10.01 | 167 / 158 | 10 / 7 |
| Fine network, averaged output | 24.79 / 26.05 | 12.89 / 12.23 | 23.66 / 24.64 | 11.17 / 10.76 | 184 / 195 | 6 / 9 |
| Fine network, native output | 16.25 / 19.98 | 8.07 / 9.91 | 15.46 / 19.03 | 5.82 / 7.71 | 101 / 138 | 9 / 10 |
| Mean of coarse and fine logits | 22.31 / 23.87 | 10.71 / 11.41 | 21.22 / 22.68 | 9.63 / 10.19 | 156 / 161 | 7 / 7 |

Pooling the fine scores before calibration recovered 83 / 57 more defective photographs than thresholding individual fine locations. The ability to draw a more precise outline does not guarantee a reliable alarm.

## Refining only after the alarm

We expanded each pooled warning back to the fine grid. Trimming retains just the fine cells with positive logits inside that warning. Growing also includes connected positive neighbors outside the warning. The final control adds independent fine alarms.

| Rule | Mean structural Dice (%) | Pooled structural Dice (%) | Combined Dice (%) | Structural hits out of 432 | Healthy alarms out of 575 |
|---|---:|---:|---:|---:|---:|
| Pooled warning | 8.04 / 7.04 | 12.89 / 12.23 | 23.66 / 24.64 | 59 / 67 | 6 / 9 |
| Trim | 8.76 / 7.87 | 12.55 / 12.12 | 23.01 / 23.99 | 59 / 67 | 6 / 9 |
| Grow | 8.57 / 7.55 | 12.65 / 11.85 | 23.26 / 24.08 | 59 / 67 | 6 / 9 |
| Grow and add fine alarms | 9.20 / 8.34 | 12.57 / 11.85 | 23.25 / 24.01 | 64 / 78 | 12 / 14 |

As a separate check, using native fine alarms only on blank [patch inventory](SITE_PATCH_INVENTORY.md) predictions recovered 14 / 21 additional defective photos and introduced 7 / 10 additional healthy alarms. Combined Dice moved from 34.74 / 35.20% to 34.74 / 34.99%. Neither unconditional union nor giving priority to fine predictions improved pooled combined Dice. We kept these checks experimental. The large gap to the ideal grid bounds points to recognition and alarm quality as the more immediate limitations.

## Verification and reproduction

We repeated all 20 classifier fits from cached features and reproduced their output arrays exactly. Recomputing the features from cached 128 by 128 images reproduced the source inputs, synthetic labels and queries. Replaying outline refinement and inventory combinations reproduced every per-image pixel count. The tests include an exhaustive comparison on a small uneven grid.

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order. The optional blend also fits the inventory model.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_grid_resolution "${roots[@]}" --blend
python -m unittest tests.test_site_grid_resolution tests.test_site_expected_regions tests.test_site_transfer_residual
```
