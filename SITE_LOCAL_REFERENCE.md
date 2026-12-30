# Which parts of a warning look normal in similar photos?

At seed 42, 11 full-image predictor alarms accounted for 1,108,895 of 1,114,295 falsely marked pixels on healthy connectors. The [gap experiment](SITE_INVENTORY_ROUTE.md) can fill a blank prediction, but it cannot narrow a broad one. Some ordinary changes in shape and position looked unusual to the network even though similar healthy photos were available.

## Comparing against healthy examples

For each photo, the [local reference check](normal_parts/site_local_reference.py) retrieves the ten closest healthy training photos by Euclidean distance across the 32 by 32 grid of color means and standard deviations. Each cell can match a different one of those photos at the same position. Inside an existing warning we keep cells whose interpolated distance is at least 15% of the largest distance in that warning.

A part can look ordinary in isolation and still be wrong for its surroundings. We therefore also try preserving the entire original warning if the network makes unusually large errors predicting regions from one another. We compare this with three alternatives using only distances. Each measure uses either the maximum on healthy validation images or their mean plus four standard deviations. The latter is a heuristic. We investigated thresholds retrospectively. The inventory path keeps its existing predictions.

## Results on 1,568 photographs

Pairs give seeds 42 and 7. Pooled Dice includes healthy predictions. The rows follow command output order.

| When to preserve the original warning | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Always, previous gap result | 63.338 / 63.642 | 27.170 / 29.871 | 59.733 / 59.853 |
| Never, trim every regional warning | 63.267 / 62.087 | 35.328 / 36.076 | 60.647 / 59.552 |
| Prediction error above maximum | 64.770 / 64.246 | 30.001 / 31.767 | 61.625 / 61.025 |
| Prediction error above mean + 4 SD | 66.064 / 64.517 | 33.538 / 33.995 | 63.136 / 61.435 |
| Mean distance to closest photo above maximum | 63.072 / 61.977 | 33.640 / 33.951 | 60.399 / 59.248 |
| Mean distance to closest photo above mean + 4 SD | 61.851 / 60.849 | 34.945 / 35.724 | 59.386 / 58.457 |
| Mean local distance above maximum | 65.872 / 64.060 | 32.484 / 33.498 | 62.741 / 61.064 |
| Mean local distance above mean + 4 SD | 66.105 / 64.505 | 33.331 / 33.957 | 62.909 / 61.412 |
| Root mean square distance to closest photo above maximum | 64.497 / 63.212 | 33.072 / 33.605 | 61.579 / 60.296 |
| Root mean square distance to closest photo above mean + 4 SD | 63.405 / 62.234 | 34.921 / 35.650 | 60.818 / 59.728 |

The fourth row improved pooled Dice across both runs. The local distance control in row eight performed similarly, so the results do not establish that the neural predictor was necessary. Mean combined Dice per defective photo rose from 27.756 / 27.163% to 28.706 / 27.657%. Mean logical Dice changed from 39.973 / 39.236% to 40.519 / 39.151%, a small decline in the second run. All policies kept the same 358 / 349 logical hits, 133 / 129 structural hits and 55 / 49 healthy alarms. This check cannot recover a missed defect.

## Reproduction

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -u -m normal_parts.site_inventory_route --local ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{splicing_connectors,pushpins}
```

We refitted the regional, outline and foreground networks on cached grids, layouts and region proposals. The unchanged screw bag inventory counts came from the earlier verified run. Predicted, annotated and correctly localized pixel counts matched the replay for every image and every policy at both seeds.

Across all five products the fourth row removed 4,689,396 / 3,477,758 incorrect pixels and 892,214 / 967,297 correct pixels. On healthy connectors the marked area fell from 1,114,295 / 439,640 to 449,975 / 167,960 pixels. On pushpins alone the method discarded 191,018 / 231,880 correct pixels. Preserving fine boundaries and finding missed defects remain open problems.

The [patch recovery experiment](SITE_PATCH_RECOVERY.md) tests whether the same reference photos can help a classifier detect previously missed defects.
