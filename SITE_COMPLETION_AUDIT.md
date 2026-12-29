# Does learning product composition also locate physical damage?

The [item inventory experiment](SITE_PART_INVENTORY.md) reached the logical target on five products. A physical defect can change what an item looks like without changing its count, location or relationships. A broken item can also look absent and cause a much larger warning than the actual damage.

## Evaluation

The [full audit](normal_parts/site_set_completion_check.py) includes 575 healthy products, 561 logical anomalies and 432 physically damaged products. The detector receives the same inputs and settings regardless of defect class. Class labels select groups for scoring only. Each pooled score counts false positives on healthy products once. The combined score pools the actual predicted, reference and overlapping pixel counts over all photos. Mean Dice gives each defective photo equal weight, including misses.

The optional [local appearance check](normal_parts/site_local_appearance.py) estimates typical brightness, two color differences and texture at each position on a quarter-resolution image. We use every fourth normal training image to estimate how those four measurements vary together. A small diagonal term keeps the covariance invertible on uniform backgrounds. We smooth the resulting Mahalanobis distance over a three by three neighborhood.

Healthy validation images determine the 99.9th percentile of the smoothed distances and the largest connected area above that threshold. On a new photo we keep components larger than this area. The check applies only where the previous detector left the entire photo blank. It cannot correct an oversized warning.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction). Use `--all-defects` for the baseline alone or run both with the command below.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --local-appearance "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```

The class-specific lines give pooled Dice, mean Dice, number of defective photos with overlap and healthy alarms. Each pair uses classifier seeds 42 and 7. As before, discovery is shared.

## Results without the extra appearance check

| Collection | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Structural overlap |
|---|---:|---:|---:|---:|
| Juice bottle | 83.065 / 83.065 | 64.379 / 64.379 | 80.410 / 80.410 | 39 / 39 of 94 |
| Breakfast box | 80.700 / 81.383 | 52.927 / 54.985 | 73.773 / 74.736 | 28 / 30 of 90 |
| Screw bag | 81.116 / 80.405 | 2.920 / 2.895 | 68.114 / 68.423 | 27 / 27 of 82 |
| Splicing connectors | 87.389 / 87.395 | 25.626 / 25.626 | 82.011 / 82.017 | 35 / 35 of 85 |
| Pushpins | 91.545 / 91.168 | 17.483 / 17.402 | 90.330 / 89.706 | 10 / 13 of 81 |
| **All** | **83.502 / 83.418** | **33.916 / 35.766** | **75.694 / 76.068** | **139 / 144 of 432** |

Eight of 15 pooled targets pass at both seeds. Pushpins illustrate why combined Dice can be misleading. Their logical defects contribute enough pixels to exceed 89% combined Dice while most physical defects have zero overlap.

## Does checking blank predictions help?

| All five | Baseline | With appearance check |
|---|---:|---:|
| Pooled logical Dice (%) | 83.502 / 83.418 | 83.531 / 83.458 |
| Pooled structural Dice (%) | 33.916 / 35.766 | 34.277 / 36.143 |
| Pooled combined Dice (%) | 75.694 / 76.068 | 75.754 / 76.141 |
| Mean structural Dice (%) | 13.346 / 13.866 | 15.273 / 15.670 |
| Mean combined Dice (%) | 44.320 / 44.616 | 45.693 / 45.947 |
| Logical misses | 61 / 63 | 55 / 56 |
| Structural misses | 293 / 288 | 279 / 275 |
| Healthy alarms | 10 / 14 | 19 / 23 |

Each run recovered 20 defective photos at the cost of nine extra alarms, one bottle, four bags and four pushpin trays. No additional target passed. We keep this comparison optional.

## Largest source of pixel error

In the first run the 82 damaged screw bags contained 148,078 annotated pixels. The baseline marked 2,577,796 pixels, of which only 41,983 were correct. A single whole-bag warning covers 126,701 pixels. It appeared on 20 damaged bags in the first run and 18 in the second. The same warning appeared on 49 and 48 logical cases, often correctly indicating missing contents. Suppressing every broad warning would sacrifice much of the logical performance. The next experiment should check whether enough of an apparently absent item remains visible to locate damage instead.

## Verification and limits

We ran the existing selected methods on all 432 structural photos using the previously discovered groups and combined those rows with the earlier healthy and logical replay. We checked reference areas against the independent audit on all 1,568 photos. The implementation of the extra check matched the prototype pixel counts on cached images for every row and seed. The separate route evaluator reproduced the aggregate metrics. We did not retrain the complete command from scratch for this audit. The benchmark has informed development and these results describe the standalone pipeline only. The higher-scoring hybrid detector remains separate.
