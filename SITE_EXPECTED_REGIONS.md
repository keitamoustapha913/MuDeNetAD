# Can the detector represent a missing part?

The [whole-crop experiment](SITE_CROP_IDENTITY.md) required a visible region before it could issue a warning. A missing object can remove the region itself. We therefore assign every location to a region learned from healthy images, including locations with no visible object at inference. These are spatial partitions. The method does not establish that each region represents one object.

## Discovering regions

The [experiment](normal_parts/site_expected_regions.py) starts with the same 32 by 32 grid of color means and standard deviations as the [patch inventory classifier](SITE_PATCH_INVENTORY.md). For each location we concatenate three kinds of information.

* Its average appearance divided by the global training standard deviation with a floor of one.
* Its deviations across training photographs, scaled by the local standard deviation with a floor of three and divided by the square root of the number of training photos.
* Its normalized row and column multiplied by eight to favor spatially nearby locations.

Ward clustering groups locations whose appearances are similar and vary together. We cut the tree at 16 and 64 regions. Controls use 4 by 4 and 8 by 8 square grids. All products use the same settings. Locations can share a cluster even when they are disconnected.

## What could perfect selection achieve?

We use annotations for this diagnostic only. For each defective photo and partition, select the union of regions giving the highest possible Dice by the [purity ordering](SITE_CROP_IDENTITY.md#how-much-of-the-defect-can-the-proposed-regions-cover). Average over all defective images in the category, including misses. These are upper bounds for whole-region predictions at a single scale. They are not achieved scores or upper bounds on a system allowed to refine boundaries.

| Product | Logical, 64 squares | Logical, 64 learned | Structural, 64 squares | Structural, 64 learned |
|---|---:|---:|---:|---:|
| Juice bottle | 71.36% | 78.90% | 43.17% | 46.83% |
| Breakfast box | 81.04% | 86.89% | 44.57% | 41.62% |
| Screw bag | 56.27% | 55.21% | 30.18% | 28.37% |
| Splicing connectors | 66.55% | 60.07% | 37.27% | 31.57% |
| Pushpins | 53.54% | 53.51% | 13.89% | 11.58% |
| All five | 65.29% | 66.55% | 34.35% | 32.63% |

At 16 regions, mean logical ceilings were 49.03% for squares and 51.93% for learned regions. Structural ceilings were 17.57% and 18.36%. The earlier whole-crop ceiling was 18.98% logical and 7.10% structural. Much of the gain comes from covering every location and allowing more regions. At 64 regions the learned partition improves on squares for logical bottles and boxes only. Physical damage still needs finer outlines.

## Context and alarm calibration

We compare three convolutional classifiers trained on synthetic changes in the other four products. The target supplies its own healthy reference features and validation scores. The original shallow network has a 5 by 5 receptive field. A deeper control sees 11 by 11 cells. The wide model uses dilation rates 1, 2, 4 and 8 before its final ordinary convolution, giving it a 33 by 33 receptive field. Both deep networks start with identical weights and see identical batches for each seed.

For each region, average the raw network scores, then subtract its healthy validation mean and divide by its validation standard deviation with a floor of 0.25. Map these scores back to locations and average the two scales. A location must exceed the maximum healthy validation score. We compare region warnings alone and their union with the original peak-based outline.

The first version uses each validation photo to estimate its own mean and deviation. An unusually high value can pull the mean toward itself and inflate the deviation, making the alarm threshold too low. The leave-one-out version excludes each validation photo from its own estimates. Test scores still use all validation photos. No defective photos enter calibration.

## Results on 1,568 photographs

Pairs give seeds 42 and 7. Pooled scores include healthy false positives. A hit means at least one correctly highlighted pixel. The union includes the network's peak outline and the indicated regional vote.

| Method | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Mean combined Dice (%) | Hits out of 993 | Healthy alarms out of 575 |
|---|---:|---:|---:|---:|---:|---:|
| Original peak | 38.43 / 39.41 | 14.77 / 13.56 | 34.74 / 35.20 | 16.50 / 16.02 | 309 / 291 | 26 / 24 |
| Deeper peak | 27.56 / 37.84 | 13.38 / 16.48 | 25.29 / 35.22 | 13.08 / 15.40 | 249 / 270 | 23 / 23 |
| Wide peak | 37.58 / 36.34 | 19.19 / 19.32 | 34.69 / 33.75 | 14.97 / 15.47 | 268 / 272 | 21 / 19 |
| Wide union with squares, leave-one-out | 37.28 / 37.08 | 23.39 / 17.20 | 34.78 / 32.85 | 15.18 / 16.03 | 310 / 332 | 30 / 53 |
| Wide union with learned regions, original calibration | 38.99 / 39.47 | 20.13 / 19.20 | 34.74 / 34.70 | 15.95 / 16.77 | 356 / 361 | 60 / 57 |
| Wide union with learned regions, leave-one-out | 38.97 / 39.23 | 21.88 / 20.83 | 35.39 / 35.20 | 16.14 / 16.64 | 319 / 323 | 37 / 25 |

The wider view improved pooled structural Dice over the equally deep local classifier in both runs. Changing calibration on the wide learned union removed 23 / 32 healthy alarms and lost 37 / 38 defective overlaps. Compared with the original peak, the calibrated union improved pooled structural Dice by about seven points. The difference in combined Dice was small and the mean combined score declined for seed 42. The detector still misses most defects. These results remain separate from the hybrid benchmark and the whole-crop fusion study.

| Product | Original combined Dice (%) | Wide learned union with leave-one-out (%) | Original structural Dice (%) | Wide structural Dice with the same union (%) |
|---|---:|---:|---:|---:|
| Juice bottle | 55.45 / 57.14 | 53.37 / 55.29 | 58.37 / 60.84 | 51.28 / 52.48 |
| Breakfast box | 47.44 / 48.72 | 57.61 / 58.38 | 10.65 / 10.38 | 52.89 / 50.07 |
| Screw bag | 1.50 / 1.34 | 0.48 / 1.06 | 26.65 / 19.45 | 14.19 / 17.67 |
| Splicing connectors | 36.82 / 39.12 | 36.50 / 29.08 | 24.38 / 18.48 | 29.70 / 24.40 |
| Pushpins | 28.18 / 25.84 | 21.25 / 24.16 | 1.12 / 0.94 | 0.53 / 0.47 |

Only breakfast boxes improved combined Dice in both runs. Their mean combined Dice rose from 16.47 / 15.51% to 25.29 / 28.36%. On screw bags only two and eight defective photos had any overlap after the change. The wider network is therefore an experimental comparison. Replacing the default would sacrifice performance across four categories.

## Verification and reproduction

Refitting all 30 models from cached input features reproduced every network score and the original-calibration per-image counts. A second implementation explicitly removed each validation example in turn and reproduced every leave-one-out pixel count. The existing crop upper-bound routine reproduced all five collections' partition ceilings.

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_expected_regions "${roots[@]}"
python -m unittest tests.test_site_expected_regions tests.test_site_crop_identity tests.test_site_patch_inventory tests.test_site_patch_match tests.test_site_transfer_residual tests.test_site_spectral_context
```
