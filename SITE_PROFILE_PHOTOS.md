# Learning from partial and complete removals in photographs

The [texture classifier](SITE_PROFILE_TEXTURE.md) learned from edited feature maps. It detected fewer removals when we edited photographs before extracting the maps. The [photo experiment](normal_parts/site_profile_photos.py) moves the edit earlier in training and explicitly shows the difference between losing one end and losing the whole part.

## What changes during training?

We start with the same 163 normal photos with reliable pairs. For each of the 326 reference views we replace the opposite part's outer half, inner half or entire length. The replacement background is the median of every ninth training photo starting with the first. We compute both visibility and texture again on all 978 edited images. We keep the original compact object locations and the other component's axis fixed.

Both partial edits count as present. We retain the original intact example, dim control and simulated recognition failure. A full photo removal supplies the missing example. We balance the two classes, then add a copy of each example with the two channels independently scaled between 90% and 110%. We use the same neural classifier and score calibration as before, calculating the lower fifth percentile on full photo removals.

## Validation

We used the [same validation split](SITE_PROFILE_TEXTURE.md#validation-experiments) of 30 calibration photos and 30 photos with reliable component pairs. Each evaluation photo provides two related views. These are counts of missing alerts out of 60, in seed order 42 and 7. A larger count is desirable only for full removals.

| Photograph supplied to the feature extractors | Previous training | Photo training |
|---|---:|---:|
| Unchanged | 0 / 0 | 0 / 0 |
| Half removed from the tip | 0 / 1 | 0 / 0 |
| Half removed from the head | 3 / 4 | 3 / 2 |
| Fully removed | 47 / 44 | 55 / 48 |

For a second check we used every ninth training photograph starting with the second, and softened the replacement mask with a Gaussian whose standard deviation was one sixth of the learned scale. On full removals the counts rose from 52 / 50 to 57 / 56. Alerts on tip-half removals stayed at 0 / 1. Neither method raised an alert on the original photos.

The gain is specific to the image tests. On probability-only edits where texture remained intact, the new method gave 1 / 3 false missing alerts compared with 0 / 1 previously. The evaluation fixes the reference axis and compact locations. It does not measure rediscovery after editing the photograph.

## Real bags and sensitivity to initialization

We replayed all 341 bags with cached upstream detectors and refit the photo classifier. Both runs proposed 12 visibility reviews. The 24 masks agreed pixel for pixel with the corresponding [guarded erasure proposals](SITE_PROFILE_ERASURE.md). The previous texture classifier had skipped two of these reviews at seed 7, but both underlying outlines already had the same area and overlap. We found no additional improvement in Dice.

Without channel scaling, the second run proposed a missing-part warning on damaged bag 024. Averaging the visibility maps from four reflected views did not resolve it. We tested scaling by 10% and 25%. The smaller variation retained more detections of complete removals and avoided the warning at both primary seeds. These choices used feedback from benchmark failures.

We also ran classifier seeds 7, 13, 42 and 91 on each of the two frozen sets of maps. All eight fits proposed a review on missing-part bag 082. On the second set of maps, classifier seeds 42 and 91 still proposed incorrect missing-part reviews on damaged bag 024 and logical bag 090. These were classifier proposals before the final visibility review. The detector remains sensitive to how the upstream network sees a damaged part.

The five-product replay estimates remain 91.584 / 91.523% pooled logical Dice, 87.329 / 86.466% structural Dice and 91.161 / 91.016% combined Dice. The experiment retains the two-component assumption and engineered contour extraction. A fresh end-to-end evaluation and independent products remain necessary.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and compare with `--profile-texture`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --profile-photos "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```

For validation edits use `site_profile_photos.samples` with the validation contour pairs from `extent_dense.teachers`. It returns tip, head and full substitutions in that order. Apply the same surviving axis to the intact photo for the control. For the soft boundary check blend the median background with the original using the blurred floating-point replacement mask, then round the result to bytes.
