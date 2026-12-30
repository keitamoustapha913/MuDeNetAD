# Finding defects in photos with empty predictions

The [local reference experiment](SITE_LOCAL_REFERENCE.md) only narrows existing warnings. In the first run, 43 defective bottles with logical errors received no warning at all. Together they accounted for 1,030,269 missed pixels. Another 61 connector photos with logical errors accounted for 1,052,657 missed pixels. We tested the same patch classifier on all five collections, including bags.

## Learning what a changed patch looks like

The [classifier](normal_parts/site_patch_recovery.py) compares a photo with ten similar healthy training photos. At each position it sees the differences from the closest patch and from the closest whole photo. It also sees the variation among the ten healthy patches and the patch difference relative to that variation. It receives no product names or supplied locations.

The final 48 healthy training photos provide clean examples and artificial changes in color, texture and placement. Each source supplies all three edits. The other training photos supply the reference patches. A small convolutional network learns to locate the edits. The validation and test queries use all training photos as references.

The original threshold was the largest classifier response seen on healthy validation images, measured separately at three spatial scales. The extended version also scores training photos outside the 48 edit sources. Each of those queries excludes a block of 48 photos containing itself from its reference bank. These calibration examples helped build the training references, so this is not an independent evaluation.

For agreement we start a warning where a classifier peak falls inside a local distance warning. The distance check keeps its original validation calibration. We expand through connected cells with positive classifier scores. For the more sensitive comparison we use the third largest healthy photo maximum at each scale. We explored several ranks retrospectively. The default in `apply` uses agreement with the largest extended maximum. The experiment leaves all nonempty predictions intact, even incorrect ones.

## Five-product results

Pairs give seeds 42 and 7 on the same 1,568 photographs. Pooled Dice includes healthy predictions. Hits require at least one correct pixel.

| Policy | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Hits / 993 | Healthy alarms / 575 |
|---|---:|---:|---:|---:|---:|
| Previous local detector | 66.064 / 64.517 | 33.538 / 33.995 | 63.136 / 61.435 | 491 / 478 | 55 / 49 |
| Distance | 65.803 / 64.212 | 31.611 / 32.140 | 62.415 / 60.704 | 551 / 541 | 78 / 73 |
| Classifier | 66.066 / 64.402 | 29.590 / 29.192 | 62.083 / 60.079 | 535 / 522 | 76 / 63 |
| Agreement | 66.286 / 64.655 | 33.803 / 34.249 | 63.269 / 61.499 | 526 / 510 | 60 / 54 |
| Extended classifier | 66.237 / 64.703 | 32.894 / 32.719 | 63.083 / 61.239 | 505 / 500 | 58 / 51 |
| Extended agreement | 66.302 / 64.745 | 33.958 / 34.141 | 63.337 / 61.572 | 504 / 498 | 55 / 49 |
| Third largest with agreement | 66.344 / 64.706 | 34.098 / 34.220 | 63.348 / 61.537 | 522 / 505 | 56 / 51 |

Extended agreement recovered 6 / 11 logical cases and 7 / 9 structural cases. Mean combined Dice per defective photo rose from 28.706 / 27.657% to 29.431 / 28.647%. The additional correct overlaps came from bottles (8 / 16), boxes (4 / 3) and bags (1 / 1). No additional connector or pushpin defects were recovered. Of the 251,180 / 380,960 additional highlighted pixels, only 125,377 / 148,784 were correct. One additional warning in the second run missed the defect entirely.

## Reproduction

We trained the classifier twice on cached cell features and compared each policy against the previous detector's per-photo counts. A unit test compares count-based selection with direct mask selection at noninteger resize ratios. Run the integrated comparison from the image directories with

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -u -m normal_parts.site_inventory_route --recover ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{splicing_connectors,pushpins}
```

The [regional contents experiment](SITE_REGION_CONTENTS.md) tests whether the discovered compartments contain the expected amount of material.
