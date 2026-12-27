# Finding a faint object through learned texture

The [previous detector](MOBILE_AGREEMENT.md) missed all 9,439 marked pixels on damaged bag 075 in one run and found only 1,946 in the other. The faint boundary left little evidence for a detector that looks for sharp edges. Another large error on bag 062 came from a warning covering 7,238 pixels with only 3,184 correct.

## What changed

We extracted isolated objects from 360 good training bags. We copied them into normal crops at different scales, orientations, brightness and contrast. The network saw the brightness, local detail and the parts expected in the original photograph. It learned to mark the pixels of the artificial insertions. Seven of every 20 crops stayed unchanged.

Thresholding the network output directly proved unreliable. At a logit threshold of zero, the largest connected warning on the 60 validation photos occupied 86,821 pixels at seed 42 and 12,700 at seed 7. Filling empty predictions above these respective maxima flagged one good test bag in each run.

Instead we measure how unusual the network's internal features are. We concatenate 56 features from three layers and estimate their mean and covariance from a regular subsample of the normal training images. We measure squared Mahalanobis distance, which accounts for the fact that features can vary together. We exclude areas around the expected parts.

We examine the largest connected group at four percentiles of the training distances. The table gives the largest group sizes on normal validation images, in cells approximately four pixels wide and high.

| Training percentile | Seed 42 | Seed 7 |
|---|---:|---:|
| 97 | 353 | 361 |
| 99 | 173 | 219 |
| 99.9 | 47 | 85 |
| 99.99 | 6 | 24 |

We keep the previous prediction if the neural segmentation covers less of the projected parts than in any validation image. The remaining decision rules were designed by hand.

- A faint candidate must exceed the first maximum, cover more area than the previous warning and shrink by over half at the second threshold. The third group must be smaller than a tenth of the second. We fill the convex hull of the first group.
- A strong candidate must exceed all four maxima. We use the second outline if it covers between half and all of the previous warning's area. These comparisons use sizes, without testing spatial intersection.

## Results on 341 bags

Each pair shows seeds 42 and 7. The controls applying only one correction use the same previous detector.

| Check | Structural Dice |
|---|---:|
| Previous | 68.51% / 67.28% |
| Fill empty predictions using the first maximum alone and registration check | 68.45% / 65.56% |
| Faint candidate without expansion | 70.23% / 68.49% |
| Faint candidate with two-pixel margin | 70.52% / 68.93% |
| Faint candidate with convex hull | 70.55% / 69.64% |
| Strong candidate only | 69.91% / 68.49% |
| Both corrections | **71.87% / 70.82%** |

Only two test photographs changed in each run. On 075, the hull covered every marked pixel but also included 9,317 and 5,235 normal pixels. On 062, the tighter mask covered 4,656 of 5,904 predicted pixels correctly at seed 42 and 4,474 of 5,792 at seed 7. Neither run introduced a new good-bag alarm or changed a logical prediction.

Mean structural Dice per damaged bag reached 56.37% and 56.49%. Both runs missed 20 of 82 damaged bags completely. Development used benchmark feedback, and both seeds used the same photographs. This small, retrospective comparison cannot establish performance on new defects. The structural target is still 85%.

## Reproduction

From the repository root in the vision environment, replay the archived counts with `python -m normal_parts.mobile_copy_results`. To regenerate the archive, use the following commands.

```bash
folder=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
    python -m normal_parts.mobile_copy_check .artifacts/cross/screw_bag "$folder" "$seed"
done
python -m normal_parts.mobile_copy_results "$folder"
```

Only screw bags qualified for the existing mobile inventory stage. The other four products retain the [previous predictions](FIVE_PRODUCT_PROGRESS.md). Independent repeats with separately fitted upstream models reproduced the insertion network weights exactly at both seeds. The archive stores validation scores and test overlap counts. Test annotations enter only after candidate masks are generated. The report lists pooled logical, structural and combined Dice, mean structural Dice, physical misses, good alarms, mean logical Dice and logical misses.
