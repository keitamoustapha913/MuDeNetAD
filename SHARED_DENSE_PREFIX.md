# Which way does each screw point?

The [previous inventory experiment](SHARED_DENSE_MINIATURE.md) missed three of the 137 logical defects in each run. Bag 110 failed both times. The screw heads touched, and the detector followed the longer shaft twice. It highlighted the wrong end of the picture. The other four missed photos depended on the training seed.

## Learn the beginning before estimating the length

A short and a long screw can look alike near the head. This gives us a way to find the direction of each part before making a decision about length.

1. For the first 96 healthy training photos, use the existing head locations and estimated directions to collect the first 64 pixels along each part. Take the median across those examples to learn a common appearance.
2. Starting at each proposed head, rotate that reference through the full circle. Refine the direction and position near its strongest match. In bag 110 this changed the second direction from 354° to 174° / 172°, pointing toward the short shaft.
3. Train a small convolutional network on straightened strips. The previous length estimates rank the two healthy parts in each bag. The shorter one gets a provisional endpoint at 100 pixels and the longer one at 152 pixels. These lengths come from the earlier healthy size estimates. The network predicts which positions along each strip contain the part.
4. If one shaft ends unusually early, use its companion to infer which length is missing. Highlight the interval between the observed end and the expected end. When both shafts appear short or both long, highlight the difference between the two usual lengths on both shafts.
5. For a new warning, use the median brightness profile across healthy shafts to adjust the centerline along the visible material. A small direction error near the head can move the far end of an outline by many pixels.

The [implementation](normal_parts/shared_dense_prefix.py) uses a separate quality check for each decision. Both head scores must be positive. A short shaft must extend at least halfway to the short endpoint and stop more than a third of the length gap before that endpoint. Both alignment scores must reach the lower quartile of healthy alignment scores. Replacing an existing warning also requires two original long estimates and a direction change greater than 90° on the shortened part.

The duplicate check averages the new and original length estimates. It calibrates the weaker alignment within each healthy pair and requires the length conflict to exceed both the largest corresponding healthy conflict and one eighth of the length gap. Two long estimates also need support from both appearance classifications. Only previously blank predictions qualify for duplicate warnings.

## What changed on real photos?

Pairs show runs 42 / 7 on the same 341 bags. A hit requires at least one correct pixel. Mean logical Dice gives each logical defect equal weight. Pooled Dice counts all pixels together and includes false positives on healthy bags.

| Step | Logical hits / 137 | Mean logical Dice | Pooled logical Dice | Healthy alarms / 122 |
|---|---:|---:|---:|---:|
| Previous | 134 / 134 | 85.369 / 83.718% | 95.602 / 95.490% | 0 / 0 |
| New short estimates alone | 136 / 134 | 86.425 / 83.718% | 95.614 / 95.476% | 0 / 1 |
| Check alignment quality | 136 / 134 | 86.425 / 83.718% | 95.614 / 95.490% | 0 / 0 |
| Allow direction correction | 137 / 135 | 87.026 / 84.187% | 95.635 / 95.509% | 0 / 0 |
| Check duplicate lengths | 137 / 137 | 87.026 / 84.887% | 95.635 / 95.510% | 0 / 0 |
| Refine centerlines | 137 / 137 | 87.098 / 85.449% | 95.637 / 95.535% | 0 / 0 |

The [full report](shared_dense_prefix.txt) lists every changed path. The short estimate alone flagged healthy bag 075 in run 7. Checking alignment rejected it. Only three logical masks changed per run in the final comparison.

| Run | Bag | Correct pixels / predicted pixels | Actual defect pixels | Dice before centerline refinement | Dice after |
|---|---|---:|---:|---:|---:|
| 42 | 098 | 535 / 860 | 847 | 61.62% | 62.68% |
| 42 | 100 | 1,798 / 1,997 | 2,204 | 83.00% | 85.60% |
| 42 | 110 | 700 / 700 | 880 | 82.35% | 88.61% |
| 7 | 006 | 2,131 / 2,627 | 2,786 | 43.36% | 78.74% |
| 7 | 036 | 2,130 / 2,625 | 2,743 | 52.55% | 79.36% |
| 7 | 110 | 575 / 575 | 880 | 64.21% | 79.04% |

Combined pooled Dice reached 95.385 / 95.277%. Every physical prediction stayed unchanged. Structural Dice remains 83.223 / 82.858%, below the 85% target. The detector still misses six / seven damaged bags.

These results apply to the experimental screw bag route. The main five-product inspector is unchanged. The two-part assumption, crop sizes, search ranges and decision rules are engineered. Test failures influenced development. The two runs establish repeatability on these photos and leave generalization to new products open.

## Reproduce

Run from the repository root with the project environment active.

```bash
python -m normal_parts.shared_dense_prefix_report .artifacts/cross/screw_bag \
  42 shared_dense_miniature_42.txt.xz 7 shared_dense_miniature_7.txt.xz
python -m unittest tests.test_shared_dense_prefix
```

To generate fresh masks, add `--save-to DIRECTORY` before the first seed. This also works with the [preceding experiment](SHARED_DENSE_MINIATURE.md#reproduce) to regenerate the inputs. Use an empty directory.
