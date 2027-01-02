# How can the inspector distinguish a puncture from a stem?

A healthy fruit can have a very dark stem. Looking for the darkest pixel missed the difference between a healthy crease and damage on a relatively uniform surface. After the [previous review](SHARED_SURFACE_CONTRAST.md), three punctures and a narrow cut on one type of fruit still went completely undetected in both runs.

## Learning what changes around a mark

The [new review](normal_parts/shared_surface_pit.py) reuses the inventory detector and its learned groups of similar items. The first 96 healthy breakfast boxes supplied groups of 96 and 192 items. Each crop measures 80 by 80 pixels. Among the five products, only breakfast boxes supplied suitable groups.

1. Find the strongest dark mark within 27 pixels of the crop center. Compare a 3 by 3 average with the surrounding 17 by 17 average using the distance between their colors.
2. Collect colors in a ring 6 to 12 pixels from the mark. Principal component analysis on the healthy training rings gives three directions of color variation per group. Use the second direction, oriented toward the average surface color. This gives each group its own color comparison. The choice of the second direction was informed by experiments on this benchmark.
3. Compare the mark with the lower tenth percentile of surrounding colors along that direction. Divide the difference by the local standard deviation of the channel with the lowest coefficient plus three. This reduces responses where ordinary surface changes are already large.
4. Repeat for center windows 3, 5, 7 and 9 pixels wide. Require every score to exceed its own maximum across healthy training and validation examples of this group. A sharp point alone can be a stem. A wide depression alone can be a crease.

## Teaching the network to draw the outline

For each group a convolutional network practices on 3,600 artificial pits. We perturb the boundaries of ellipses, soften their edges, darken their centers and shift their color along the learned direction. The network sees local brightness, projected color and local contrast. It learns to outline the whole simulated change. At inspection time it averages predictions over four rotations of a 33 by 33 patch and maps positive scores back to the photo.

Only earlier blank predictions are eligible. This protects existing detections, including box 060 where the detector already found a smaller mark. It also prevents recovery when an unrelated warning is present. The network determines the outline. The multiscale decision, patch sizes, simulator and search area are engineered.

## Results across 275 breakfast boxes

The two runs use seeds 42 and 7 on the same photos. Each row after the baseline uses the neural outline except the disk control, which uses a radius of 12 crop pixels with the four-scale decision.

| Check | Structural Dice | Mean structural Dice per photo | Damaged boxes found of 90 | Healthy alarms of 102 |
|---|---:|---:|---:|---:|
| Previous | 90.272 / 90.232% | 72.723 / 70.245% | 84 / 83 | 1 / 1 |
| Smallest window | 90.331 / 90.282% | 74.682 / 72.179% | 86 / 85 | 2 / 2 |
| Largest window | 90.300 / 90.258% | 74.682 / 72.179% | 86 / 85 | 3 / 3 |
| Four windows and disk | 90.334 / 90.293% | 74.530 / 72.052% | 86 / 85 | 1 / 1 |
| Four windows and network | 90.346 / 90.304% | 74.682 / 72.179% | 86 / 85 | 1 / 1 |

**Both runs recovered boxes 066 and 069.** The network achieved 89.22 / 89.42% Dice on 066 and 87.08 / 84.65% on 069. The disk scored 87.11% and 75.54% respectively. The other 1,566 test predictions were unchanged per run. The two recovered defects account for the entire improvement. Box 063 and the narrow cut on 049 remain complete misses.

The [additional healthy check](shared_surface_pit_audit.txt) used blank starting masks on 255 training photos excluded from the review's training and calibration. The smallest window alone flagged two, the largest alone flagged three, and all four together flagged none in either run.

## Did the learned color direction help?

The [color comparison](shared_surface_pit_axes.txt) checks all items before applying the blank-mask requirement. An equal sum of the three channels flagged a healthy test box and two extra healthy training boxes. Both the learned direction and a fixed red minus green direction flagged exactly the same three damaged test boxes, 060, 066 and 069. Neither flagged an extra healthy box. In each comparison the normalization uses the channel with the smallest coefficient, choosing the first in a tie. The result supports using color information. It does not show a gain from learning the direction over the fixed alternative.

The benchmark and the additional healthy examples informed method selection. Neither is a blind test. The marks are few, and synthetic training assumes the damage is near the patch center. Performance on other surfaces remains uncertain.

## Reproduction

The [replay](shared_surface_pit.txt) uses archived masks and reruns the recent alignment, material, connector and surface reviews. Only products with an active surface contrast review enter the new comparison. The other two commands fit the isolated check and compare the color decisions on breakfast boxes.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.shared_surface_pit_report ~/Downloads/juice_bottle \
  .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors}
python -m normal_parts.shared_surface_pit_audit .artifacts/cross/breakfast_box
python -m normal_parts.shared_surface_pit_axes .artifacts/cross/breakfast_box
```
