# Can one network outline changes across five products?

The [attention experiment](SITE_GROUPED.md) ranked individual cells. A fixed number of highlighted cells cannot tell us whether an entire product looks healthy or a defect extends across half a photograph. We trained a convolutional network to predict a mask so that both the size and position of an alert can vary.

## What the network sees

Each healthy training collection supplies a reference bank. We divide each image into 16 by 16 cells, measure local color and texture and calculate four maps of visual distance. The first uses unrestricted local matching. The others first choose 16 references using all other cells, nearby cells or distant cells. In each map the score is the log of one plus the mean distance to the four best patch matches.

For each healthy validation photo we make three training examples by replacing an oval group of descriptors with material from another healthy photo. One exchange keeps its position and two shift the material. We train on those masks and the original healthy photos. A same-position replacement can be perfectly ordinary, so some synthetic labels are ambiguous.

For each product, the network learns from the other four. The excluded product supplies healthy references and healthy validation photos for calibration. The local network receives four copies of the first map. The context network receives all four maps. Both have the same architecture, start from the same weights for each seed and use the same examples. A second pair of controls uses the unrestricted and all-other-cell maps directly.

## Turning scores into masks

The peak alarm uses the 95th percentile of maximum healthy validation scores. For photos above this threshold we interpolate the scores to image size and mark pixels above the 99.5th percentile of healthy cell scores. The area alarm also checks the average of the highest 5%, highest 25% and all scores. Each statistic is standardized on healthy images before taking their maximum and calibrating the alarm. A third option standardizes each location first, with a floor on its scale. We tested the area alarms after seeing the peak alarm miss most bag defects.

## How much information does the grid discard?

For each defective image we asked how well a hypothetical inspector with the true annotation could do when restricted to selecting whole cells. We sort cells by the fraction of marked pixels inside and score every prefix. At optimal Dice D on a scale of zero to one, adding a cell with a marked fraction above D/2 improves the score, and removing one below D/2 improves it. This makes the best prefix optimal even with unequal cell sizes.

| Mean per-photo optimum | 8 by 8 | 16 by 16 | 32 by 32 | 64 by 64 |
|---|---:|---:|---:|---:|
| 561 logical defects | 65.29% | 77.94% | 87.06% | 92.83% |
| 432 physical defects | 34.35% | 52.30% | 70.08% | 82.88% |
| 81 physically damaged pushpin trays | 13.89% | 32.46% | 53.23% | 71.39% |

This calculation uses annotations only for diagnosis. It bounds masks made of whole cells. Our interpolated scores can cross a cell boundary, so the numbers are not strict bounds for this network.

## Reproduction

Set the roots array to the juice_bottle, breakfast_box, screw_bag, pushpins and splicing_connectors directories in that order.

```bash
python -m normal_parts.site_segment_check "${roots[@]}"
python -m normal_parts.site_grid_ceiling "${roots[@]}"
python -m unittest tests.test_site_segment
```

The check reports unrestricted distance, all-other-cell distance, local neural runs and context neural runs. Neural seeds are 42 and 7. The area and standard prefixes select the two additional calibrations. Each score tuple gives pooled Dice, mean Dice per defective photo, complete misses, healthy alarms and target status.

## Results on real images

We evaluated all 1,568 test photos. The table shows pooled Dice with false positives on healthy photos included. Each pair is seeds 42 and 7. A complete miss means zero intersection with the annotation.

| Peak alarm | Logical | Structural | Combined | Misses among 993 defects | Alarms among 575 healthy |
|---|---:|---:|---:|---:|---:|
| Unrestricted distance | 27.19 | 17.51 | 26.13 | 739 | 36 |
| All-other-cell distance | 24.28 | 19.72 | 23.87 | 799 | 36 |
| Local network | 33.36 / 33.06 | 15.70 / 17.48 | 29.30 / 30.13 | 678 / 697 | 35 / 35 |
| Context network | 33.80 / 33.02 | 35.46 / 33.14 | 34.24 / 33.25 | 719 / 720 | 29 / 28 |

Context improved combined Dice in both runs and reduced healthy alarms. It also missed more defects completely than the local network. Mean structural Dice per damaged photo reached only 8.90% and 8.84%. The large gap to pooled Dice indicates that large defects dominate the score.

At the earlier fixed budget of 26 cells, context recall on logical defects reached 37.33% and 38.72%, compared with 36.75% and 36.00% for the local network and 37.32% for all-other-cell distance. Better ranking did not consistently improve logical Dice over the local network.

| Context network alarm | Mean combined Dice per defective photo | Complete misses | Healthy alarms |
|---|---:|---:|---:|
| Peak | 15.18 / 15.00 | 719 / 720 | 29 / 28 |
| Area | 15.80 / 15.80 | 683 / 685 | 57 / 46 |
| Area after location standardization | 15.38 / 14.66 | 638 / 649 | 111 / 104 |

Even the last option missed 126 and 131 of 137 logical screw-bag defects. The original peak runs missed 137 and 133. Moving the alarm threshold cannot by itself teach a grid that a bag contains the wrong number of freely moving parts. A more promising direction is to learn to match individual parts across images before reasoning about counts and appearance.

The peak evaluation reproduced the context results when rerun alongside the area checks. These are development results. They fall well short of the localization targets and do not replace the existing hybrid detector.
