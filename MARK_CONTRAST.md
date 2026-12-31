# Finding a mark when its color changes in an unexpected direction

The [earlier search](MARK_SEARCH.md) examined brightness and one difference between color channels. It placed candidates on six of eight missed fruit defects. In breakfast photo 063, the average brightness and color inside the annotated mark were close to the surrounding fruit. In photo 061 the center was much darker. Neither search placed a candidate inside either annotation.

## Search and scoring

The new search measures the difference between two blurred views of each color channel. It estimates the covariance of these three differences on the discovered material in each photograph. A deviation in a color direction that rarely changes on that surface receives more weight. A pseudoinverse handles redundant channels. The score is the squared Mahalanobis distance of the difference from zero.

We keep up to 24 local peaks of either sign and align each patch to the flatter axis of its peak. A convolutional network learns to rank the views from edits of healthy training images. The edited masks supply labels only after the search has returned the views. The network has no access to real defect annotations. A separate check compares the strongest network response with the maximum on 62 healthy validation photos.

The blur scales were explored on the eight missed photos. With standard deviations of 3 and 9 pixels, all eight had a peak inside the damage. At 1 and 3 pixels only four did. This is a retrospective search experiment. A candidate point inside a defect supplies neither an alarm nor a measured defect outline.

## Reproduction

Use the environment and ordered roots in [the setup notes](LIVE_INVENTORY.md).

```bash
python -m normal_parts.mark_search_check --contrast "${roots[@]}"
python -m normal_parts.mark_search_check "${roots[@]}"
```

The four entries for each ranking give the number of images with a correct center among the first 1, 5, 12 and 24 views. Each alarm pair gives the number of warnings and the number of warnings with a correct first center. The simulation uses seed 815 for training edits and 3291 for evaluation edits.

## Results

Only breakfast boxes qualified when the search ran on all five collections. The new network used 16,848 patches, half as many as the combined color and brightness search. Values separated by a slash give seeds 42 and 7. Both experiments train on the same simulated marks.

| Measure | Previous combined search | New contrast search |
|---|---:|---:|
| First center inside simulated paint, out of 102 | 94 / 91 | 94 / 96 |
| First center inside simulated darkening, out of 102 | 85 / 85 | 73 / 75 |
| First center inside real damage, out of 90 | 10 / 19 | 14 / 15 |
| At least one of first 24 inside real damage | 36 / 38 | 46 / 46 |
| At least one of first 24 inside eight selected misses | 6 / 6 | 8 / 8 |
| False alarms on 102 healthy test photos | 3 / 0 | 0 / 0 |

Without neural ranking the new search placed the first point correctly in only 3 of 90 real cases. The network ranked a correct point first on 063 and 069 at both seeds, and also 052 at seed 7. On 061 it placed a correct point among the first five at both seeds. A second fit reproduced the rankings on all 90 photos at both seeds.

**None of the eight missed defects triggered a calibrated warning.** Among all 90 structural photos the new classifier raised only 3 / 2 warnings, with a correct first point in 1 / 2 photos respectively. A better candidate set alone cannot recover these misses. The next investigation should compare real and simulated damage scores against natural seams. This experiment is isolated from live prediction and leaves all reported Dice values unchanged.
