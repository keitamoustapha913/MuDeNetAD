# Can different parts predict the same product variant?

After [learning to find small stains](SITE_MICRO.md), the first run still missed 128 logical defects. Missed boxes accounted for 1.18 million marked pixels and bottles for 0.86 million. Inspecting examples revealed that some bottles have a familiar icon on an incompatible liquid. We tested whether normal pictures alone could teach a classifier to recognize such conflicts.

## Learning groups and predicting them locally

We resize the color image to a 12 by 12 grid and cluster the resulting vectors. We compare two through six groups, requiring at least 5% of the training set rounded down in each. For each training image we compare its mean distance to the other members of its own group with its mean distance to the closest alternative group. We divide the difference by the alternative distance and select the partition with the largest average relative separation.

| Collection | Group sizes | Separation |
|---|---|---:|
| Breakfast boxes | 175, 176 | 0.341 |
| Juice bottles | 106, 111, 118 | 0.479 |
| Pushpins | 184, 188 | 0.033 |
| Screw bags | 222, 138 | 0.126 |
| Splicing connectors | 120, 240 | 0.237 |

These are appearance clusters. Their sizes alone cannot establish what they represent. The original 0.5 minimum would disable the check everywhere. After looking at the training separations we lowered the minimum to 0.2. This enables boxes, bottles and connectors. Pushpins and bags retain their previous predictions.

Every patch inherits its training photo's group. A classifier learns from color, smoothed color and local texture. We compare a pointwise network with a convolutional network that sees neighboring patches. Each network is fitted separately per collection. Both subtract the log training frequency of each group from the logits before taking probabilities. A patch votes for its strongest group with a weight equal to the difference between its two highest probabilities. If two groups both have unusually strong support, the image may contain incompatible parts.

We test the second strongest mean vote, the second strongest local peak and alternatives based on location or high confidence. Each score must exceed the maximum on good validation photos. For outlines we compare confidence alone, confidence weighted by how much normal group means differ at that location, and the location weights alone. We measure both adding to blank predictions and replacing earlier warnings. The ground truth is used to measure overlap. Failure inspection and method selection make these comparisons retrospective.

## Results on 1,568 photographs

Pairs give random starts 42 and 7. These comparisons use second strongest mean support, an outline at half peak confidence and previously blank photos only.

| Model | Logical Dice (%) | Mean logical Dice (%) | Complete logical misses | Good photos flagged | Structural Dice (%) |
|---|---:|---:|---:|---:|---:|
| Previous shared detector | 72.84 / 72.82 | 53.32 / 53.21 | 128 / 128 | 19 / 22 | 28.26 / 30.84 |
| Pointwise classifier | 72.81 / 72.82 | 53.38 / 53.33 | 126 / 124 | 19 / 22 | 25.22 / 30.84 |
| Convolutional classifier | 72.58 / 72.77 | 53.48 / 53.38 | 125 / 125 | 26 / 22 | 27.19 / 30.84 |

The pointwise mean vote exceeded the validation limit on 15 / 7 logically defective bottles. Only 2 / 2 of these were among the last 22 logical bottle examples where the large mismatches appeared. The convolutional mean vote triggered on 19 / 8 logical bottles, including 0 / 1 among those 22. Neither mean vote found a logical breakfast-box defect. The convolutional classifier flagged seven good connectors at the first start. Giving every patch the parent photo's group provides little guidance about which patches actually distinguish variants. A next test should identify reliable regions from normal local prediction accuracy and compare those regions directly.

Neither model replaces the previous detector. Run `python -m normal_parts.site_variant_check` and `python -m normal_parts.site_vote_check` with all five dataset directories as arguments. Run `python -m normal_parts.site_variant_results` and `python -m normal_parts.site_variant_results site_vote` to replay the comparisons. The pointwise score indices are mean, location-weighted mean and peak. The convolutional indices are mean, peak and fraction with confidence above 0.8.
