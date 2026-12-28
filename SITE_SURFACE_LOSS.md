# Learning to locate surface loss on moving parts

The [previous detector](SITE_OPENING_REVIEW.md) returned empty masks on bags 021 and 034 in both runs. The elongated parts remained visible, but a short section of each shaft appeared unusually narrow. Comparing color alone confused ordinary illumination changes with damage.

## Learning on aligned healthy examples

The optional `--surface-loss` review reuses the neural candidate and endpoint models. It straightens the first two detected parts into 49 by 106 samples each. The two fits retained 713 and 711 crops from 360 healthy photos with positive detection scores and lengths of at least 48 columns.

We simulate a local loss of material by blending background from the edge of each crop into an ellipse along one side. A convolutional network sees the original and modified crops and predicts where visible bright material disappeared. Real defective images supply no training targets.

We also measure how much bright material is left across each column. The learned healthy silhouettes separate the central shaft from its surroundings. Median green intensities were 155 and 58. Their geometric mean, 94.816, is halfway between them on a log scale. Count samples brighter than this level after smoothing.

For a part close to a normal length, search away from the head and tip. Require a positive smoothed neural logit and a remaining width no larger than half the learned scale. Subtract the width divided by that scale from the logit. Require a stronger score than any healthy validation example. No column passed both checks on the 60 validation photos, so both runs used the theoretical lower bound of −0.5. We project the connected positive region at the peak back to the photo and allow half a learned width around it. Only empty predictions are eligible.

## What each measurement contributed

With the same length and confidence checks, the largest smoothed neural score alone exceeded its validation maximum on no empty predictions in seed 42 and two healthy bags in seed 7. Minimum width alone flagged one healthy bag in each run and recovered the two damaged bags only in seed 7. The combined check recovered both cases in both runs without new test alarms.

| Photo | Ground truth | Predicted pixels, seeds 42 / 7 | Correct pixels | Dice |
|---|---:|---:|---:|---:|
| 021 | 585 | 902 / 897 | 488 / 461 | 65.64 / 62.21% |
| 034 | 1,018 | 888 / 920 | 634 / 641 | 66.53 / 66.15% |

The margin matters. Before expansion the network's positive cores covered only 125 and 122 annotated pixels on 021 and 135 and 137 on 034. This experiment provides stronger evidence of finding the location than of learning the complete boundary.

| Screw bags | Seed 42 | Seed 7 |
|---|---:|---:|
| Previous structural Dice | 79.426% | 80.643% |
| Revised structural Dice | 79.702% | 80.890% |
| Mean structural Dice per damaged photo | 73.100% | 73.207% |
| Structural misses before | 4/82 | 5/82 |
| Structural misses after | 2/82 | 3/82 |

We refit both networks and reproduced their weights exactly. We replayed all 341 incoming masks in memory per seed. Only these two images changed. Healthy and logical predictions stayed identical.

## Limitations and reproduction

The simulation, margins, channel selection and decision rules are engineered. We inspected benchmark errors during development. A fixed brightness split of 110 gave identical masks. Lowering the learned split to 94 lost 034 in both runs. The check also exceeded its limit on three and four of the 360 healthy training photos when applied independently of the earlier detector. The validation maximum offers no guarantee against false positives.

Run `python -m unittest tests.test_site_surface_loss` for decision and training checks. Compare the [inventory command](SITE_INVENTORY_TOTALS.md#reproduction) with and without `--surface-loss`.
