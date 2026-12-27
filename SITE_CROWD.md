# Does an extra object belong to the normal inventory?

In breakfast box 068, four fruits touch. The [earlier inventory model](SITE_ORBIT.md) merged two and counted three. The [previous pipeline](SITE_SHRINK.md) highlighted only 15,677 or 19,619 of the 86,422 marked pixels. We tested whether the neural model used for [surface inspection](SITE_BRUISE.md) could separate the objects.

## Learning the count and checking identity

The existing center detector searches for regions whose number of distinct interiors stays stable in healthy photos. It uses their centers as training targets for a convolutional network. The selected model learned three centers. The network also returns the next strongest location so we can test for an additional object.

We use the compartment containing most training centers. We require the strongest spare response from healthy training and validation images to be weaker than the weakest accepted final center on healthy validation images. In a new photo, the extra response must exceed the healthy maximum and all centers must lie in the same learned compartment. Only breakfast boxes qualified in the five collections.

Counting alone also triggered on a small ball in structural photo 007. We therefore check every candidate against healthy components. We summarize color and texture at five percentiles inside 70% of the learned radius. We standardize the measurements by their training spread and measure distance to the nearest training example. Every candidate must be within the largest such distance observed on healthy validation components. The most unusual fruit on 068 scored 1.52 and 1.90, below limits of 2.38 and 2.87. The ball scored 4.29 and 4.07. In the second run it was the third strongest candidate, so checking only the final center would have failed.

For a confirmed surplus we outline the compartment and the projecting portions of the components using their convex hull. We only replace a nonempty prediction smaller than that compartment. This preserves the existing whole-region warning on 070. The appearance features, coverage rule and hull are engineering choices. Benchmark errors informed the design.

## Results

| Measurement | Seed 42 | Seed 7 |
|---|---:|---:|
| Dice on 068 before | 27.71% | 33.20% |
| Dice on 068 after | 94.70% | 94.90% |
| Correctly marked pixels on 068 after | 82,495 | 83,220 |
| Box logical Dice before | 88.80% | 88.82% |
| Box logical Dice after | 89.65% | 89.64% |
| Box structural Dice with counting alone | 85.49% | 85.02% |
| Box structural Dice with appearance verification | 87.57% | 87.06% |

Only one final prediction changed. The improvement shows what happened on this example and cannot establish reliable counting on unseen products.

## Verification

The first two commands retrain the detector and check proposal counts for both conditions. The third replays the interventions on earlier archived predictions and checks the original annotation areas across all 1,568 photos. A fresh end-to-end rerun and blind evaluation remain open.

```sh
python -m normal_parts.site_crowd_check 42 "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
python -m normal_parts.site_crowd_check 7 "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
python -m normal_parts.site_crowd_results "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
```
