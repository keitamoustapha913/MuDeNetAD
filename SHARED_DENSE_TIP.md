# Where should the missing section start?

In the [pair study](SHARED_DENSE_PAIR_RANK.md), logical bags 090 through 111 averaged only about 46% / 30% Dice. That group includes many shortened screws. The inspector often located the head correctly, yet missed the gap at the opposite end. The same issue can arise when a shadow hides part of an intact screw.

## Learning what an end looks like

The [tip network](normal_parts/shared_dense_tip.py) learns from the first 96 healthy bags. No annotated defects enter training.

1. Rotate each detected part into a horizontal strip with its head on the left. The inventory model already found two common lengths. Compare brightness between their expected endpoints to provisionally label the longer member of each healthy pair.
2. Train a convolutional network that sees 15 columns at a time. Initially mark a small neighborhood around the expected tip. After 51 updates, let the network move the label to the strongest nearby match around either normal length. The same local pattern can appear much earlier on an unusually short part.
3. At inspection time, check both directions estimated by the earlier networks. Compare the strongest early tip with the strongest later tip. Require a larger difference than on all 96 training and 60 validation photos. Require a positive difference as well before replacing an existing warning.
4. Use the occupancy network to place the start of the missing section. Estimate where it should stop from the companion screw. For example, a normal long companion implies the shortened part should have been the short one. If both appear unusually short, show both possible extensions toward the long endpoint.

The companion on bag 107 measured 71 pixels in the reduced image. The learned sizes are 57 and 83, with a midpoint of 70. One pixel decided which outline the system drew. When the measured length falls in the middle half of the interval between sizes, the final check uses the separate appearance classifier to judge the companion.

## Reproduce

From the repository root, run the following with the vision dependencies installed.

```sh
python -m normal_parts.shared_dense_tip .artifacts/cross/screw_bag \
  42 shared_dense_tint_42.txt.xz 7 shared_dense_tint_7.txt.xz
python -m unittest tests.test_shared_dense_tip
```

## Results on all 341 bags

Each pair shows seeds 42 and 7. A hit means at least one correct pixel. Mean logical Dice gives each logical photo equal weight. The [full report](shared_dense_tip.txt) records the affected filenames, pooled scores and physical results.

| Check | Logical hits / 137 | Mean logical Dice | Healthy alarms / 122 |
|---|---:|---:|---:|
| Previous | 133 / 128 | 79.326 / 75.774% | 1 / 2 |
| Occupied prefix alone | 133 / 134 | 79.323 / 78.407% | 4 / 7 |
| Require a stronger early tip everywhere | 133 / 131 | 79.583 / 78.005% | 1 / 2 |
| Allow weaker evidence on blank photos | 134 / 133 | 79.977 / 78.177% | 1 / 2 |
| Include both early ends | 134 / 133 | 80.296 / 78.177% | 1 / 2 |
| Recheck ambiguous companion | 134 / 133 | 80.574 / 78.477% | 1 / 2 |

Using occupancy alone cost one physical hit per run. With the final review, healthy and physical masks stayed unchanged. Structural Dice remained at 75.078 / 74.091%. Logical pooled Dice improved from 95.294 / 94.983% to 95.342 / 95.199%.

A separate comparison using saved intermediate predictions found improvements on three logical bags in the first run and twelve in the second. The companion check accounted for the difference on bag 107 alone. It avoided a loss of 38.1 points in the first run and gained 41.1 in the second. One of the recovered cases, bag 100 in run 7, reached only about 3% Dice.

### Limits

The review assumes a brighter shaft, two common lengths and reliable head detections. Those assumptions and the decision rules are still engineered. Errors on this benchmark guided development. Both runs use the same test photos and only one reaches 80% mean logical Dice. This study covers the experimental mobile inventory route. The main five-product inspector stays unchanged.
