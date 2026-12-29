# Learning to spot translucent patches

Some damaged breakfast boxes have a broad, faint change over a component. Comparing sharp details can miss that change. The optional `--overlay` check trains a small network on clean crops and copies with synthetic curved patches of varying brightness and opacity. Crop centers and size come from the existing component detector. No annotated defect enters training.

We use the larger of the maximum trusted healthy score and the tenth percentile of scores from artificially changed validation crops. We also check whether the component position is consistent with healthy examples. Without either check the isolated detector flagged two healthy test images at each seed. Position alone left one at each seed. The synthetic threshold alone left one and zero. Together they left zero at both seeds.

## Choosing an outline

We added 186 artificial patches to healthy validation crops per seed using the training seed plus 9000. The mean includes zeros for missed patches and measures overlap on the network output grid. Each pair shows seeds 42 and 7.

| Rule | Patches found | Mean Dice |
|---|---:|---:|
| Original view only | 161 / 177 | 81.65 / 90.23% |
| Require all four rotations, average aligned scores | 154 / 170 | 78.69 / 87.53% |
| Require original view, average aligned scores | 161 / 177 | 81.78 / 90.83% |

We chose the last rule. A proposal replaces an existing outline only if it covers more than half of that outline. It can also fill an empty prediction.

## Breakfast box evaluation

| Measurement | Before | After |
|---|---:|---:|
| Pooled structural Dice | 87.708 / 86.850% | 88.265 / 87.415% |
| Mean structural Dice per photo | 47.29 / 43.38% | 49.46 / 45.40% |
| Complete structural misses out of 90 | 32 / 37 | 30 / 36 |

The full runs used the stricter four-view check. Replaying the selected rule produced identical proposals on all 275 real photos per seed. At seed 42 the changed structural photos were 013, 036 and 070. At seed 7 they were 013, 036, 048 and 070. Logical predictions and healthy alarms were unchanged. See the [pixel counts](site_overlay_counts.csv) and [reproduction command](SITE_INVENTORY_TOTALS.md#reproduction). The other four products retain their earlier counts. Benchmark failures guided development, so independent testing is still needed.
