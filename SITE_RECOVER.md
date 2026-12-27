# What an empty prediction can hide

The [component surface model](SITE_BRUISE.md) sees the interior of a moving component. This leaves out narrow tray cracks and can miss patches near a component edge. We tested two earlier checks on photos where the current system returned an empty mask.

First, the [thin shadow check](HAIRLINE.md) compares narrow dark lines against healthy variation in brightness and color at the same location. It runs on all five collections. The earlier neural version did not improve the selected statistical check. Two tray cracks were recovered in both runs, with 200 of 352 and 248 of 363 marked pixels covered.

Second, where the normal images support the existing material analysis, the [irregular surface model](BLEMISH.md) learns from simulated patches in the smoothest recurring material region. A warning combines a neural response and local texture at several scales. The current pipeline preserves every nonempty mask, including small ones. Only breakfast boxes qualified for this second check. Neither check receives an anomaly type.

## Breakfast boxes

| Measurement | Seed 42 | Seed 7 |
|---|---:|---:|
| Logical misses out of 83, before → after | 2 → 0 | 1 → 0 |
| Mean logical Dice, before → after | 81.22% → 82.44% | 82.03% → 83.00% |
| Structural misses out of 90, before → shadows → both | 37 → 35 → 33 | 32 → 30 → 29 |
| Mean structural Dice, before → shadows → both | 39.88% → 41.43% → 42.96% | 43.35% → 44.91% → 45.48% |
| Pooled structural Dice, after | 86.91% | 86.39% |

All logical photos now have some overlap. For logical photo 044 the two outlines covered 2,723 and 2,739 of 3,612 marked pixels. For 046 the newly recovered seed 42 prediction covered only 1,012 of 7,438. Visible surface changes can coincide with a logical violation. These recoveries alone do not demonstrate that the network understood the violated relationship.

The other four products were unchanged. Across all five collections each run still raised nine alarms on 575 healthy products and passed all 15 pooled thresholds. Benchmark inspection informed which checks to reuse. Independent data are needed to measure generalization.

## Reproduce

The first command compares archived proposals and the second refits the two checks for every eligible empty mask, using prior counts to determine eligibility.

```sh
python -m normal_parts.site_recover_results
python -m normal_parts.site_recover_check "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
```
