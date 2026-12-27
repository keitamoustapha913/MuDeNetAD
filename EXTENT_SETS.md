# What if the round parts are correct but a long part is wrong?

The [round-part experiment](PEAK_SET.md) missed 88 of 137 logical bag defects at both seeds. It sees four compact parts and has no way to compare longer ones. We tested whether normal images alone suggest a second inventory.

## Finding lengths without supplying the product name

The same scan used every eighth good training image in each category. It extracted elongated outlines at different brightness levels and measured how often each length occurred. A peak had to be common, stand out from nearby lengths and occur at varied angles. A stationary printed line can recur without moving.

| Product | Candidate lengths at 640 pixels on the long edge |
|---|---|
| Juice bottle | 101 |
| Breakfast box | None |
| Screw bag | 115 and 171 |
| Pushpins | None |
| Splicing connectors | None |

Only bags produced a pair. This experiment assumes exactly two modes and two objects when activated. It makes no prediction for the other four products. The scan does not establish that the isolated peak on bottles is a meaningful part.

On good training images, outlines near the discovered lengths supplied provisional examples. We favored the end with more bright material near it and trained a small convolutional network to recognize that end. We rewarded endpoints that persisted across brightness levels. On 60 good validation photos the median measured pair was about 113 and 166 pixels in both runs. Only 48 of 60 pairs fell within a quarter of the gap on both measurements. Fragmented proposals and neighboring objects can change the apparent length.

We compared the leading pair with the strongest alternative consistent with the normal lengths. The calibrated check requires the advantage, capped by the weaker detection score, to exceed the maximum observed on good validation photos. The predicted area spans the difference between observed and expected endpoints. Pair assignment, the preference for a brighter end, outline width and thresholds are engineered. Only the candidate scoring network is neural in this additional check.

## Results on all 341 bag test photos

The experiment keeps every nonempty round-part prediction and checks lengths only on the remaining images. Each cell gives seeds 42 and 7. A miss means no overlap at all.

| Check | Logical pooled Dice | Mean logical Dice | Misses out of 137 | False alarms out of 122 |
|---|---:|---:|---:|---:|
| Round parts only | 66.80 / 66.12 | 26.72 / 26.72 | 88 / 88 | 1 / 2 |
| Add lengths | 66.86 / 66.19 | 42.93 / 43.70 | 37 / 39 | 25 / 26 |
| Require advantage over a normal pair | 66.93 / 66.30 | 42.76 / 42.77 | 39 / 44 | 20 / 18 |
| Above validation 95th percentile | 66.98 / 66.39 | 42.46 / 42.19 | 42 / 50 | 18 / 11 |
| Above validation maximum | 67.09 / 66.56 | 41.60 / 41.11 | 47 / 57 | 9 / 3 |

Repeating training and evaluation for both seeds reproduced the complete bag records exactly, including all validation scores and per-image counts for all four length checks.

The last check recovered 41 and 31 missed cases while adding eight and one healthy alarms. The per-photo gains were much larger than the pooled gains. Structural Dice was only 2.80% and 2.42% on the physical evaluation including good photos. Combined Dice was 61.42% and 60.98%. This is an experimental inventory check with no dedicated damage detector. The main detector remains unchanged.

This is retrospective development. The normal-pair comparison followed review of the uncalibrated benchmark alarms. The checkpoint stores per-image pixel counts, learned median lengths and validation confidence scores. The earlier saved prediction area controls whether a warning already exists. Ground truth enters only when counting overlap.

## Reproduce

From the repository root with the five named dataset directories and the committed round-part archive available, run

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m normal_parts.extent_sets_check "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
python -m unittest tests.test_extent_sets tests.test_peak_set
```

The check regenerates normal_parts_extent_sets.xz. The tests verify coverage, preservation of earlier warnings, orientation diversity, alternative assignments and interval placement.
