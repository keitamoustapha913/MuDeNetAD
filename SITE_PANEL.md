# Which label moved?

The text on bottle 059 still looks familiar, but the label has shifted sideways. The earlier warning overlapped less than half of the 14,091 marked pixels. We need to identify the label independently of its position, then compare that position with normal bottles.

## Learning the two regions

We extract approximately rectangular outlines using edges and group them by center, width and height after [camera alignment](normal_parts/frame_offset.py). Each group must occur in at least 60% of healthy training images. On bottles the two groups contained 329 and 282 observations. Their typical dimensions were 111 by 52 and 110 by 106 pixels. No coordinates or label names were supplied.

The recurring groups supply labels for a small neural classifier. It sees a normalized grayscale crop of 16 by 16 pixels and the aspect ratio. A comparison uses only distance from typical dimensions. Both estimate component identity without the current location.

For each identity we measure the largest horizontal and vertical displacement on healthy training examples assigned to that group and on classified validation examples. We add the median absolute displacement from the training group. On bottles this gave limits of 20 by 28 and 19 by 29 pixels. We keep the original warning if the normal ranges of any two centers overlap.

For a uniquely identified displaced component, mark the observed rectangle and the expected region. If it occupies another known position, include that region too. A small fragment at another position needs evidence of movement from that other component. The review only revises existing warnings. The contour rules, dimension checks, movement allowance and exchange logic are engineering choices.

## Why check for overlapping ranges?

The search also found four recurring regions on pushpin trays. The classifier confused similar cells even on healthy validation images. In one group the inferred horizontal range extended 364 pixels in each direction. Without the separation check, three existing warnings per run changed on pushpins and pooled structural Dice fell to 22.42% / 30.79%. The separation check leaves every tray unchanged. No other collection produced two qualifying groups.

## Bottle results

The allowance below expands each expected rectangle on both sides by the indicated percentile of absolute normal movement along that axis. Pairs show seeds 42 and 7.

| Method | Pooled logical Dice | Mean logical Dice per affected bottle |
|---|---:|---:|
| [Previous](SITE_FLANK.md) | 86.11% / 86.17% | 84.13% / 84.18% |
| Neural classifier, no allowance | 86.32% / 86.25% | 84.37% / 84.28% |
| Neural classifier, 99th percentile | 87.53% / 87.47% | 85.56% / 85.47% |
| Neural classifier, 95th percentile | 87.59% / 87.53% | 85.60% / 85.52% |
| Dimensions alone, 95th percentile | 87.59% / 87.53% | 85.60% / 85.52% |

Both classifiers produced identical pixel counts on the 20 revised bottles at the selected allowance. This supports learning a position range for each identity. It leaves the added value of a neural classifier unproven.

| Example | Previous Dice | New Dice |
|---|---:|---:|
| 055 | 63.89% / 77.00% | 91.87% |
| 059 | 36.98% / 38.03% | 84.98% |
| 062 | 74.01% / 76.94% | 90.56% |
| 069 | 88.28% / 88.42% | 85.17% |

Nineteen outlines improved in each run. On 069 only one exchanged label had a usable outline. On 057 the detector did not find the displaced label and kept the earlier warning. No physical or healthy predictions changed with the selected method.

## Reproduction

The first command refits the new stage on healthy photos, including both random starts, and compares its measurements with the archives. The second merges archived counts and checks the annotation areas. Prior predictions are saved counts. Benchmark failures influenced the method and selection of the 95th percentile. A blind test is still needed.

```sh
python -m normal_parts.site_panel_check "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
python -m normal_parts.site_panel_results "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
```
