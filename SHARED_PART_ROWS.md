# Finding a damaged section within a part

The [texture model](SHARED_TEXTURE_BODY.md) measured how much color remained on each part. A single section could lose its color while the part as a whole still looked ordinary. The model missed 63 of 85 physically damaged connectors in each run.

## Discover the spacing from healthy examples

We rerun the previous pair discovery procedure on all five collections. Only connectors qualify. For each of the two texture regions, fit a rotated rectangle and sample it in local coordinates. Mirror one rectangle so the two inward edges correspond.

Average the color channel range across each row. Shift this sequence by different distances and measure how well it agrees with itself after subtracting the mean of each overlapping slice. Keep the strongest local peak above 0.5 median correlation with support from at least one quarter of training regions. Both runs found a repeat distance of **15 pixels** at half resolution.

Estimate the border allowance from the median remainder after dividing training heights by the spacing. Subtract that allowance and round to the nearest repeat count. Require matching counts of at least two on both ends. This worked on 96 / 94 of 96 training images and 60 / 59 of 60 validation images. Ineligible photos keep their previous prediction.

## Compare three expectations

For each section, measure the average color range in eight strips across its width. Compare the observed values with the training average, a network predicting from the opposite section or the same network trained with shuffled partners. The network has one hidden layer of 24 units and learns by minimizing squared error. The color range is divided by 255.

For each method, calibrate the largest mean color deficit on healthy training and validation examples. If exactly one section exceeds that value, highlight its normally colorful area using the span of strips above the training profile's mean. Otherwise keep the previous prediction. We also tested comparing the strongest strip in each profile to reduce sensitivity to shifts.

## Results

Pairs show seeds 42 and 7. A hit requires at least one correctly highlighted pixel. The table covers 85 damaged and 119 healthy connector photos.

| Method | Structural Dice | Mean Dice per damaged photo | Physical hits | Healthy alarms |
|---|---:|---:|---:|---:|
| Whole part | 54.732 / 54.052% | 16.389 / 16.228% | 22 / 22 | 0 / 0 |
| Average section | 59.665 / 58.661% | 26.988 / 26.918% | 33 / 34 | 0 / 1 |
| Shuffled prediction | 59.665 / 58.661% | 26.988 / 26.918% | 33 / 34 | 0 / 1 |
| Opposite section | 59.112 / 58.490% | 27.002 / 26.427% | 34 / 33 | 2 / 2 |
| Strongest strip, average | 55.114 / 53.698% | 17.016 / 16.242% | 23 / 23 | 0 / 1 |
| Strongest strip, opposite section | 55.625 / 53.698% | 18.723 / 16.242% | 25 / 23 | 1 / 1 |

The opposite section reduced healthy validation prediction error to 0.04444 / 0.04999 from 0.05011 / 0.05512 for the average. That advantage did not translate into better pooled localization. The **average section** is the stronger baseline for future experiments. It recovered 11 / 12 physical misses without losing any prior hits, though 52 / 51 damaged products still escaped. Its logical Dice was 87.265 / 87.285% and combined Dice was 85.540 / 85.509%. No logical photo changed overlap or predicted area. Healthy false alarms also enter pooled Dice.

This standalone study leaves the main inspector unchanged. The spacing comes from training data. The choice to compare repeated rows, alignment method, peak rules and single-section restriction are engineered. Test failures informed the experiment, so these results need blind evaluation.

## Reproduce

Use the [previous caches and report conventions](SHARED_TEXTURE_BODY.md#reproduction). The [saved report](shared_part_rows_results.txt) includes spacing, matched training and validation counts, border allowance, calibration limits and mean absolute profile error averaged over eligible validation photos. The four ineligible collections retain their archived scores.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B -m normal_parts.shared_part_rows_report \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_part_rows_results.txt -
```
