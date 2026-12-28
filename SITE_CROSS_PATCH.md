# Can an image patch predict where the other end should connect?

The [length experiment](SITE_SPAN_PARTNER.md) left 83 and 82 complete logical misses on 108 connector photos. A local grid can recognize both ends as normal even when the wire connects the wrong positions. We tested the relationship itself, then measured the effect of warnings that cover an entire photo separately.

## Training on intact assemblies

The [support detector](BRIDGE.md) discovers two separated colored regions, the axis between them and recurring attachment positions. It measured both attachment points in 351 of 360 healthy training photos and 58 of 60 healthy validation photos. A convolutional network sees a 48 by 24 pixel crop at one end. Its training target is the recurring attachment position observed at the opposite end. Each crop is processed alone. The target is a smooth distribution over 48 rows. The expected row gives a continuous prediction.

In the first comparison, either direction can trigger a warning if the error exceeds the largest healthy validation error. This rule proved sensitive to outliers. The largest error was 25% of support height in seed 42 and 54% in seed 7. The mean was about 4% in both. The second comparison chooses the nearest recurring position to each prediction and requires both directions to disagree with the observations. It marks the area between the expected and observed attachments. This drawing rule, the crop geometry and the two-way agreement requirement are engineered. A control uses the existing correspondence table directly.

All variants retain the existing checks for incompatible sizes, absent supports, missing spans and extra wires. The position experiment replaces the table's position decision. It still uses the table to define the available positions and generate automatic training labels.

## Recombining held-out patches

For each support size, we combine every measurable left patch with every measurable right patch from the same size group. A compatible pair uses corresponding positions in the learned table. The original 58 pairs are included. Only the two-way position decision is evaluated here. The shuffled network uses the same inputs and optimization but randomly reassigns target pairs between training photographs.

| Training | Seed | Original alarms / 58 | Compatible alarms / 390 | Mismatches detected / 734 |
|---|---:|---:|---:|---:|
| Real pairs | 42 | 0 | 0 | 714 |
| Real pairs | 7 | 0 | 2 | 700 |
| Shuffled targets | 42 | 27 | 150 | 380 |
| Shuffled targets | 7 | 33 | 188 | 312 |

The network uses information from real pairings. These 1,124 combinations reuse 58 validation photographs and labels from the same support model. They do not measure performance on 1,124 independent assemblies.

## Whole-photo warnings

Two logical photos show no assembly and twelve have unusually close supports. All fourteen annotations cover the entire image. The smallest measured healthy center separation was 259.5 pixels. The optional whole-photo check fires if neither support is detected or if two centers are closer than 75% of that minimum. The factor and the decision to mark the whole image were informed by benchmark failures.

In the 312 connector test photos the twelve short pairs ranged from 79 to 122.5 pixels. Other measured pairs were at least 254 pixels apart. Factors from 0.50 to 0.95 would therefore make the same decisions on these images. Using the full healthy minimum would also flag a good and a damaged example. This gap may disappear with a different camera setup.

## Reproduction

Run from the repository root with the five unpacked data directories. The second command trains the entire experimental pipeline and checks both starting seeds.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_cross_swaps "$CONNECTORS"
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --cross
```

## Local connector defects in isolation

This comparison starts with a blank mask, omits the 14 full-image annotations and includes all 119 healthy photos and the 94 remaining logical defects. It measures the connector checks without any grid predictions. Both runs still include the non-position checks from the support model.

| Position decision | Pooled logical Dice (%) | Mean logical Dice (%) | Misses of 94 | Healthy alarms of 119 |
|---|---:|---:|---:|---:|
| Disabled | 65.30 / 65.30 | 48.32 / 48.32 | 39 / 39 | 0 / 0 |
| Correspondence table | 83.51 / 83.51 | 70.58 / 70.58 | 15 / 15 | 0 / 0 |
| Continuous prediction | 79.90 / 67.59 | 65.83 / 50.87 | 20 / 36 | 0 / 1 |
| Two-way prediction, shuffled targets | 49.75 / 46.03 | 58.94 / 56.14 | 24 / 26 | 63 / 72 |
| Two-way prediction, real pairs | 83.51 / 83.40 | 70.58 / 70.51 | 15 / 15 | 0 / 0 |

The neural decision recovered 24 additional defects in both runs. The correspondence table performed at least as well. A second fit reproduced the synthetic swap counts exactly.

## Rotated photographs

Append `--rotate` to the swap command to rotate the resized photos 90 degrees counterclockwise, retrain and undo the rotation on the output masks. Both runs measured 343 training pairs and 56 validation pairs. Both detected 682 of 686 incompatible synthetic pairs with zero alarms on 370 compatible pairs. The sample changed with orientation, so the synthetic rates are not directly comparable.

Across the same 213 test photos in the isolated comparison, both rotated fits reached 82.62% pooled and 70.06% mean logical Dice, with 15 complete misses and no healthy alarms. This tests relearning the layout on transformed photos. Independent transfer and robustness to camera changes without retraining remain open.

## Integrated results

The five-product fit reproduced all 444 printed control metric rows from the [previous run](SITE_SPAN_PARTNER.md). Only connectors activated this addition. A positive connector check takes priority over the previous output. Otherwise the detector retains its earlier prediction, including the nine healthy connector alarms per run. Each pair shows seeds 42 and 7.

| Connector comparison | Logical Dice (%) | Mean logical Dice (%) | Logical misses of 108 | Healthy alarms of 119 |
|---|---:|---:|---:|---:|
| Previous | 23.67 / 22.98 | 6.95 / 6.75 | 83 / 82 | 9 / 9 |
| Add non-position checks | 47.78 / 47.38 | 46.36 / 46.35 | 41 / 40 | 9 / 9 |
| Add two-way patch prediction | 58.10 / 57.69 | 65.73 / 65.65 | 17 / 16 | 9 / 9 |
| Also mark absent and short assemblies | 92.83 / 92.80 | 74.40 / 74.42 | 15 / 14 | 9 / 9 |
| Table with the same whole-photo check | 92.83 / 92.84 | 74.40 / 74.49 | 15 / 14 | 9 / 9 |

The two-way position check reduced complete misses by 24 per run. Marking 14 entire photos recovered only two further complete misses but lifted pooled logical Dice by about 35 percentage points on connectors. The large improvement reflects annotation area. Neither test establishes a neural advantage over the correspondence table.

| Five products | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Logical misses of 561 | Physical misses of 432 | Healthy alarms of 575 |
|---|---:|---:|---:|---:|---:|---:|
| Previous | 63.78 / 63.96 | 33.23 / 29.84 | 60.81 / 60.27 | 170 / 167 | 285 / 285 | 33 / 34 |
| Add non-position checks | 66.80 / 67.04 | 35.09 / 31.93 | 63.63 / 63.16 | 128 / 125 | 275 / 273 | 33 / 34 |
| Add two-way patch prediction | 68.38 / 68.64 | 35.09 / 31.93 | 65.09 / 64.64 | 104 / 101 | 275 / 273 | 33 / 34 |
| Also mark absent and short assemblies | 75.66 / 76.10 | 35.09 / 31.93 | 71.79 / 71.50 | 102 / 99 | 275 / 273 | 33 / 34 |

Across all logical photos, mean Dice reached 61.22% and 61.29%. The standalone system remains below target. Its remaining logical misses are concentrated in juice bottles and breakfast boxes. These results are retrospective and the stronger hybrid detector remains unchanged.
