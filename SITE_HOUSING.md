# Checking both the color and texture of a housing

After the [wire review](SITE_WIRE_REVIEW.md), the largest completely missed physical defect on connectors was photo 023. Its right housing had spread apart. A single patch or wire check missed all 8,628 annotated pixels. Other warnings loosely covered reversed housings, shifted tabs and extra pieces.

## Learning a second outline

The new check reuses the texture network and terminal checks from the earlier bridge surface experiment. It runs only when the previous stages discovered a link and this model finds a consistent pair of supports on healthy validation examples.

1. Automatically label patches near the interior of a discovered support and patches near the outer image edges. Train a small neural network on local brightness and texture statistics at three scales. Apply it across the image to find solid objects even when their colors vary.
2. Measure the orientation of the resulting regions. Compare the pattern of colored material across the repeated positions and look for additional solid pieces. Both training runs found two supports on all 60 healthy validation images.
3. Learn how much larger than expected the support can look in two measurements. One uses color and the other uses the neural texture mask. Require both to exceed their respective healthy validation maxima before marking a spread housing. The color limit was two pixels and the texture limits were 14.81 and 13.26 pixels. Photo 023 exceeded both in each run.
4. For previously unmarked photos, check for a concentrated bright reflection inside a housing. The validation maximum alone raised an alarm on healthy photo 117. Adding one standard deviation of healthy brightness as a margin also lost a hit on damaged photo 017. It kept the detections on 013 and 022.
5. For large outlines, retain earlier predictions within one pixel of the new boundary to account for rounding.

The training examples come from healthy photos. The terminal checks, margin, circular highlight mask and combination rules are engineered. Test errors informed these choices. While this stage learns from images without a product name, it still assumes a pair of connected supports.

## Replay on 312 connector photos

Numbers give training seeds 42 and 7. Pooled Dice includes healthy alarms.

| Stage | Structural Dice (%) | Mean per damaged photo (%) | Complete misses of 85 |
|---|---:|---:|---:|
| Wire review | 79.04 / 78.49 | 50.89 / 52.67 | 24 / 21 |
| Neural texture with terminal and loose-piece checks | 83.80 / 83.08 | 55.43 / 56.95 | 24 / 21 |
| Also require agreement on excess height | 85.57 / 84.81 | 56.53 / 58.05 | 23 / 20 |
| Also check bright reflections | 85.97 / 85.21 | 58.16 / 59.68 | 21 / 18 |
| Also preserve boundary agreement | **86.33 / 85.67** | **58.22 / 59.75** | **21 / 18** |

Most of the pooled improvement came from outlining defects the previous model already touched. The three newly localized photos help, but many small defects remain undetected. Logical Dice stayed at 93.83% and 93.78%. Combined Dice reached 93.49% and 93.41%. The number of healthy alarms stayed at one per run.

## Verification and sensitivity

| Counts over damaged and healthy connector photos | Seed 42 | Seed 7 |
|---|---:|---:|
| Annotated pixels | 259,765 | 259,765 |
| Predicted pixels | 256,159 | 260,901 |
| Correctly marked pixels | 222,702 | 223,023 |
| Worst structural Dice after dropping one photo | 85.47% | 84.77% |

Removing photo 055 caused the largest drop in both runs. The second run then fell below 85%. This result is sensitive to individual examples.

A second fit of the bridge and texture classifier reproduced network parameters, calibration limits and all four variants for all 312 connector photos in both runs. No healthy or logical mask changed from the wire checkpoint. With cached upstream masks and earlier counts from the other categories, the standalone replay passed 13 of 15 pooled targets. Structural Dice across all five products reached 83.22% and 82.85%. Juice bottles and screw bags remain below 85%. Full retraining of this checkpoint and blind testing remain outstanding.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --housing
python -m unittest tests.test_site_housing tests.test_bridge_surface
```
