# Finding a missing detail without specifying its location

The [occupancy network](SITE_STABLE_MASS.md) overlapped 78 of 91 logical defects on trays. The remaining 13 images contained narrow missing dividers. Each position could still contain the usual amount of material. Counting cannot tell whether the boundary between two positions is intact.

This experiment adds a check on empty occupancy predictions. The check receives no centers, grid directions, colors, divider widths or product names. The decision to run it after the stationary occupancy check still uses the earlier population search. Only trays qualified in the five collections.

## Learning what stays visible

Take every fourth healthy training photo, convert to grayscale and form a median image. Twice, align those photos to the median using the earlier corner tracking and affine registration routine, then recompute the median. Align the frames to the final template. At every pixel we measure typical brightness, contrast relative to a 25 by 25 neighborhood and the median absolute deviations of both quantities.

A bright line that disappears should become darker. A dark line that disappears should become brighter. A shift in a nearby shadow may change contrast while leaving the underlying surface nearly unchanged. We retain the sign of the expected contrast and measure the strongest contrast of that sign within a seven by seven window to tolerate small shifts.

For each healthy image we draw 4,096 pairs of locations. The first location supplies the expectation. The second supplies a hypothetical observation. The pair must have matching contrast signs, the first must have more typical contrast than variation, and the second must have less than half the expected contrast nearby. A change toward the opposite brightness by more than half the expected contrast supplies a synthetic disappearance.

- **Signed** trains with these disappearances and genuine healthy observations.
- **Paired** adds the other eligible substitutions as negative training examples. This teaches the network that a contrast change alone need not mean a missing detail.

The network has seven inputs and hidden layers of 16 and eight units. It scores the expected contrast, typical contrast and brightness variations, central and nearby observed contrast, and the signed brightness change at the center and against the closest relevant brightness extreme nearby. We train for 500 balanced batches. Inference considers points with greater typical contrast than variation. The network predicts a candidate where its logit exceeds zero.

## Separating the alarm from the outline

For the **direct** check, a pixel must lose more contrast than `4 × (median absolute deviation + 5)` in 8-bit intensity units. We cap the loss at the expected contrast magnitude. For each check we discard connected regions no larger than the largest region seen on any healthy validation photo. The direct cutoff was 43 pixels.

For **growth** we retain each direct region and any connected paired-network region that overlaps it. A disjoint neural prediction cannot initiate an alarm. The margin control expands the same direct regions by two pixels. We project masks back to the original photograph before evaluation.

## Results

Pairs show seeds 42 / 7. Healthy alarms count nonempty masks on 138 good trays. Structural alarms count nonempty masks on 81 damaged trays and do not measure their localization. Hits require at least one correct pixel on a logical defect. Mean Dice gives all 91 logical photographs equal weight. Pooled Dice includes healthy false positives.

| Occupancy plus | Healthy alarms | Structural alarms | Logical hits | Mean logical Dice | Pooled logical Dice |
|---|---:|---:|---:|---:|---:|
| No additional check | 0 / 0 | 14 / 14 | 78 / 78 | 73.73 / 74.41% | 91.53 / 91.72% |
| Signed | 4 / 18 | 18 / 26 | 91 / 91 | 79.85 / 80.29% | 91.22 / 91.33% |
| Paired | 2 / 2 | 24 / 21 | 87 / 87 | 81.21 / 81.92% | 91.71 / 91.90% |
| Direct | 0 / 0 | 14 / 14 | 91 / 91 | 81.22 / 81.90% | 91.64 / 91.83% |
| Direct with margin | 0 / 0 | 14 / 14 | 91 / 91 | 83.63 / 84.31% | 91.68 / 91.88% |
| Direct with neural growth | 0 / 0 | 14 / 14 | 91 / 91 | 84.77 / 85.60% | 91.77 / 91.97% |

A fresh five-collection run reproduced every row to the precision shown. All 13 recovered alarms came from the direct check. Neural growth improved mean Dice by 1.14 / 1.29 percentage points beyond the fixed margin. Test errors informed development, including the direction check and margin comparison. The spacing rule, registration, scales, synthetic examples and alarm rule are engineered. This standalone comparison leaves the full five-product detector unchanged.

## Reproduction

```bash
python -m normal_parts.site_stable_mass_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --details
python -m unittest tests.test_site_persistent_detail tests.test_site_stable_mass tests.test_site_center_field tests.test_site_correspond tests.test_site_correspond_flags
```
