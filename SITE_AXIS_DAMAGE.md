# Checking both ends of a recurring component

The shared predictor already learns where a regular layout holds movable material. After [checking unfamiliar colors](SITE_COLOR_DENSITY.md), the first pushpin run still missed 43 of 81 damaged trays. A bent or broken point can retain familiar colors. We investigated whether the material detector could supply the geometry needed to inspect each end.

## Discovering a frame

Threshold the learned [material weights](SITE_MASS_GEOMETRY.md) and take the largest connected components up to the number of learned sites. For each, the main eigenvector of its pixel covariance supplies the long axis. The median standard deviation along this direction estimates the scale. Both fits gave 14 pixels. With that scale we resample a 29 by 113 grayscale view and split it into two outward-facing halves. We inspect both directions because the sign of the principal axis is ambiguous.

## Learning from altered healthy parts

A convolutional classifier compares healthy halves with examples bent by a random shear beyond a randomly chosen pivot. It sees neither product names nor predefined locations. We sum the logits of each half and its transverse reflection. The largest score must exceed 1.5 times the maximum healthy validation score or zero, whichever is greater. Only photos with an empty incoming mask are eligible.

A second convolutional network predicts an outline on the strongest half. It trains on the brighter 40% of healthy halves ranked by a central strip. For simulated bends the target fills the area between the original and displaced centerline with a small margin. For 40% of examples we instead cover the end with pixels displaced across the axis and target the missing centerline. We average probabilities across a reflection and project the outline back to the original photo. The fixed strip control replaces only this last outline.

These simulations assume elongated parts with a central extension. They use engineered crop proportions, score limits and defect shapes informed by test failures. They do not establish that the network can discover all types of physical damage.

## Results on 310 pushpin photos

| Seed | Method | Structural Dice | Mean per damaged photo | Physical misses / 81 | Healthy alarms / 138 |
|---|---|---:|---:|---:|---:|
| 42 | Before | 30.550% | 23.864% | 43 | 0 |
| 42 | Fixed strip | 33.711% | 41.843% | 16 | 1 |
| 42 | Learned outline | 34.402% | 43.673% | 16 | 1 |
| 7 | Before | 30.889% | 24.060% | 43 | 0 |
| 7 | Fixed strip | 34.009% | 42.173% | 17 | 2 |
| 7 | Learned outline | 34.840% | 44.375% | 18 | 2 |

Most of the gain came from finding the correct end. The learned outline improved mean structural Dice over a fixed strip by 1.83 and 2.20 percentage points, losing one overlap in the second run. Logical misses stayed at zero. Healthy alarms decreased pooled logical Dice slightly to 91.390 / 91.620%.

## When a fragment looks like a missing component

Four physical defects in an exploratory fit each triggered warnings over about 14,000 pixels. Their annotations covered 466 to 534 pixels. We test an additional correction for warnings larger than twice the normal component area.

From every eighth healthy training photo build an aligned median material mask. Orient the brighter thin extension consistently by comparing intensity along the axis with its surroundings. When the largest surviving component in a warning covers 20% to 75% of the template area, estimate its extension direction from radial contrast in the absolute difference from a median healthy background. For weak contrast, snap to the closest principal direction of the fragment. Match the area of the surviving end to the template, align their centers and highlight the remainder. These steps assume an intact extension and can be unreliable near a divider.

## Reproduction

```bash
python -m normal_parts.site_axis_damage_check "$PINS"
python -m normal_parts.site_inventory_check "$PINS" --unseen --fragment
python -m unittest tests.test_site_axis_damage tests.test_site_color_density
```

The fragment option includes the end detector. Both apply only when healthy discovery selects a fixed layout. The earlier hybrid pipeline remains separate.

## Fragment comparison

Using one radius for the extension search raised pooled structural Dice from 34.40 / 34.84% to 53.99 / 54.80%. Mean Dice per damaged photo rose to 45.91 / 46.73%. Complete misses changed from 16 / 18 to 17 / 18. The first run lost overlap on photo 015 because a nearby divider obscured the direction of the fragment.

We investigated that one error by varying the radius between half the learned scale and the full scale. A slight change in center shifted the best direction sharply. For contrast below 20 we now test each integer radius in that range and take the strongest response. Instead of snapping to a single principal axis, combine predictions within 30 degrees of the estimated direction at five-degree intervals. We tested angular margins of 0, 15, 30 and 45 degrees on photo 015. This choice is retrospective and its evidence rests on one difficult example. The comparison command retains the original single-radius control.

## Multiple radii and direction uncertainty

The complete pushpin comparison used all 310 photos in each run. Both methods used the same fitted detector within each run.

| Seed | Direction search | Structural Dice | Mean per damaged photo | Complete misses / 81 | Healthy alarms / 138 |
|---|---|---:|---:|---:|---:|
| 42 | Single radius | 53.99% | 45.91% | 17 | 1 |
| 42 | Multiple radii and angular sweep | 54.54% | 46.49% | 16 | 1 |
| 7 | Single radius | 54.80% | 46.73% | 18 | 2 |
| 7 | Multiple radii and angular sweep | 55.30% | 47.29% | 18 | 2 |

The sweep restored overlap in one run and improved the outline in the other. Logical Dice stayed at 91.39% and 91.62%. The two runs reuse the same photographs, so they cannot establish how often this correction helps on new fragments. Structural localization remains well below 85%.
