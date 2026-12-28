# Distinguishing a covered boundary from a missing one

The [earlier detail experiment](SITE_PERSISTENT_DETAIL.md) used a contrast formula to raise each alarm and a network to extend its outline. This follow-up uses the paired network to supply both scores. The [occupancy model](SITE_STABLE_MASS.md) provides a second clue about whether a stationary feature is visible.

## Two thresholds on one neural score

We use the same synthetic disappearance task and the same paired negative examples. For an alarm we take the 99.9th percentile of the network's scores on its negative training examples, with a lower bound of zero. We retain a connected region only when it exceeds the largest area seen at this threshold across healthy training and validation images. For the outline we include all connected positive-score pixels that touch such a region. This check runs only when occupancy gives an empty prediction.

We explored the 99th, 99.9th and 99.99th percentiles during development. With validation area calibration alone and no padding check, the middle setting flagged 5 / 6 healthy trays at seeds 42 / 7. Four warnings in each run tracked the bottom edge of registered images. We now warp a validity image alongside each photo and require the complete 25-pixel contrast window at every offset of the seven-pixel search window. This excludes a 15-pixel margin and regions affected by alignment padding. Defects confined to that area may be missed.

## When a normal part hides the expected detail

With valid neighborhoods and expanded area calibration, one healthy image still triggered both models. In photo 024 the occupancy model assigned 93.3 / 96.1% of the warned pixels to movable material. The corresponding fractions were zero on all 13 previously missed logical images. We suppress each connected detail warning individually if more than half of it is covered by predicted contents. This rule leaves prior occupancy alarms intact. It could hide a real defect under a movable object.

## Tray results

Each pair shows seeds 42 / 7. Mean Dice averages over 91 logical defect images. Pooled Dice includes false positives on 138 healthy trays. Structural alarms count nonempty masks on 81 damaged trays without assessing their correctness.

| Check after occupancy | Healthy alarms | Structural alarms | Logical hits | Mean logical Dice | Pooled logical Dice |
|---|---:|---:|---:|---:|---:|
| None | 0 / 0 | 14 / 14 | 78 / 78 | 73.73 / 74.41% | 91.53 / 91.72% |
| Earlier direct alarm and neural growth | 0 / 0 | 14 / 14 | 91 / 91 | 84.77 / 85.60% | 91.77 / 91.97% |
| Neural score for alarm and outline | 1 / 1 | 14 / 15 | 91 / 91 | 85.60 / 86.37% | 91.81 / 92.01% |
| Also account for covered regions | 0 / 0 | 14 / 15 | 91 / 91 | 85.60 / 86.37% | 91.81 / 92.01% |

The displayed pooled scores round to the same values before and after the coverage check. It removed 314 / 282 false-positive pixels. The two neural alarm thresholds were 4.2804 / 4.2883, and the healthy area limits were 203 / 174 pixels.

## Scope

The reusable `VisibleInventory.learn(train, validation, seed)` takes healthy BGR arrays at the repository's working resolution. It returns no model if stable repeated sites are absent. A fitted model's `predict(image)` takes a single BGR image. Neither call requires a category identifier. This route applies to the stationary population only. Site discovery, alignment, scale, synthetic training tasks, quantile selection and the combination rules remain engineered. The experiment is retrospective and does not replace the five-product detector.

## Reproduction

```bash
python -m normal_parts.site_stable_mass_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --neural
python -m normal_parts.site_stable_mass_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --neural --rotate
python -m unittest tests.test_site_visible_inventory tests.test_site_persistent_detail tests.test_site_stable_mass tests.test_site_center_field tests.test_site_correspond tests.test_site_correspond_flags
```

## Replication and orientation check

A fresh run from the five roots reproduced all neural and coverage results above for both seeds. An independent run through the single-model interface at seed 42 reproduced the per-photo counts after coverage filtering on all 310 trays.

For the orientation test we rotated all resized photographs and evaluation masks 90 degrees counterclockwise, then repeated discovery, fitting, calibration and scoring. Only the trays again supplied stationary sites. After reversing the rotation we matched centers one to one by minimum total distance. All 15 matched their original locations exactly at the working resolution. This measures relearning from rotated examples. It does not measure a frozen model's tolerance of a new camera angle.

The rotated runs again overlapped all 91 logical defects with no alarms on 138 healthy trays after the visibility check. Mean logical Dice was 85.63 / 86.43% and pooled logical Dice was 91.82 / 92.01%. Registration and calibration changed slightly. The neural thresholds were 5.0805 / 4.7729 and the area limits were 210 / 176 pixels.
