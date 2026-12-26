# Which end of a component should carry a point?

The earlier detector completely missed the same eight damaged pushpin trays in both runs. Inspecting those photos showed that the main body was still present. A broken rim left too much plastic for the existing missing-body check to trigger. A short point could also resemble the opposite end of an intact pin.

## Learning the difference between ends

We aligned the long axes of isolated colored objects in good training pictures and collected both ends together. When a thin bright line continued from an object, we used that observation as an automatic training label. A logistic regression model learned which end would usually carry the line from differences in the width profiles of the two ends. Swapping the ends reverses the sign of each input feature, so the two probabilities always sum to one.

The two typical widths were 26 and 22 pixels in the aligned views. The detector learned the widths and estimated the extent and brightness of the thin extension from normal examples. We still specified how to align the views, reject crowded windows, measure gaps, compare widths and draw the affected areas. This is a hybrid method. The new orientation model is a linear classifier.

When the previous detector gives an empty prediction, we check for an unusually narrow end or a gap along the expected extension. A separate [thickness check](SILHOUETTES.md#two-exploratory-checks) can narrow an existing warning larger than two typical bodies if most of the proposed object overlaps that warning.

## What helped in replay?

Each row starts with the same earlier predictions. The columns count photographs where the predicted pixels did not touch the actual damage. There were 81 damaged trays and 138 good trays.

| End checks | Missed at seed 42 | Missed at seed 7 | Good trays flagged at seeds 42 and 7 |
|---|---:|---:|---:|
| Previous detector | 8 | 11 | 3 and 1 |
| Rims only | 4 | 7 | 3 and 1 |
| Points only | 4 | 5 | 3 and 1 |
| Both, calibrated on validation only | 0 | 1 | 5 and 3 |
| Both, calibrated on training and validation | 0 | 1 | 3 and 1 |

Looking only for an initially bright line followed by a gap added one false alarm in each run. Requiring agreement from the learned orientation classifier removed that alarm in both. The same normal images determine the end profiles for both seeds. The earlier detectors produce different predictions, so different photographs reach this check.

## Reproduction

Use the pushpin dataset as ROOT and an existing empty directory as OUTPUT. The first command generates an independent set of end proposals. The next two train the full pipeline. Only evaluation uses ground truth.

```sh
python -m normal_parts.end_profile ROOT profile.json.xz
python -m normal_parts.repeated_inspector_check 42 ROOT OUTPUT --profiles
python -m normal_parts.repeated_inspector_check 7 ROOT OUTPUT --profiles
```

The two fit reports use filenames 42.json.xz and 7.json.xz. For the archived comparison we combine the reports under the corresponding seed keys. The development process used benchmark errors to select these rules, so a separate blind evaluation is still needed.

## Full training and evaluation

The integrated runs reproduced the route and three counts per photograph across all 620 evaluations. These are counts of actual defective pixels, predicted defective pixels and pixels in both sets. Matching counts do not guarantee identical masks.

| Structural localization | Seed 42 | Seed 7 |
|---|---:|---:|
| Previous pooled Dice | 79.32% | 77.70% |
| With end checks alone | 80.21% | 78.89% |
| With end checks and thickness correction | 81.81% | 80.70% |
| Previous mean Dice per damaged image | 71.40% | 68.22% |
| New mean Dice per damaged image | 78.37% | 76.85% |
| Defects missed completely | 0 of 81 | 1 of 81 |

The thickness correction affected only one photograph in each run. All recovered detections came from the end checks. On one bent tip the first run highlighted only 31 of 121 defective pixels. Counting a detection therefore gives a more optimistic picture than measuring its overlap. Both runs remain below the 85% structural target.

Run `python -m normal_parts.profile_progress` to verify the results, including controls and paired resampling of 5,000 sets of photographs. The 95% resampling intervals for the total pooled gain were +0.39 to +5.97 and +0.60 to +6.82 percentage points. The end checks alone gave intervals of +0.28 to +1.81 and +0.45 to +2.30 points.
