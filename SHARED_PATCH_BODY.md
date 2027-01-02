# Finding a part after its color disappears

The [regional prediction study](SHARED_PATCH_BALANCE.md) learned that two regions on a connector normally contain similar amounts of strong color. When one side lost color, the detector often treated an entire half of the photo as suspect. In the first run, structural evaluation counted over two million healthy pixels inside warnings. An intact body can still be visible against the background when its bright surface disappears.

## Learn a second way to see the same part

The same discovery procedure ran on all five collections. The new check requires exactly two comparable regions and better prediction from the other region than from a fixed average on healthy validation images. Only splicing connectors qualified. The previous pushpin, screw bag, bottle and breakfast box results stay unchanged.

1. Estimate a neighborhood width from the square root of the average colorful area per region, divided by three. Both runs used 11 pixels at a long image edge of 320 pixels.
2. Use color to generate training labels. Sample 128 centers where strong color covers more than 60% of the neighborhood and 128 centers with no strong color per usable training photo. Ignore uncertain borders.
3. Remove color from the network input. At three scales measure average brightness, its variation and the fractions brighter than 32, 64 and 96 on a 0–255 scale. Fit a small classifier with 24 hidden units on these 15 measurements. Training uses the first 96 healthy photos.
4. Collect connected predictions at least half the typical colorful area. Compare with a simple control that requires more than 75% of the middle neighborhood to exceed brightness 32. The network found two bodies in 156 of 156 healthy reference photos, including 60 validation photos. The simpler rule found two in 150. These are counts, without annotated body outlines.

## Decide which area to highlight

The new check only revises existing regional warnings. Empty predictions still use the previous surface detector. With two bodies present, measure the fraction of each that retains strong color. If the weaker fraction falls below the healthy minimum, highlight that body. Otherwise keep both as possible sources of disagreement. With extra bodies, highlight the ones left unmatched after assigning two to the learned centers.

With only one visible body, first copy its outline by the average displacement between learned centers. This can miss a part if the spacing changes. The refined method projects colorful pixels onto the direction toward the missing body. It estimates the far end using the 99th percentile of projections beyond half the average spacing. When available, this distance replaces the average spacing.

The expanded version grows outlines by a quarter of the neighborhood width, rounded to three pixels. The linked version also includes pixels above the photo's Otsu color threshold when neither body alone explains the mismatch. It can include unrelated colorful material. The density control receives the same refinements for comparison.

## Results on 312 connector photos

Each pair shows seeds 42 and 7. A hit means at least one correctly highlighted pixel. Pooled Dice includes false positives on healthy photos. All versions flagged 3 / 4 of 119 healthy photos.

| Method | Logical hits of 108 | Logical Dice | Physical hits of 85 | Structural Dice | Combined Dice |
|---|---:|---:|---:|---:|---:|
| Previous bounded regions | 28 / 30 | 18.577 / 20.808% | 47 / 46 | 13.944 / 14.011% | 17.743 / 19.466% |
| All visible network bodies | 16 / 18 | 18.300 / 21.160% | 46 / 45 | 30.837 / 31.120% | 20.715 / 23.247% |
| Network with color comparison | 27 / 29 | 20.061 / 22.901% | 46 / 45 | 35.267 / 35.616% | 22.690 / 25.256% |
| Density with color comparison | 27 / 29 | 21.438 / 24.142% | 44 / 43 | 37.269 / 37.473% | 24.671 / 27.011% |
| Expanded network outlines | 27 / 29 | 21.080 / 23.835% | 46 / 45 | 39.340 / 39.680% | 24.509 / 26.939% |
| Also follow the visible end | 28 / 30 | 22.281 / 25.008% | 46 / 45 | 39.340 / 39.680% | 25.553 / 27.962% |
| Also include link color | 28 / 30 | 22.872 / 25.578% | 47 / 46 | 38.625 / 38.871% | 25.998 / 28.371% |
| Density with all refinements | 27 / 29 | 23.776 / 26.375% | 45 / 44 | 32.773 / 32.939% | 26.119 / 28.331% |

The linked network preserved every previous hit in both runs. The endpoint correction recovered the logical overlap lost on photo 039. Including link color recovered the physical overlap lost on photo 034, at a small cost in pooled structural Dice. False positive pixels in the structural evaluation fell from 2,046,033 / 2,043,055 to 553,607 / 551,762. Mean Dice per damaged photo rose from 12.575 / 13.232% to 25.624 / 26.338%. The density control retained fewer hits and had weaker structural Dice but higher pooled logical Dice. The network has no consistent advantage in combined Dice over this control.

Across five products the standalone totals remain 348 / 349 logical hits, 195 / 202 physical hits and 40 / 34 healthy alarms. This improves localization on existing warnings. The largest remaining limitation is that 80 / 78 logical connector defects still have no overlap. The earlier regional check cannot trigger when two similar amounts of color conceal a wrong connection.

The main inspector is unchanged. The training data are healthy. The choice of features, color thresholds, pairing and outline rules remains engineered. Benchmark errors informed the endpoint and link checks, and we compared several expansion widths on these photos. The results are retrospective.

## Reproduction

The [complete report](shared_patch_body_results.txt) includes healthy calibration counts, gains, losses and means for each variant. The three other categories without recurring comparable regions and the tray with 15 regions are marked inactive.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=1 MALLOC_TRIM_THRESHOLD_=33554432 MALLOC_MMAP_THRESHOLD_=8388608
.artifacts/vision/bin/python -B -m normal_parts.shared_patch_body \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_patch_body_results.txt -
.artifacts/vision/bin/python -B -m unittest tests.test_shared_patch_body tests.test_shared_patch_balance
```

Fresh training on all five collections produced four inactive lines and 52 connector rows. The connector rows matched a replay with separately generated surface predictions. The 50 lines shared with the run before adding the refined density control were unchanged. A separate OpenCV recount from saved intermediate body masks matched the pooled and per-photo scores for the three network refinements.
