# Where could a missing part have been?

The [integrated inspector](PAIRED_LIVE.md) often covered the full accessible enclosure when it inferred a missing part. The 48 largest screw-bag warnings at seed 42 contained 7,591,194 predicted pixels, of which 955,857 fell outside the annotation. Many of the errors came from including the remaining parts and the background at the edge of the bag. For comparison, even a perfect correction of a completely missed 438-pixel connector would recover only 438 pixels.

## Learning from normal inventories

The same discovery procedure runs on all five collections. It searches for repeated moving components and two recurring lengths. Only screw bags supplied enough examples. For 114 of 360 normal training photos, the existing detectors found both recurring lengths and the usual count of compact components. Closed bright contours containing their centers supply rough foreground labels. A convolutional network learns these labels from grayscale patches. It has no coordinate channels. Half the examples are centered on labeled material and half are sampled uniformly.

At inspection time the [review](vacant_area.py) recomputes the original accessible area from the fitted margins and the current frame. It only acts if the incoming binary mask equals that area pixel for pixel. It clips the area to the largest foreground contour and excludes the pixels the network identifies as occupied. The frame, brightness rules and inventory discovery still rely on engineered assumptions. The network estimates the remaining visible objects. It cannot infer an absent object's exact former position.

## Paired count replay

The [replay](vacant_area_check.py) screens by predicted area and checks that every reconstructed proposal reproduces all three original counts before comparison. Equal counts cannot establish mask identity. The separate [live check](vacant_area_live.py) fits the inspector again and applies the exact mask comparison on each photograph.

| Screw-bag logical Dice | Seed 42 | Seed 7 |
|---|---:|---:|
| Integrated inspector | 92.85% | 92.79% |
| Clip to exterior contour | 94.04% | 93.96% |
| Exclude neural foreground | 94.33% | 94.14% |
| Both | 95.58% | 95.36% |

The combined review improved all 47 eligible outlines at seed 42 and all 46 at seed 7. The network alone worsened four and three. The combined correction removed 594,042 and 530,422 false pixels, at a cost of 154,487 and 118,608 correct pixels. Mean logical Dice on all 137 anomalous bags rose from 88.13% to 89.14% and from 88.78% to 89.73%.

| Five-product replay | Seed 42 | Seed 7 |
|---|---:|---:|
| Logical Dice | 93.68% | 93.53% |
| Structural Dice | 88.58% | 88.60% |
| Combined Dice | 93.17% | 93.04% |

All 15 pooled targets still passed. No healthy or physical defect mask changed. This experiment targets large logical errors identified on the development benchmark. The two fits use the same test photos.

## Reproduction

Use the roots from [the paired run](PAIRED_LIVE.md) in bottle, breakfast, bag, tray and connector order. The first command places the slowest collection first in the report. The live checks require the corresponding input manifests and training landmarks.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m vacant_area_check "${roots[2]}" "${roots[0]}" "${roots[4]}" "${roots[1]}" "${roots[3]}" | cmp - vacant_area_results.txt
python -B -m vacant_area_audit vacant_area_results.txt
python -B -m unittest tests.test_vacant_area
for seed in 42 7; do
  python -B -m vacant_area_live ".artifacts/five/live-both-$seed" "$seed" 2 "${roots[@]}"
done
```

## Does the network improve on its training rule?

The [control experiment](vacant_controls.py) repeated training and reproduced every recorded correction at its corresponding seed. All options below first clip the warning to the exterior contour. Each column uses the eligible photographs from that baseline. For the direct contour comparison, the detector can keep any surviving elongated component at inference, even when one expected length is missing.

| Pixels excluded from the available area | Logical Dice on bags at seed 42 | Seed 7 |
|---|---:|---:|
| All pixels above the discovered brightness threshold | 93.51% | 93.38% |
| Contours with detected centers | 95.25% | 95.12% |
| Network fitted at the corresponding seed | 95.58% | 95.36% |
| Occupied according to both networks | 95.60% | 95.46% |
| Occupied according to either network | 95.49% | 95.35% |

The single network improved on applying the labeling rule directly by 0.34 and 0.24 percentage points. Simply using brightness worsened 11 outlines in each run. Requiring agreement recovered some correct pixels and added 0.01 and 0.10 points over the corresponding single models. The [optional inspector](vacancy_inspector.py) uses one network per fit. Train it with `VacancyInspector.fit(scene, root, seed)` in place of `Inspector.fit(scene, root, seed)` and pass the same input image to `predict`. The original inspector stays available for paired comparisons.

```bash
python -B -m vacant_controls "${roots[2]}" | cmp - vacant_controls_results.txt
python -B -m vacant_controls_audit vacant_area_results.txt vacant_controls_results.txt
python -B -m unittest tests.test_vacant_area tests.test_vacant_controls
```

## Completed full-inspector verification

Both [fresh screw-bag runs](vacant_area_live_results.txt) completed successfully. Each refitted the integrated inspector and the occupancy model, then inspected all 341 photographs. The reviewer required pixel-for-pixel equality with the incoming enclosure mask before changing it. The original counts matched the paired checkpoint on every photo. The live comparison found exactly the 47 changed images at seed 42 and 46 at seed 7 predicted by the replay, with identical annotated, overlapping and predicted pixel counts. The remaining 294 and 295 masks respectively were unchanged pixel for pixel during the live comparison.

The exported rows contain the product, seed, total number inspected and changed count triples. They verify the earlier **vacancy** method. The later [relative travel method](TRAVEL_SUPPORT.md) and its forecast variants use a different broad-warning decision. These live runs do not establish end-to-end equivalence for those variants.
