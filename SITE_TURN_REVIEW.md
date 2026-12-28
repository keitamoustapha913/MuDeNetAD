# When the same part looks shorter after a turn

The [previous detector](SITE_SURFACE_LOSS.md) raised four and two alarms on 122 healthy bags. Every one came from combining inconsistent length measurements after rotating a photo. On healthy 067 the two screw heads sit close together. The original measurements in the second run included lengths of 37 and 77 samples. The healthy lengths are near 57 and 85. A search along the full shaft recovered lengths of 55 and 87.

## Rechecking the pair

The optional `--turn-review` fits the earlier [length classifier](SITE_TWIN.md) and median appearance templates from aligned, automatically discovered healthy pairs. It reuses the four sets of head candidates from the shared inventory. In each orientation the [direction search](SITE_RECHECK.md) compares both the common shaft profile and each full template over angles spaced three degrees apart. The endpoint network measures length again. A confident contradiction from the classifier vetoes the proposed assignment.

Require two distinct parts with different normal lengths under the whole-template search in at least three rotations. Keep the warning if either search finds an independent third part in any rotation. This is important on logical bag 042. The profile search alone supported a pair in all four views in the first run, but the whole-template search found a third part in three views. The detector kept the warning.

Only review a nonempty prediction if it is still the exact union of the disputed length masks, the original rotation vote accepted that union, the compact inventory had no matched warning and the enclosure check did not replace the missing-part prediction. This preserves corrections made by the other checks. The four rotations are correlated views of one photo. The voting rule, search angles, overlap checks and classifier veto are engineered.

## Paired replay

We fitted the classifier twice per seed. Its weights repeated exactly. We recomputed the mobile inventory options and four rotations for each nonempty incoming mask in the 341-photo replay. The remaining upstream checks used their saved predictions. Empty predictions cannot trigger the review.

| Screw bags | Seed 42 | Seed 7 |
|---|---:|---:|
| Healthy warnings before | 4 | 2 |
| Healthy warnings after | 2 | 0 |
| Incorrect healthy pixels before | 4,232 | 2,488 |
| Incorrect healthy pixels after | 1,603 | 0 |
| Pooled structural Dice before | 79.702% | 80.890% |
| Pooled structural Dice after | 80.413% | 81.571% |
| Pooled logical Dice after | 89.007% | 90.271% |
| Pooled combined Dice after | 88.832% | 90.098% |

The review cleared healthy 067 and 102 in both runs. The first run still marked 080 and 097. All logical and damaged masks stayed identical. The improvement in pooled Dice comes entirely from removing false positives on healthy photos, which count in each denominator. Mean structural Dice per damaged photo stayed at 73.100% and 73.207%.

These examples informed the design. This comparison cannot establish how often a genuine defect would be suppressed on unseen products. Run `python -m unittest tests.test_site_turn_review` and compare the [inventory command](SITE_INVENTORY_TOTALS.md#reproduction) with and without `--turn-review`.
