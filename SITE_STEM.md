# When the detector follows a neighboring component

After the [third-candidate check](SITE_RANK.md), all remaining complete logical misses were length errors in screw bags. On bag 110, the two attachment points were close together. The original model followed a neighboring part, measured lengths of 99 and 82 and highlighted the wrong location.

## Re-estimating the direction

We take every third normal training photo and extract the appearance around both learned attachment points in their estimated orientations. The pixelwise median becomes a common template. For each new component, compare 120 directions with this template after normalizing contrast. Reject directions that would approach the other attachment point within 1.25 learned radii over the first three radii. The angular spacing, exclusion rule and sampling rate are engineering choices.

The existing neural endpoint model then measures both aligned components. On bag 110 it estimated 37 and 80 in the first run, compared with typical lengths of 54 and 80. Projecting the missing interval back into the image recovered 658 of 880 marked pixels. Seed 7 recovered 691. On bag 037 both components looked short. The new warning reached 1,956 and 1,976 of 2,728 marked pixels.

## Which earlier warnings can change?

The check can fill an empty prediction. An existing warning can change only if it comes from the original length measurement and there is no strong third candidate. Applying the check to unrelated warnings lost correct detections of missing inventory and physical damage.

| Screw bag results | Mean logical Dice, 42 / 7 | Logical misses, 42 / 7 | Structural Dice, 42 / 7 |
|---|---:|---:|---:|
| Before either correction | 74.05% / 75.89% | 5 / 4 | 85.64% / 85.37% |
| After inventory correction | 77.71% / 79.14% | 4 / 3 | 85.64% / 85.37% |
| Both corrections | 82.21% / 83.02% | 0 / 0 | 85.64% / 85.37% |

Both runs recovered all complete logical misses even with normalized template matching alone. Excluding competing directions improved the mean in the first run. The same test photographs informed these choices. Damage and relationships on unseen products remain unverified.

## Verification scope

The live entry point is `normal_parts.site_mobile_review.MobileReview`. It accepts the inventory selected by the shared normal-image inspector. It gives a verified third candidate priority and checks exact mask equality before replacing length predictions. The archived replay uses equal area as a proxy for matching the earlier masks. The 11 and 10 nonempty replacements also matched the original intersection counts, which cannot prove pixel identity. The other changes filled empty masks. All 341 test proposals were independently refit for both seeds, including a control without excluding neighbors.

The five-product replay found some correct overlap on all 561 logical photographs in both runs. This does not imply perfect segmentation. For example, on bag 094 the predicted regions reached 441 and 435 of 887 marked pixels. Only 432 and 438 of the 561 logical photos exceeded 80% Dice. Fourteen and eleven scored below 50%. The audit checks source annotation sizes and recomputes scores using saved counts. A full rerun from images and blind evaluation remain necessary.

```sh
python -m normal_parts.site_stem_check "$BAG" 42
python -m normal_parts.site_stem_check "$BAG" 7
python -m normal_parts.site_stem_results "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
```
