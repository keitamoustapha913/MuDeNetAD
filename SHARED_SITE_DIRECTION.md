# Which end should have a tip?

Several missed pushpins had bent or shortened tips. The [earlier bend detector](SHARED_SITE_BENDS.md) looked at both ends of a pin and inspected the one with the strongest visible extension. Damage can weaken the very signal that tells the detector where to look.

We asked a second question. Can the plastic body tell us where the metal tip should be, even if the tip is missing?

## Learning direction from healthy objects

1. Screen all five products for a consistent number of separated colorful parts in healthy photos. Only pushpins qualified. The screen learned 15 components per tray.
2. Align each component with its long axis. Use the strongest visible extension on 1,440 healthy components as an automatic training label. Show the direction network only the grayscale image multiplied by the soft body silhouette. Train on both orientations, swapping the label after a half turn.
3. At inspection time, combine the direction predictions from both orientations. Inspect the predicted end using the earlier networks trained with simulated cuts and bends. One sees brightness and color variation. The other sees brightness alone. The color network draws the outline.
4. Add the strongest qualifying component's outline to the [shuffled silhouette prediction](SHARED_SITE_SHUFFLE.md). Each check uses the same prior mask. A hit means at least one predicted pixel overlaps the annotation.

Body direction agreed with the visible end on 1,022 / 1,021 of 1,035 healthy validation components. The visible end is a proxy, so these numbers measure agreement rather than absolute direction accuracy.

## Results on 310 test photos

Each pair shows seeds 42 and 7. Mean Dice gives every damaged tray equal weight. Pooled structural Dice includes healthy false positives.

| Method | Pooled structural Dice | Mean structural Dice | Hits of 81 | Healthy alarms of 138 |
|---|---:|---:|---:|---:|
| Previous prediction | 66.200 / 62.789% | 50.545 / 52.333% | 59 / 63 | 2 / 2 |
| Visible end, color model | 66.240 / 62.238% | 55.647 / 53.969% | 67 / 65 | 16 / 13 |
| Body direction, color model | 67.345 / 63.495% | 60.131 / 59.057% | 73 / 73 | 17 / 15 |
| Visible end, both models | 66.534 / 63.037% | 54.816 / 53.986% | 65 / 65 | 10 / 3 |
| Body direction, both models | 67.738 / 64.266% | 59.300 / 58.847% | 71 / 71 | 10 / 3 |
| Body direction, both models, extended calibration | 67.916 / 64.282% | 59.300 / 58.847% | 71 / 71 | 7 / 2 |
| Two independent fits must agree | 66.554 / 63.921% | 52.113 / 57.453% | 61 / 69 | 2 / 2 |

The cleanest direction comparison uses both models with validation thresholds. Changing the end selection reached six more damaged trays in each run at exactly the same healthy alarm counts. Each model had to exceed its own highest healthy validation score on the same component and end.

Extended calibration includes the healthy training examples when setting those limits. It recovered 12 / 8 missed trays over the previous prediction. Logical Dice moved from 85.176 / 85.017% to 85.166 / 85.016%, with the same 78 of 91 logical hits. Combined Dice rose from 84.921 / 84.704% to 84.933 / 84.720%. This option still missed ten damaged trays per run and raised five additional healthy alarms in the first run.

The stricter control repeats the extended check with seed plus one and requires both fits to agree on the same component and end. The first fit draws the mask. This preserved the previous healthy alarm counts but recovered only 2 / 6 trays. Neither choice reaches 85% structural Dice.

The benchmark review motivated the direction model and the subsequent calibration and agreement comparisons. This is a retrospective experiment. The shape mask, alignment, end windows and simulated edits still use engineered rules. Other products did not qualify, and the shared inspector is unchanged.

## Reproduction

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.shared_site_direction_report \
  /data/juice_bottle /data/breakfast_box /data/screw_bag /data/pushpins /data/splicing_connectors
```

The [report](shared_site_direction_results.txt) includes the [earlier coverage and window diagnostics](SHARED_SITE_BENDS.md) and healthy direction agreement. Results list seed, method, logical Dice and hits, structural Dice and hits, combined Dice, healthy alarms, mean structural Dice per damaged photo, correct and incorrect predicted pixels on damaged trays and zero-based indices of newly reached damaged photos. Dice values are percentages.

The weak and contrast controls rank by low center signal and off-axis signal minus center signal. Gray uses brightness for scoring. Agree calibrates the lower raw model score. Strict compares scores with their individual healthy maxima before taking the lower margin. Combined extends calibration. All variants use the color model's outline. Retraining the direction and damage models twice using separately regenerated shuffled silhouette baselines produced byte-identical reports.
