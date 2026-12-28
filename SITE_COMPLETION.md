# Completing partially detected outlines

The texture detector highlighted the center of the dark object in bag 067 but missed much of its perimeter. The [previous stage](SITE_TWIN.md) localized 3,148 of 4,957 marked pixels in seed 42. A separate attempt at resolving the ambiguous ends in bags 030 and 037 still chose the wrong side after aligning crops to the strongest brightness edge. Those predictions remain unchanged.

## Learning to fill gaps

Use the typical elongated silhouettes already estimated from aligned healthy objects. Rotate and resize them, then perturb the boundaries using smooth random noise and erosion. Train a small convolutional network on 384 incomplete and complete pairs to recover the original silhouette. This network sees binary masks only.

At inspection, check whether the [texture search](SITE_WAVE.md) or [unexplained detail detector](SITE_DEBRIS.md) initiated a warning on an empty map. Later stages may already have revised that warning. Use the latest outline, skip nearly round regions and keep all previously marked pixels. Compare three ways to add pixels.

* Expand by a tenth of the learned scale, two pixels here.
* Add pixels with neural probability above 0.35.
* Take the union of both expansions.

The routing rule, corruption distribution, minimum axis ratio of 1.25, margin and probability cutoff are engineered. Test errors informed these choices. Neither the network nor the margin can recover a completely missed defect.

## Replay results

Pairs show seeds 42 and 7. Pooled scores include healthy alarms.

| Screw bags | Structural Dice (%) | Mean per damaged bag (%) | Logical Dice (%) |
|---|---:|---:|---:|
| Previous | 79.70 / 77.92 | 71.86 / 71.50 | 94.70 / 94.62 |
| Margin | 80.04 / 78.19 | 72.10 / 71.72 | 94.70 / 94.62 |
| Neural | 79.92 / 78.25 | 72.07 / 71.77 | 94.70 / 94.62 |
| Union | 80.03 / 78.27 | 72.10 / 71.78 | 94.70 / 94.62 |

Nine bags qualified per run and seven changed. The union improved both changed logical photos and four of five changed physical photos in seed 42. On damaged bag 065 it overexpanded the mask and Dice fell from 76.04% to 73.60%. In seed 7 all seven changes improved Dice. Bag 067 rose from 75.63% and 73.66% to 82.33% and 81.69%. Healthy alarms and complete misses stayed unchanged.

The neural contribution is small. A three-pixel expansion alone reached 80.09% and 78.24% pooled structural Dice. The union had the highest mean structural Dice among the three main options in both runs. These results do not establish that the learned method consistently beats a fixed margin.

## Verification

A second fit reproduced the weights and all three output masks on every bag under both seeds. The replay used fitted upstream models, cached masks for all 341 bags and prior pixel counts for the routing checks. None of the other four products triggered either check in the saved counts. Their results are carried forward. This is a retrospective experiment and still needs independent validation.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --completion
python -m unittest tests.test_site_completion
```

Compare `twin_anchor`, `completion_margin`, `completion_neural` and `completion_union`.
