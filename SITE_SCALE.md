# How far can better alarms take us?

We kept the [shared detector's outlines](SITE_MATCH.md) and changed how it decides to show them. A patch of moving food can vary much more than the rim of its compartment. We estimated the usual spread of each patch score from the last third of good training images, with 10% of the variance shared across locations. We compared the highest average score over contiguous squares of 1, 3 and 5 cells per side against the largest score on good validation photos. No product coordinates enter the comparison.

## What changed on 1,568 test photos?

These are the 3 by 3 results, selected retrospectively. Each pair shows seeds 42 and 7. The extra alarm can only release an existing proposal on the spatial route. The other routes stay fixed.

| Method | Logical Dice (%) | Mean logical Dice (%) | Logical misses | Physical misses | Good photos flagged | Structural Dice (%) |
|---|---:|---:|---:|---:|---:|---:|
| Original selector | 65.95 / 66.11 | 49.93 / 49.71 | 144 / 146 | 359 / 357 | 16 / 17 | 24.50 / 26.94 |
| Local distance | 65.88 / 66.13 | 50.89 / 51.07 | 135 / 134 | 340 / 338 | 19 / 20 | 35.93 / 38.43 |
| Local distance adjusted for usual variation | 66.20 / 66.46 | 52.07 / 52.29 | 127 / 126 | 334 / 332 | 17 / 18 | 27.81 / 30.17 |
| Neural mismatch score adjusted for usual variation | 65.94 / 66.20 | 50.77 / 51.24 | 136 / 132 | 351 / 348 | 19 / 21 | 24.78 / 26.96 |

Adjusted local distance recovered the most missed defects among these comparisons. Raw local distance had stronger pooled structural Dice. This gives little reason to adopt the neural mismatch alarm.

## Can any alarm reach the targets with these outlines?

For diagnosis only, we let an evaluator see the correct mask and decide whether to keep each proposed outline, including those already accepted. It could reject every false alarm. Adding an outline improves pooled Dice exactly when twice its precision exceeds the current Dice. Sorting by precision and checking every prefix therefore gives the maximum possible score. This calculation never supplies decisions to the detector.

| Spatial route | Maximum logical Dice (%) | Maximum structural Dice (%) |
|---|---:|---:|
| Breakfast boxes | 59.49 / 59.75 | 46.34 / 46.98 |
| Juice bottles | 60.49 / 61.04 | 59.60 / 59.78 |
| Splicing connectors | 32.62 / 35.26 | 54.43 / 56.02 |

Every ceiling falls below target. Future work needs to change the proposed pixels themselves. These limits apply only to the frozen experimental outlines. The main inspector is unchanged.

Run `python -m normal_parts.site_scale_check` with all five dataset directories as arguments to recreate the score archive. Run `python -m normal_parts.site_scale_results` to replay the comparisons and ceilings. The evaluation uses development data and provides no blind generalization estimate.
