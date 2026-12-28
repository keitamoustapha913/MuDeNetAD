# Checking whether two familiar lengths explain a warning

The mobile inventory detector sometimes found different endpoints when we turned a healthy bag through a quarter turn. Combining the warnings could cover a large part of a perfectly normal screw. On one bag a second ranking network also counted an extra part.

## What we tried

Requiring three views to mark the same pixels reduced the area of some incorrect warnings. It also removed correct pixels. In a seed 42 replay on disputed length masks, structural Dice improved from 62.83% to 66.72%, but mean logical Dice per photo fell from 72.52% to 62.43% and structural misses increased from 15 to 18. We discarded that change.

Instead we checked whether two independent sources of evidence agree that a pair is normal.

1. Reuse the contour procedure that supplies training examples for the span detector. It discovered two typical lengths, 115 and 171 pixels. Require a consistent set of proposals at both lengths.
2. Project both outlines onto the neural material map. Measure average support for each part. Find the largest connected patch of predicted material outside both projections and their margin.
3. Learn the minimum support for each part and maximum unexplained area from the 29 healthy validation bags where both lengths were found. Keep the warning if either part has too little support or too much material remains unexplained.

Only local length and surplus warnings qualify. A compact part warning from either the initial scan or its learned review prevents cancellation. The later damage checks run even when we clear a length warning. The procedure assumes a pair of spans, uses an engineered projection and depends on the network recognizing extra material.

## Why check for leftover material?

Logical case 042 contained the expected pair plus another screw. The contour procedure still found both normal lengths. The largest unexplained patch contained 15 and 78 cells of the neural map at seeds 42 and 7. Healthy maxima were 10 and 6. Both runs retained the extra-part warning.

## Paired replay

| Measurement | [Previous](SITE_COLOR_EXTENT.md) | Reviewed pair |
|---|---:|---:|
| Healthy alarms out of 122 | 10 / 5 | 4 / 2 |
| Healthy pixels marked in error | 20,471 / 8,325 | 4,232 / 2,488 |
| Logical Dice | 88.882 / 90.220% | 88.989 / 90.256% |
| Structural Dice | 62.828 / 64.540% | 67.810 / 66.656% |
| Mean structural Dice per damaged photo | 56.903 / 56.126% | 57.891 / 56.126% |
| Combined Dice | 88.412 / 89.725% | 88.553 / 89.786% |

Logical defect predictions stayed unchanged. The logical score increased because healthy false positives enter its denominator. On damaged bag 064 the first run recovered 2,091 correct pixels after a misleading length warning had covered only 45. On 076 the second run removed a misplaced warning and still missed the defect. Both runs missed 15 of 82 damaged bags.

The test photos informed development. For reproduction compare the [inventory command](SITE_INVENTORY_TOTALS.md#reproduction) on screw bags omitting `--arc-texture`, with and without `--pair-review`. Earlier color comparisons omit this option.

Fresh end-to-end fits from the original photos reproduced the replay counts, means, misses and healthy alarm counts at both seeds. All 1,177 site tests passed.
