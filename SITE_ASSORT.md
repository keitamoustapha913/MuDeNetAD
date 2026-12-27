# When a normal mixture becomes too uniform

After the [material boundary experiment](SITE_FILL.md), breakfast boxes were the only product below the experimental logical Dice target. Some boxes contained just one of two expected ingredients. The earlier checks sometimes found a small local change or highlighted a different compartment. A region can still look like food throughout while losing one of its usual ingredients.

## Learning from normal photos

Use the existing spatial route when normal photos form one appearance group. Only the boxes qualified in these five collections. Find regions agreed on by two position classifiers. Within each region, a small network produces eight responses per patch from color, texture and normalized color features. Training rewards similar responses among four nearest neighbors and penalizes low variation within each photo. This encourages spatially coherent distinctions without naming ingredients.

For each response, measure the smallest variance seen across normal validation photos. A new photo triggers a regional warning if any response has less than half that variance in each of two fits. The two fits can use different responses. If exactly one region triggers, replace the previous mask with that region unless the old mask covers more than 2.5 times its area. This preserves broad warnings. Region selection, cutoffs and replacement remain engineered. A low variance is evidence of lost diversity, not proof of a specific missing ingredient.

## Breakfast-box results

Pairs use upstream starts 42 and 7. Both use the same two diversity fits. Raw features use the same regions and decision rule with standardized, clipped inputs. Smoothing averages learned responses over a five by five window before measuring variation.

| Method | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Logical misses | Good alarms |
|---|---:|---:|---:|---:|---:|
| Previous | 78.49 / 77.95 | 65.37 / 64.59 | 76.36 / 75.69 | 8 / 8 | 4 / 4 |
| Raw features | 79.38 / 79.35 | 63.18 / 62.60 | 76.75 / 76.51 | 7 / 7 | 6 / 6 |
| Smoothed network | 80.94 / 80.80 | 65.37 / 64.59 | 78.21 / 77.85 | 7 / 7 | 4 / 4 |
| Network | 81.92 / 81.86 | 65.37 / 64.59 | 78.98 / 78.68 | 5 / 5 | 4 / 4 |

Mean logical Dice per defective box rose from 69.95 / 69.39 to 76.65 / 76.80. The cut matters. At a ratio of 1.5, the first run raised five good alarms and structural Dice fell to 57.32%. At 2.5 it missed seven logical cases. We examined test failures and thresholds during development. These are retrospective comparisons.

All five products now exceed 80% pooled logical Dice in this experimental pipeline. Across all photos logical Dice reached 83.63 / 83.54, combined Dice 80.94 / 80.96 and structural Dice stayed at 55.51 / 56.35. There were 25 / 22 complete logical misses, 254 / 245 physical misses and 21 / 23 good alarms. Boxes and connectors remain below 80% combined individually. No product meets the structural target here. The stronger standalone detector is unchanged.

## Reproduction

Run `python -m normal_parts.site_assort_check` with the five product directories to refit and count pixels using saved routing evidence. Run `python -m normal_parts.site_assort_results` to replay the table. A separate call to `normal_parts.site_assort.inspect` on normal training and validation photos and all 275 box queries reproduced the archive with blank incoming masks. All 27 proposals matched in area and overlap. The replay uses the previous predictions' actual areas for the replacement guard.
