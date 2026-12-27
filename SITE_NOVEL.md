# Finding a small defect by learning its surroundings

Breakfast boxes accounted for 1,077,639 incorrectly marked or missing pixels across the good and physically damaged photos in the [previous experiment](SITE_BEND.md) at seed 42. The next largest count was 417,159 on bottles. In box 014 a compartment warning covered 88,692 pixels for 4,178 marked pixels. We tested whether a network could tell where within a compartment a small stain or foreign object was located.

## What the network learns

Each collection uses the same procedure. Resize to 192 pixels square. Reserve the last 80 sorted good training photos for practice. On the others count how often a pixel color occurs with its surrounding average color, how often it occurs in its region, and how often the average color occurs with a particular amount of brightness variation. Measure that last relationship both locally and globally in windows of 5 and 15 pixels. These six counts are converted to rarity scores using the reciprocal square root of one plus the count.

On each reserved photo create four clean crops and twelve crops with artificial brightness changes, color blends or content copied from elsewhere. Train a small convolutional network to highlight the edited pixels using only the six rarity maps. Separate fits use seeds 42 and 7. The network has no product name or supplied compartment boundaries.

For each photo, take the strongest average response in windows of 3 and 9 pixels and divide each by the corresponding maximum on good validation photos. The two peaks can be in different locations. Draw the outline above 35% of the peak pixel response. We tested three outline thresholds and several ways to use these scores.

## Which warnings should change?

Pairs give seeds 42 and 7 on the same 1,568 photos. Both checks require each ratio to exceed one unless stated otherwise.

| Policy | Pooled logical Dice (%) | Pooled structural Dice (%) | Mean structural Dice (%) | Physical misses of 432 | Good alarms of 575 |
|---|---:|---:|---:|---:|---:|
| Previous experiment | 85.84 / 85.77 | 60.65 / 60.89 | 34.79 / 34.78 | 198 / 198 | 21 / 23 |
| Replace any warning when both checks pass | 73.49 / 72.59 | 54.94 / 53.94 | 25.77 / 26.30 | 217 / 213 | 35 / 33 |
| Fill blanks when both pass | 85.82 / 85.75 | 60.83 / 61.23 | 35.87 / 36.40 | 186 / 183 | 35 / 33 |
| Fill blanks on the spatial route with a stronger broad response | 85.83 / 85.76 | 60.96 / 61.28 | 35.55 / 36.19 | 191 / 187 | 23 / 26 |

The attempt to narrow existing warnings failed. It could erase correct broad predictions. We retained only additions to empty masks on the [spatial route](SITE_ROUTE.md), where regional appearance is meaningful. This excludes collections routed to repeated object inspection. We require the smaller window to exceed its validation maximum and the larger to exceed 1.2 times its maximum. The route and margin were selected after examining benchmark results. The stronger check trades some recoveries for fewer false alarms.

This recovered 4 / 8 breakfast boxes, 2 / 1 bottles and 1 / 2 connectors. The two runs added 2 / 3 false alarms. Pooled combined Dice reached 83.64% / 83.59%. All ten logical and combined targets remain met, and all five physical targets remain unmet. Oversized warnings including box 014 remain unresolved. The experiment leaves the main detector unchanged.

## Reproduce the comparison

With the five dataset paths in the shell array named roots, run the following from the repository root.

```bash
python -m normal_parts.site_novel_check "${roots[@]}"
python -m normal_parts.site_novel_results
python -m unittest tests.test_site_novel
```

The first command regenerates the archive. The second can run independently from the committed counts. Index 3 uses the 35% outline and spatial selects the retained policy. The archive omits proposals when both ratios are below 0.25, which cannot trigger any tested policy. A separate breakfast-box refit reproduced the stored scores and overlap counts for both starts on all 275 photos.
