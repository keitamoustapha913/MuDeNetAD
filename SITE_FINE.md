# Does a finer grid recover small defects?

We doubled the grid from 16 to 32 cells per side. Each cell still measures color and texture over six by six samples. The shared network learns outlines from connected regions replaced in good photos. We fit separate networks for complete and partial replacements, using all five training collections and starts 42 and 7. The smaller cells change the physical scale of the network's receptive field and the synthetic edits. This comparison therefore measures the full effect of changing the grid.

## Separate drawing from detection

The starting point is the [foreground ensemble](SITE_RELOCATE.md). First we replaced existing local outlines on the three spatial collections while preserving full-frame warnings, site counts and inventory decisions. Then we tested a separate use of the finer model on all five products. It could add an outline only to a blank prediction, with a peak score above every healthy validation peak for that collection.

The last comparison requires both this peak and the [16 by 16 patch comparison](SITE_SCALE.md) to exceed their respective healthy validation maxima. The latter uses the strongest three by three average of location-adjusted nearest-patch distances. Both checks refer to the same photograph. They need not peak in the same place. We selected this combination after examining development results.

| Approach | Logical Dice (%) | Mean logical Dice (%) | Logical misses | Physical Dice (%) | Physical misses | Good photos flagged |
|---|---:|---:|---:|---:|---:|---:|
| Starting point | 72.65 / 72.60 | 51.38 / 51.10 | 144 / 146 | 24.50 / 26.94 | 359 / 357 | 16 / 17 |
| Replace local outlines | 72.36 / 71.56 | 50.22 / 49.65 | 151 / 152 | 18.48 / 20.61 | 358 / 356 | 16 / 17 |
| Add on fine peak | 72.53 / 72.44 | 54.21 / 53.84 | 118 / 122 | 27.81 / 28.79 | 323 / 321 | 29 / 32 |
| Add with both checks | 72.84 / 72.82 | 53.32 / 53.21 | 128 / 128 | 27.51 / 29.83 | 336 / 332 | 18 / 20 |

The table uses complete replacements for training and a threshold of half the peak to draw outlines. Additional threshold, training and alarm comparisons are available in the replay. Pooled combined Dice after both checks was 69.24% / 69.44%.

## Which photos benefited?

A recovery requires the added outline to overlap the annotation. Counts are out of the same 1,568 photographs in both runs.

| Product | Logical recoveries | Physical recoveries | Extra good photos flagged |
|---|---:|---:|---:|
| Breakfast boxes | 1 / 1 | 2 / 1 | 0 / 0 |
| Juice bottles | 14 / 16 | 19 / 22 | 0 / 0 |
| Pushpins | 0 / 0 | 2 / 2 | 1 / 1 |
| Screw bags | 0 / 0 | 0 / 0 | 0 / 1 |
| Splicing connectors | 1 / 1 | 0 / 0 | 1 / 1 |

Most recoveries came from bottles. Among 211 physical defects smaller in area than a single original grid cell, misses fell from 194 / 195 to 192 / 193. Mean Dice on that subset rose from 2.92% / 3.12% to 3.09% / 3.30%. Small defects remain a major limitation. A useful next test would train on changes smaller than one coarse cell and compare them with clean local variation. The main inspector stays unchanged.

## Reproduction

Run `python -m normal_parts.site_fine_check` with the five product directories and then `python -m normal_parts.site_fine_results`. The latter combines measured fine outlines with archived prior decisions. Run `python -m normal_parts.site_fine_verify` with the same directories to train without queries and compare live supplemental pixel counts and overlaps for each photo with the replay. It uses blank incoming masks to exercise every proposal, including those normally suppressed by an earlier warning.

The independent refit matched predicted area and overlap on all 1,568 photographs at each start. This verifies 3,136 count comparisons for the supplemental stage. It does not establish pixel-for-pixel equality or blind generalization.
