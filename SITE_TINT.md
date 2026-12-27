# When should a small color change replace a broad warning?

The [silhouette experiment](SITE_PIECE.md) recovered missing parts but left large errors on discolored and foreign objects. On pushpin tray 062 the first prediction highlighted 5,812 pixels and overlapped only four of 928 marked pixels. A small color-based proposal covered 763 of them in 989 predicted pixels.

## Reusing normal-only learning

We integrated the earlier [normal color model](COLOUR_SUPPORT.md) into the experimental pipeline. It compares each smoothed color to a palette of normal images. A separate neural classifier distinguishes normal colors from random colors and perturbations of observed colors. A third check looks for background where it rarely appears in good products. Each collection supplies its own maximum normal validation area for each check.

Use the earlier proposal thresholds for blank masks. Keep distance-based outlines at their original size. The neural and background proposals retain their earlier expansion. Only replace a nonempty mask when the [normal count discovery](SITE_ROUTE.md) finds a reliable stationary or mobile population. Require a color-distance region larger than 25 pixels and a neural proposal exceeding its own validation maximum. Both must exceed their respective validation maxima. This compares areas without requiring spatial agreement. A background proposal alone cannot displace an existing warning.

The silhouette stage has final priority. In tray 004, a color proposal covered none of the missing pin. The silhouette recovered 270 pixels. For live inspection, pass the masks from the oversized component stage to `normal_parts.site_tint.inspect`. It includes silhouette priority.

## Controlled comparison

Pairs show upstream starts 42 and 7. Mean structural Dice gives each damaged photo equal weight. All alternatives retain the silhouette check. The single-color controls also allow the same background check on blank masks.

| Policy | Pooled logical Dice (%) | Pooled structural Dice (%) | Mean structural Dice (%) | Physical misses |
|---|---:|---:|---:|---:|
| Previous | 85.84 / 85.77 | 59.63 / 59.85 | 27.58 / 29.20 | 235 / 223 |
| Fill blanks only | 85.84 / 85.77 | 60.04 / 60.16 | 29.40 / 30.13 | 220 / 218 |
| Allow replacements everywhere | 85.73 / 85.55 | 58.79 / 59.31 | 30.50 / 31.30 | 217 / 215 |
| Repeated objects, distance only | 85.84 / 85.77 | 60.24 / 60.55 | 30.42 / 31.49 | 220 / 215 |
| Repeated objects, network only | 85.84 / 85.77 | 60.17 / 60.44 | 30.62 / 31.15 | 223 / 216 |
| Repeated objects, both checks | 85.84 / 85.77 | 60.49 / 60.74 | 31.97 / 32.12 | 217 / 215 |

Allowing replacements everywhere erased correct bottle predictions when a small color difference coexisted with a much larger composition problem. The restriction to reliable populations is an engineered choice informed by those errors. These are development results.

| Product | Structural Dice before (%) | Structural Dice after (%) | Complete misses after |
|---|---:|---:|---:|
| Juice bottle | 57.32 / 59.55 | 57.37 / 59.55 | 38 / 37 |
| Breakfast box | 65.43 / 65.21 | 65.44 / 65.21 | 61 / 61 |
| Screw bag | 41.99 / 40.29 | 54.52 / 53.22 | 46 / 44 |
| Pushpins | 33.92 / 31.80 | 46.70 / 43.96 | 32 / 33 |
| Splicing connectors | 44.90 / 46.10 | 45.12 / 46.10 | 40 / 40 |

The biggest pushpin gain came from more precise outlines. Only one complete miss was recovered per start on trays. Screw bags recovered ten and seven. Across all five collections combined Dice reached 83.59 / 83.54. No normal or logical image changed its recorded counts. False alarms remained 21 / 23 out of 575. The experimental pipeline still misses about half of all physical defects.

## Verification

Run `python -m normal_parts.site_tint_results` for all comparisons using stored candidate counts. Fresh fits on the five training and validation collections matched the archived color limits and selection results across all 1,568 queries per start before restoring shape priority. A separate check of the combined live inspector matched all 310 tray decisions per start including the areas and overlaps of 45 / 44 replacements. Incoming masks in that check were placeholders of the correct area. The comparison checks counts. It cannot establish bitwise mask identity.
