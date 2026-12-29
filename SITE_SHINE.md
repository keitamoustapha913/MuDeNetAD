# Finding a reflection between moving components

After the [neighborhood predictions](SITE_INVENTORY_ZONE.md), three of the largest remaining missed areas lay between components. The same place can show dark fruit in one healthy photo and a pale tray in another. A long straight reflection on photo 022 was visible to the [line detector](SITE_GLINT.md), but the short highlights on 006 and 015 needed a different measurement.

## Learning where to inspect

The optional `--shine` stage runs after `--zone` on empty predictions from the region inventory. It reuses the [neural model of two appearances](SITE_EXPOSURE.md). From the 351 healthy training photos it estimates the two brightness distributions at each location, where both appear and how large that region is. No component coordinates or product names enter the fit. The learned regions contained 62,952 and 62,440 pixels at seeds 42 and 7. Both produced a scale of 64 pixels and a brightness cutoff of 107.

## Detecting and outlining the change

Compare each lightly blurred pixel to the brighter of two pixels on opposite sides, trying four directions. A one-sided step in brightness cannot produce a positive response along that direction. Average the strongest positive difference over a square window. The comparison distance is the learned scale divided by 20 and rounded, here three pixels. The window extends four such distances on each side. Its center must be more than 16 pixels inside the visible surface. Padding the distance map with zeros excludes crop boundaries. The maximum over healthy training and validation photos was 1.039 in both fits.

On a warning, a long straight reflection takes priority. We extend its outline using [color prediction](SITE_CAST.md), choosing the predictor by healthy validation error. Otherwise we use the [adjacent patch check](SITE_EXPOSURE.md) for a broad reflection or compact object. If neither fires, we select the exposed area near the peak where darker components usually appear. We bridge small gaps only to find the connected component, then remove the added pixels.

## Controls

| Check on previously empty photos | Damaged boxes flagged, seeds 42 / 7 | Additional healthy alarms |
|---|---:|---:|
| Long line, direct length times contrast | 1 / 1 | 0 / 0 |
| Long line, learned score | 1 / 1 | 1 / 0 |
| Adjacent patch check alone | 3 / 3 | 0 / 0 |
| Two-sided comparison, width 5 | 4 / 4 | 2 / 2 |
| Two-sided comparison, width 13 | 4 / 4 | 3 / 3 |
| Two-sided comparison, width 25 | 4 / 4 | 0 / 0 |

All widths used the same three-pixel comparison distance and excluded the integer half-width plus four pixels at the boundary. The same four cases passed with four additional pixels of clearance at width 25. We also explored larger comparison distances. The window and outline rules were chosen after looking at development cases. The new warning is an engineered measurement on a learned region. These results do not isolate a neural advantage.

| Structural photo | Peak | Outline used | Dice, seeds 42 / 7 |
|---|---:|---|---:|
| 006 | 2.116 | Exposed surface | 81.57 / 81.57% |
| 015 | 1.471 | Connected area near peak | 75.68 / 75.68% |
| 019 | 1.499 | Compact object | 89.98 / 88.52% |
| 022 | 2.381 | Line with color extension | 88.24 / 87.34% |

## Paired replay

| Breakfast box metric | Before | After |
|---|---:|---:|
| Complete structural misses out of 90 | 25 / 26 | 21 / 22 |
| Mean structural Dice per damaged photo | 52.28 / 51.23% | 56.01 / 54.93% |
| Pooled structural Dice | 88.325 / 87.564% | 89.193 / 88.437% |

The [per-photo counts](site_shine_counts.csv) retain nonempty masks from the [previous replay](site_inventory_zone_counts.csv). All healthy and logical counts stayed unchanged. The two runs vary the surface region fit and the color predictor. The patch networks retain their original pair of starts. The other four products retain their previous results. See the [full command](SITE_INVENTORY_TOTALS.md#reproduction). Independent testing remains necessary.

Fresh fits of this stage reproduced all four changed area and overlap counts per seed. The replay checked all 275 rows per seed against the preceding results and preserved every nonempty prediction.
