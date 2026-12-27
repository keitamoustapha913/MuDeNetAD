# What should the missing part look like?

After the [oversized component experiment](SITE_SHELL.md), pushpins had the lowest pooled structural Dice. A partial grip can appear in the right compartment and still be broken. The earlier warning on tray 004 covered 4,728 pixels in the first run and missed all 472 annotated pixels. The annotation included material absent from the photograph.

## Estimating a normal shape

Use the stationary route from the [site discovery experiment](SITE_ROUTE.md). Only trays qualified. The route supplied a count of 15. Threshold the difference between the strongest and weakest color channels using the median Otsu threshold from normal training photos. Estimate typical component area from the largest 15 connected regions in each photo. This gave 633 pixels.

Take components within 10% of typical area from every fourth training image. Align their principal axes and put the brighter end of the central strip on the right. The median aligned silhouette estimates the colored body. The median grayscale image reveals a recurring narrow extension beyond it. This approach assumes elongated objects with a distinct foreground and a consistent asymmetry. The new stage uses statistical shape estimation and engineered matching rules.

## Comparing the template with a query

Ignore fragments below a quarter of the typical area. When the expected count remains but one component is smaller than the normal validation minimum, search translations and 72 rotations of the template. Score body overlap plus local brightness contrast along the extension. When evidence for the extension is weak, orient it toward the missing side and include it in the predicted gap.

For an extra component, measure how much of its smallest rotated rectangle it fills. Require a fill fraction at least 10% above the largest validation value. If an unusually large component appears instead, subtract the fitted normal body and apply the same check to the largest remaining fragment. Require that fragment to occupy over half the typical area. The shape test lets the earlier logical detector handle an extra intact pin.

## Results

Pairs show upstream starts 42 and 7. Both use the same deterministic shape correction. Each mean gives equal weight to all 81 damaged photos.

| Pushpin comparison | Pooled structural Dice (%) | Mean structural Dice (%) | Complete misses |
|---|---:|---:|---:|
| Previous | 23.98 / 22.20 | 20.75 / 21.96 | 42 / 43 |
| Body overlap alone | 30.42 / 28.66 | 26.70 / 27.88 | 33 / 34 |
| Use extension brightness for orientation | 31.60 / 29.77 | 28.43 / 29.61 | 33 / 34 |
| Local contrast and missing extension | 32.84 / 30.95 | 29.99 / 31.17 | 33 / 34 |
| Also separate extra objects | 33.92 / 31.80 | 32.94 / 34.14 | 33 / 34 |

Twelve partial objects, five separate extra objects and three touching extra objects received new outlines. All 91 logical and 138 normal trays kept their earlier predictions. Combined tray Dice reached 90.73 / 90.59. Example 004 now covers 270 marked pixels with 383 predicted. Example 015 still has only 39 overlapping pixels out of 473. A fragment near the tray wall can be difficult to orient.

Across five collections structural Dice reached 59.63 / 59.85 with 235 / 223 complete physical misses. Logical Dice stayed at 85.84 / 85.77 and combined Dice reached 83.50 / 83.45. No structural target has been met in this experimental pipeline. Test failures guided the choices above, so independent evaluation is still needed.

## Reproduction

Run `python -m normal_parts.site_piece_check` with the five product directories and then `python -m normal_parts.site_piece_results`. Index 5 with extra objects enabled selects the final method. A separate live refit through `normal_parts.site_piece.inspect` recomputed the route and reproduced all 310 tray decisions with blank incoming masks. All 20 replacement areas and overlap counts matched. Replay retained the previous counts on abstentions.
