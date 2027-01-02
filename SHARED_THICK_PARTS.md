# Can the material between two parts predict their size?

The [previous standalone model](SHARED_MOBILE_SITES.md) touched just four of 108 logical connector defects in each run. A colored wire sometimes joins two ends into one connected shape. Counting colored shapes then loses the distinction between the parts and their connection.

## What the experiment learns

We apply the same check to all five collections. We use the first 96 healthy training images and every healthy validation image in each collection. At half the working resolution, we threshold color channel range using Otsu's method on training images. We close small gaps with a five-pixel square and try progressively wider square openings to remove thin connections. We keep groups of at least ten pixels and at least 15% of the largest area. We accept the first scale that gives two groups with a smaller-to-larger area ratio above 0.65 in every healthy example examined.

Only connectors qualified. Without opening, 28 of 96 training and 20 of 60 validation photos passed. A nine-pixel opening recovered pairs in all 156. The other four products retain the archived site study results. No product names or fixed locations enter the selection. The two-part assumption, candidate scales and decision rules are human choices.

For each pair we measure the distance between centers, the width of each end perpendicular to that line and the amount and displacement of colorful material in the gap. A small neural network predicts the average width of the ends from the average blue, green and red values of that material. Shuffling the training widths breaks the association while keeping the same examples and network initialization.

On the 60 healthy validation photos, mean absolute width error was 1.233 / 1.240 pixels with correct pairings and 18.288 / 16.478 with shuffled pairings. These are half-resolution pixels. Validation images also contribute to scale selection and alarm calibration.

## What changed on connector photos?

Pairs show seeds 42 and 7. A hit means at least one correct pixel. We checked the cached appearance predictions against the previous report. All methods fall back to those predictions when the new check is silent.

| Method | Logical Dice | Mean logical Dice per photo | Logical hits of 108 | Physical hits of 85 |
|---|---:|---:|---:|---:|
| Previous | 3.043 / 3.046% | 0.909 / 0.909% | 4 / 4 | 4 / 5 |
| Geometry | 84.786 / 84.786% | 38.435 / 38.435% | 53 / 53 | 8 / 8 |
| Shuffled prediction | 84.786 / 84.786% | 38.435 / 38.435% | 53 / 53 | 9 / 10 |
| Learned prediction | 86.299 / 86.299% | 46.369 / 46.371% | 72 / 72 | 16 / 16 |

All four methods left all 119 healthy photos unmarked. Learned combined Dice reached 82.441 / 82.437%. Structural Dice reached only 13.112 / 13.099%.

Most of the pooled improvement came from geometry. The detector marks the full photo for an absent pair with zero parts or an unusually short span. Large whole-photo annotations weigh heavily. It marks the gap for missing material, excess color for unusually dense material and a band for an unusual offset. A width mismatch highlights the connecting material and the difference between observed and expected end sizes. The learned check added 19 logical hits in each run relative to geometry alone. A lone end still falls back to appearance, and 69 physical defects escaped each run.

This standalone experiment leaves the shared inspector unchanged. Test failures informed the design. Repeating the benchmark checks reproducibility, while generalization still needs a blind evaluation.

## Reproduce

Use the appearance caches described in the [channel study](SHARED_FIELD_CHANNELS.md) and the committed site report. The [report](shared_thick_parts_results.txt) lists logical Dice, logical hits, structural Dice, physical hits, combined Dice, healthy alarms and mean structural Dice per photo on each method row. Separate rows give mean logical Dice.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B -m normal_parts.shared_thick_parts_report \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_thick_parts_results.txt -
```
