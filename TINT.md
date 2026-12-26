# Distinguishing discolored material from missing contents

On four damaged bottles the previous detector found the discolored liquid but left large gaps or also highlighted healthy labels. A useful clue comes from good bottles. Areas that change color between naturally occurring varieties tell us where the liquid is visible.

The appearance model groups normal images and aligns the silhouettes. At each position we compute how much the group averages vary. Otsu's method separates high and low variation. The [component check](IMPRINT.md) aligns the expected parts in the actual photograph so we can exclude them from the proposed material mask.

The replacement requires a widespread change. We count unusually different pixels and sum the deviations after limiting each pixel's contribution. Both measurements must exceed twice their respective maxima on good validation examples. More than three quarters of the main region must also show a color change. These thresholds were chosen during development.

A missing material can also look like a widespread color change. We measure how much of the region is darker than half the dimmest normal group reference at each position, using the brightest color channel. If that area exceeds the normal validation range, we retain the earlier prediction. This kept the detector from replacing logical warnings on empty or underfilled bottles.

## How much of the region should we highlight?

Each pair shows seeds 42 and 7. All values are pooled Dice percentages on bottles.

| Approach | Logical | Structural | Combined |
|---|---:|---:|---:|
| Previous | 86.19 / 87.08 | 75.32 / 75.59 | 84.91 / 85.70 |
| Main region without checking for missing material | 85.29 / 86.06 | 78.83 / 79.27 | 84.56 / 85.25 |
| Main region with that check | 86.19 / 87.08 | 78.83 / 79.27 | 85.36 / 86.16 |
| Extend to half the variation threshold | 86.19 / 87.08 | **80.54 / 80.98** | **85.56 / 86.36** |
| Extend to one quarter | 86.19 / 87.08 | 80.53 / 80.99 | 85.55 / 86.35 |

We kept the half-threshold extension. The two extensions gave similar pooled scores and the narrower one gave slightly higher mean structural Dice in both runs. The selected check changed only structural images 045, 052, 055 and 056. On 055 at seed 42 the correctly highlighted area grew from 23,927 to 33,299 of 36,897 damaged pixels.

**Large defects explain the gain.** Mean Dice per damaged bottle rose from 67.05% to 67.77% and from 64.06% to 64.80%. Complete misses remained at 8 and 11 of 94. Good bottles flagged remained at 5 and 2. Decisions depended on benchmark comparisons and need independent testing.

## Reproduction

Use the bottle dataset as ROOT and a fresh output directory as OUT.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$OUT/stage"
for seed in 42 7; do
    python -m normal_parts.tint_check "$ROOT" "$seed" "$OUT/stage"
    python -m normal_parts.repeated_inspector_check "$seed" "$ROOT" "$OUT" --tint
done
python -m normal_parts.tint_results --live normal_parts_tint_live.json.xz
```

The last command checks the committed archives. Each groups the individual JSON outputs by seed and then by dataset directory name. The separate stage can reuse the normal landmark fit used in the alignment experiment. The full detector learns it again and shares its existing normal appearance statistics with this stage. The other four products reuse the previous verified fits.

Both freshly trained integrated runs matched the predicted route and all three per-image counts on all 660 bottle evaluations. The verifier also checks the previous stage before applying the color proposals.
