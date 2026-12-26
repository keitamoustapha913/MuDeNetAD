# When a small change reveals a larger object

On breakfast box 024, a round object covers part of a divider. The earlier detector marked 153 pixels in one run and 90,432 in the other. The annotation covers 28,275 pixels. A good detector should identify the object even when most of it sits over other food of a similar color.

## What the detector learns

For each pixel, we record the strongest color saturation seen in any normal training photograph after smoothing over a 15 by 15 neighborhood. A connected patch exceeding this ceiling by more than 20 levels is a clue. We require a larger patch than any found on normal validation images.

We then look for round outlines at the scale of that patch. The first outline enclosing at least half the patch becomes a candidate. We compare the lightness and color distribution inside the outline with those of objects found in every fourth normal training image. The distance to the closest example must exceed the 95th percentile of distances measured on normal validation objects. Otherwise we keep the earlier prediction. A familiar object in the wrong place may be part of a larger inventory problem.

The existing shared inspector selects this check when it discovers a material layout. No product name or fixed component coordinates enter the decision. Circular proposals, search scales, smoothing, percentiles and the replacement rule are hand-designed. The object comparison uses nine summary statistics and nearest neighbors. It leaves the neural networks unchanged. We investigated these choices after viewing benchmark errors.

## Did normal references help?

Each pair shows pooled Dice in percent at seeds 42 and 7. The stage comparison reuses the [previous detector](SPIN.md) where no proposal qualifies.

| Comparison | Logical | Structural | Combined |
|---|---:|---:|---:|
| Previous | 86.51 / 85.77 | 84.61 / 80.11 | 86.14 / 84.75 |
| Shape alone | 79.51 / 78.60 | 85.40 / 81.63 | 80.98 / 79.69 |
| 90th or 95th percentile | 86.51 / 85.77 | 85.89 / 82.16 | 86.43 / 85.25 |
| 99th percentile or maximum | 86.51 / 85.77 | 84.74 / 80.27 | 86.17 / 84.78 |

Shape alone replaced five logical warnings and brought logical Dice below 80% in both runs. The normal appearance check preserved all five. At the 95th percentile only two predictions changed per run. On 016 the detector marked 8,173 pixels, including 7,993 of 8,149 annotated pixels. On 024 it marked 28,917 pixels, including 28,000 of 28,275 annotated pixels.

Mean Dice per damaged box rose from 38.24% to 39.56% and from 34.84% to 35.76%. Both boxes already had some overlap. Complete misses stayed at 41 and 45 of 90. False alarms stayed at two and five of 102 good boxes. The second run remains below the structural target.

Fresh integrated fits reproduced the selected route and all three pixel counts on all 550 evaluations across the two seeds.

## Reproducing the comparison

Use the breakfast-box dataset directory for ROOT and an existing empty output directory for OUT. Run from the repository root.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m normal_parts.overhang_check "$ROOT" "$OUT/stage.json.xz"
for seed in 42 7; do
    python -m normal_parts.repeated_inspector_check "$seed" "$ROOT" "$OUT" --overhang
done
python -m unittest tests.test_overhang
python -m normal_parts.overhang_results --live normal_parts_overhang_live.json.xz
```

The last command checks the committed evidence. The stage archive contains the output of the first command. The live archive groups the two integrated fit outputs by seed and then by dataset directory name. Verification checks the route and counts of annotated, correctly marked and predicted pixels for each image. Equal counts cannot establish identical mask shapes.
