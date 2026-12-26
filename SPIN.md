# Which way is the label facing?

On damaged bottle 085 the detector found part of a sideways banana drawing. The annotation covers the whole turned label. At seed 42 the original warning touched 1,420 of the 11,611 affected pixels. Comparing the photograph with a rotated reference recovered 11,189 of them.

## Comparing orientations

We reuse the [normal detail references](IMPRINT.md) for each discovered component. Each one can move within its learned neighborhood. We rotate the expected detail in 45-degree steps, then search for the position that best matches the photograph. To qualify, a turn must match at least as well as the weakest upright example on the normal validation set. Its improvement over the best upright reference must exceed every normal improvement.

We also compare upright examples of other learned varieties. Otherwise a mismatched picture can look more like a turned version of the expected picture than an upright one. This matters when an empty bottle makes the variety hard to recognize. We retain the earlier warning when it covers at least twice the proposed area. We also leave half-turns to the previous detector because the drawing can be upside down while the label still occupies the expected footprint. These are human-designed rules chosen after reviewing benchmark results.

For accepted turns the prediction includes the observed footprint and the upright footprint at the same center. Otherwise we consider a second correction. The neural surface detector already produces a wide mask and a smaller one that requires stronger local evidence. We take the smaller nonempty mask only if the composition detector raised no warning and the previous prediction exactly matches the wide mask. Narrowing every surface prediction also cut away useful evidence about logical defects.

## Bottle comparison

Each pair shows pooled Dice in percent at seeds 42 and 7.

| Comparison | Logical | Structural | Combined |
|---|---:|---:|---:|
| [Previous color check](TINT.md) | 86.19 / 87.08 | 80.54 / 80.98 | 85.56 / 86.36 |
| Turn check with one upright reference and no area check | 83.32 / 85.62 | 83.85 / 84.36 | 83.50 / 85.52 |
| Compare all upright references without area check | 85.48 / 87.08 | 83.85 / 84.36 | 85.37 / 86.79 |
| Turn check with area protection | 86.19 / 87.08 | 83.85 / 84.36 | 85.98 / 86.79 |
| Conditional surface refinement alone | 86.24 / 87.09 | 81.58 / 81.67 | 85.72 / 86.47 |
| Turn check and unconditional surface refinement | 84.41 / 85.99 | 84.64 / 84.62 | 84.50 / 85.86 |
| **Turn check and conditional refinement** | **86.24 / 87.09** | **85.17 / 85.28** | **86.16 / 86.91** |

Searching another five degrees either side of each angle gave 85.17% and 85.29% structural Dice. We kept the simpler search. The turn correction changed six and seven damaged images. The surface correction improved some outlines but removed true pixels on others. For example, on 005 the first run's overlap fell from 2,608 pixels to 1,022. Mean structural Dice per damaged bottle rose overall to 69.91% and 66.49%. Complete misses stayed at 8 and 11 of 94. Good bottles flagged stayed at 5 and 2 of 94.

Fresh integrated fits at seeds 42 and 7 matched the replay route and pixel counts on all 660 bottle evaluations.

## How stable is the target crossing?

The margin over 85% is small. Removing just one image at a time brought structural Dice down to 84.37% and 84.50% in the worst cases. In 10 of 188 leave-one-out evaluations at seed 42 and 4 of 188 at seed 7 the result fell to 85% or below.

We also resampled the 94 good and 94 damaged photographs separately with replacement 5,000 times, preserving both group sizes. The central 95% of the resulting scores spanned 81.44–87.67% and 81.55–87.69%. Only about 54% and 56% of the resamples cleared the target. This checks sensitivity to the mix of photographs on a known benchmark. It cannot establish performance on unseen production data.

## Reproduction

Set ROOT to the bottle dataset and OUT to a fresh output directory.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$OUT/single" "$OUT/alternative" "$OUT/refined"
for seed in 42 7; do
    python -m normal_parts.spin_check "$ROOT" "$seed" "$OUT/single"
    python -m normal_parts.spin_check "$ROOT" "$seed" "$OUT/alternative" --alternatives
    python -m normal_parts.spin_check "$ROOT" "$seed" "$OUT/refined" --alternatives --refine
    python -m normal_parts.repeated_inspector_check "$seed" "$ROOT" "$OUT" --spin
done
python -m normal_parts.spin_results --live normal_parts_spin_live.json.xz
python -m normal_parts.spin_results --live normal_parts_spin_live.json.xz --sensitivity
```

The last commands verify the committed archives. The stage archive groups individual outputs by seed, dataset directory name and comparison method. The integrated archive groups complete predictions by seed and dataset directory name. Stage comparisons reused the same normal landmark fit at each seed. The full fits relearned the landmarks. The replay compares prediction area and overlap to identify the wide surface mask. The integrated detector checks exact mask equality before switching. Verification compares the selected route and the truth, overlap and prediction counts for each photograph. These counts do not prove identical mask geometry.
