# Following faint repeating texture

The opening review left screw bag structural Dice at 85.016 / 84.508%. A faint part on photo 045 illustrates the cause of the gap between seeds 42 and 7. The earlier masks covered 1,384 / 691 of 1,673 defective pixels. An outline across the threads can include a lot of background while missing the ends.

## Method

The inspector learns the proportions and contrast of isolated elongated parts from normal training images. For a small warning with contrast below the first percentile of these examples, it estimates the direction and spacing of repeating texture with a Fourier transform. It then measures how strongly nearby pixels follow that rhythm. It uses the elongated region overlapping the warning and preserves a wider end when the existing prediction extends beyond the texture.

On a synthetic striped rectangle, padding the estimate by three pixels included 458 background pixels. Reducing the padding to two retained all 1,775 target pixels and reduced the excess to 250. We kept the two-pixel setting despite slightly lower benchmark Dice.

| Screw bag method | Structural Dice |
|---|---:|
| Previous opening review | 85.016 / 84.508% |
| Allow any contrast | 83.616 / 83.391% |
| Omit the wider end | 84.725 / 84.445% |
| Amplitude cutoff 1.2 | 85.475 / 84.831% |
| Amplitude cutoff 1.4 | 85.451 / 85.179% |
| Selected cutoff 1.3 | **85.455 / 85.176%** |

Only two test predictions changed in each run. On 045 the inspector now covers 1,465 / 1,424 true pixels with 1,661 / 1,720 highlighted. On 067 the correct area rose from 4,271 to 4,530 of 4,957 pixels, and the total predicted area fell from 5,400 to 4,989. The same three damaged bags remain completely missed. Mean Dice per damaged bag reached 77.387 / 76.712%. Logical and healthy predictions were unchanged.

## How strong is the result?

Both runs meet all 15 pooled targets on this development benchmark. The result depends on the amplitude cutoff. The sampling grid, filtering and shape rules are manual choices. We examined test failures during development. A successful retrospective comparison cannot establish automatic neural reasoning or generalization to an unseen product.

A separate calculation sums the stored pixel counts, including healthy false positives. It repeats each target check after removing one contributing photo at a time, keeping predictions fixed. For structural Dice, 3 / 7 individual removals cause screw bags to fall short, and 23 / 17 cause pushpins to fall short. All other targets survive every single removal. This is a sensitivity check on existing predictions, with no retraining.

## Reproduction

The archived evaluation reuses the previous counts for the other four products. The check compares all alternatives, while the live runner compares final prediction size and overlap. Set BAG to the extracted screw bag root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7
do
  python -B -m normal_parts.shared_stripe_check "$BAG" "$seed" --verify
  python -B -m normal_parts.shared_stripe_live "$BAG" "$seed"
done
python -B -m normal_parts.shared_stripe_report
python -B -m normal_parts.shared_stripe_audit
python -B -m unittest tests.test_shared_stripe
```
