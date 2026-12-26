# Learning a package outline from normal images

On a photograph with a tear along the bottom of a bag, the earlier detector missed all 5,008 damaged pixels. A statistical estimate of the intact outline found 3,933 of those pixels before adding a wider margin around the tear.

## When does an outline help?

We estimate background brightness from image borders, then look for a consistent foreground. We require average foreground coverage between 10% and 95% of the image. Pixels with average occupancy above 95% must occupy over 90% of the average foreground area. These are engineering choices. The estimate uses a sample of normal training images without product names, coordinates or annotations.

| Product | Average foreground | Stable fraction |
|---|---:|---:|
| Juice bottle | 33.20% | 68.06% |
| Breakfast box | 0.06% | 0% |
| Screw bag | 67.25% | 95.25% |
| Pushpins | 9.51% | 0.98% |
| Splicing connectors | 0.15% | 0% |

Only the screw bags passed. The [statistical model](normal_parts/outline_distance.py) learns four common ways the outline varies. It fits those variations to each photograph while downweighting large local deviations. The [neural model](normal_parts/masked_outline.py) learns to predict the same four coefficients while we hide random sections of the training observations. Both methods estimate how far a patch of background extends into the expected foreground. The [depth check](normal_parts/local_depth.py) requires raw and locally normalized measurements to flag overlapping areas.

A gap can also be a normal shadow. We preserve a previous prediction if the color peak exceeds the existing threshold or if the nonempty composition alarm has the same area as the previous prediction. Equal areas do not guarantee identical masks. The selected gap mask uses a nine-pixel-wide elliptical dilation kernel to cover some of the rough edges.

## Results on screw bags

Each pair shows seeds 42 / 7. These are retrospective comparisons using saved stage predictions. All methods use the same test images. The enlargement check runs before the outline check.

| Method | Structural Dice | Mean per damaged image | Complete misses | Clean alarms |
|---|---:|---:|---:|---:|
| Previous shared approach | 37.36 / 46.11% | 24.97 / 25.86% | 51 / 47 | 5 / 6 |
| Enlarged parts | 50.14 / 51.64% | 29.80 / 28.59% | 47 / 45 | 6 / 6 |
| Enlarged parts and neural outline | 58.67 / 59.44% | 39.04 / 37.55% | 38 / 36 | 6 / 6 |
| Enlarged parts and statistical outline | 59.09 / 60.59% | 39.16 / 38.89% | 38 / 35 | 6 / 6 |

The statistical estimate performed better on both runs. We kept it in [ShapeInspector](normal_parts/outline_inspector.py). The enlargement step uses a neural network and the projected component shape when their combined mask is larger than the previous warning. [Training a second network](MAGNIFIED_PARTS.md) did not eliminate the extra false alarm.

Across five products the shared approach reached 75.42 / 74.48% pooled structural Dice and 44.86 / 43.71% mean Dice per damaged photograph. Logical Dice reached 91.29 / 91.22% and combined Dice reached 89.94 / 89.70%. The first run lost about 0.02 percentage points of logical Dice because of the additional clean alarm. We still missed 154 / 161 of 432 damaged photographs. The [five-product table](FIVE_PRODUCT_PROGRESS.md) reports results separately for each category.

## Reproduce

The [outline archive](normal_parts_masked_outline_results.json.xz) includes eligibility for all five products. The report uses `protect_stat_grow9` with `larger_extended` for the selected comparison. Omit the policy argument to isolate the outline experiment.

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.masked_outline_check "$out" "$seed" "${roots[@]}"
done
python -m normal_parts.masked_outline_results "$out" | cmp - <(xz -dc normal_parts_masked_outline_results.json.xz)
python -m normal_parts.masked_outline_results --policy larger_extended
python -m unittest tests.test_masked_outline tests.test_magnified_parts
```

Use `ShapeInspector.learn(train, val, seed).predict(image)` for the integrated method. The images must use the same preprocessing as the training examples.

## Integrated screw-bag check

Fresh ShapeInspector fits matched the expected route and all three pixel counts on 341 photographs for each seed. This checks counts, not pixel-for-pixel identity. Verify with `python -m normal_parts.masked_outline_results --policy larger_extended --live normal_parts_shape_live.json.xz`. To regenerate each raw record, use the temporary directory above and run `python -m normal_parts.repeated_inspector_check "$seed" .artifacts/cross/screw_bag "$out" --shape` for seeds 42 and 7. The archive maps seed strings to a dictionary containing the corresponding record under `screw_bag`.
