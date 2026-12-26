# Can nearby patches predict damaged material?

On normal photographs, a small neural network predicts the color and texture of an eight-pixel square from two surrounding rings and the usual appearance at that location. Both rings omit the central three-by-three cells. Near image boundaries they average only valid cells, since reflecting the image can accidentally copy the target back into the input.

We average prediction errors over three or seven cells and flag peaks stronger than any normal validation peak. Connected regions above a fraction of that threshold provide coarse outlines. We compared this with simply using the usual appearance at each location. We also tested local error normalization, modeling correlations between feature errors, and retaining only pixels whose standardized color error exceeds the 99.9th percentile on normal validation images.

## Breakfast-box comparison

These results use the three-cell average, quarter-threshold support and only previously empty masks. Each pair lists seeds 42 and 7. Earlier predictions come from the shape inspector.

| Method | Structural Dice | Mean per damaged image | Misses out of 90 |
|---|---:|---:|---:|
| Previous | 84.56 / 80.06% | 36.53 / 33.12% | 43 / 47 |
| Neural prediction | 84.49 / 80.01% | 37.45 / 34.06% | 41 / 45 |
| Neural with local normalization | 84.48 / 80.00% | 37.45 / 34.04% | 41 / 45 |
| Neural with joint errors | 84.16 / 79.82% | 37.36 / 33.96% | 41 / 45 |
| Spatial average with pixel filter | 84.60 / 80.10% | 37.51 / 34.10% | 42 / 46 |
| Neural with pixel filter | 84.61 / 80.11% | 38.24 / 34.84% | 41 / 45 |

The network found two previously missed tray-edge defects. On image 002, one coarse proposal covered 3,719 pixels for a defect of 1,217 pixels (seed 42, half-threshold support). The pixel filter reduced excess warnings. Logical Dice stayed at 86.51% and 85.77%, with two and five good boxes flagged. Most missed damage remains unresolved, including the unexpected biscuit in image 004. We used benchmark feedback to choose this comparison.

## Reproduce

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for mode in neighbors local joint pixel; do
    out=$(mktemp -d)
    flags=()
    if [[ $mode != neighbors ]]; then flags=("--$mode"); fi
    for seed in 42 7; do
        python -m normal_parts.material_neighbors_check .artifacts/cross/breakfast_box "$seed" "$out" "${flags[@]}"
    done
    archive="normal_parts_material_${mode}_results.json.xz"
    python -m normal_parts.material_neighbors_results "$out" | cmp - <(xz -dc "$archive")
    python -m normal_parts.material_neighbors_results "$archive"
done
python -m unittest tests.test_material_neighbors
```

Look for `fallback_predicted_3_0.25` and `fallback_normal_3_0.25` under `breakfast_box`.

## Applying the same check to every product

We kept the network, pixel filter and threshold settings unchanged and refit on each product's normal photographs. We added warnings only when the [texture inspector](INVENTORY_TEXTURE.md) was silent. The comparison uses stored counts for preceding stages. Each pair gives seeds 42 and 7.

| Product | Structural Dice before | Structural Dice after | Extra good products flagged | Misses recovered |
|---|---:|---:|---:|---:|
| Juice bottle | 62.26 / 65.40 | 62.26 / 65.40 | 0 / 0 | 0 / 0 |
| Breakfast box | 84.56 / 80.06 | 84.61 / 80.11 | 0 / 0 | 2 / 2 |
| Screw bag | 64.32 / 64.20 | 63.52 / 63.68 | 12 / 10 | 0 / 0 |
| Pushpins | 69.11 / 66.47 | 68.42 / 66.17 | 1 / 0 | 0 / 0 |
| Splicing connectors | 66.94 / 71.69 | 66.94 / 71.69 | 0 / 0 | 0 / 0 |

The model assumes a patch's location helps predict its color. The extra false alarms on freely moving components make this a poor general fallback. Across 575 good products the number flagged rose from 21 to 34 and from 17 to 27. The shared inspector therefore does not enable this check universally.

```bash
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
for seed in 42 7; do
    for root in "${roots[@]}"; do
        python -m normal_parts.material_neighbors_check "$root" "$seed" "$out" --pixel
    done
done
python -m normal_parts.material_neighbors_results --transfer "$out" | cmp - <(xz -dc normal_parts_neighbor_transfer_results.json.xz)
python -m normal_parts.material_neighbors_results --transfer normal_parts_neighbor_transfer_results.json.xz
```

## Accounting for rare normal appearances

We repeated the five-product check using the maximum patch errors from both training and validation. We also required at least one color channel outside the range observed at that position across the two normal splits. To reproduce, use the transfer commands with `--range` in place of `--pixel` and compare against `normal_parts_neighbor_range_results.json.xz`.

The number of extra good products flagged dropped to four and two, but only one of the two previously recovered tray defects remained. Neither universal method recovered a new damaged image outside the material route. We kept the original pixel filter only for the material route. This is a benchmark-informed choice. The route itself is selected from normal images, without a category argument.

The integrated entry point is `NeighborhoodInspector.learn(train, val, seed).predict(image)` in `normal_parts.neighborhood_inspector`. It keeps all existing predictions and checks local material only on empty masks. To compare the stored counts after the moving-inventory improvement, run `python -m normal_parts.material_neighbors_results normal_parts_material_pixel_results.json.xz --integrated` and inspect `fallback_predicted_3_0.25`.

## Integrated verification

The shared detector selected the material route after fresh training with each seed. The annotated, predicted and overlapping pixel counts matched the replay on all 275 breakfast-box photographs in each run. These checks do not prove pixel-for-pixel mask identity. Run `python -m normal_parts.material_neighbors_results normal_parts_material_pixel_results.json.xz --integrated --live normal_parts_neighbors_live.json.xz` to verify. Regenerate each raw record in an empty output directory using `python -m normal_parts.repeated_inspector_check "$seed" .artifacts/cross/breakfast_box "$out" --neighbors` for seeds 42 and 7. The compressed archive maps seed strings to dictionaries keyed by product name.
