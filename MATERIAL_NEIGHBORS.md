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
