# When one normal reference hides a defect

Normal examples can differ widely in color. A detector that averages all the images can treat a damaged area as ordinary because the same color occurs on another product variant. We tested whether learning separate normal references improves pixel localization.

## What qualifies for a separate reference?

We group normal training images by color histogram. The number of groups comes from the separation of the data. A group can reflect camera variation or the arrangement of loose parts. We therefore check whether the groups have consistent differences at the same locations.

On a 64 by 64 grid, we compare the standard deviation of group averages with the mean standard deviation within groups, averaged over color channels. A group-specific model is eligible if the former exceeds the latter anywhere. The model also requires an alignable foreground. The test uses no product names or supplied coordinates.

| Product | Training images per group | Grid locations with stronger between-group variation |
|---|---|---:|
| Juice bottle | 112, 111, 112 | 490 |
| Breakfast box | 351 | 0 |
| Screw bag | 148, 212 | 0 |
| Pushpins | 372 | 0 |
| Splicing connectors | 120, 120, 120 | 0 |

Both seeds produced the same sizes up to group order. Only the bottle photos qualified. A single qualifying grid location would suffice, so the robustness of this selection rule on new products is still unknown.

## From normal photographs to a mask

1. Align the normal foregrounds and estimate a mean color and ordinary variation at each pixel within each group.
2. Train the existing PixelNet on synthetic color and brightness changes in normal crops. Its inputs describe local differences from the corresponding group's reference.
3. For each normal validation photograph, estimate which locations often produce high scores. Use the largest remaining connected response on these photographs as a cutoff.
4. For a new image, select the closest group by color histogram. Score connected areas by how strongly they exceed the local background and typical color variation. Project accepted regions back onto the original photograph.
5. Keep an existing warning if the new proposal is less than half its area. Otherwise prefer the new proposal when available. If both are empty, use the [color-confirmed patch check](PATCH_BALANCE.md).

This last rule compares area, not intersection. It can replace an earlier warning with one in a different location. We chose the ratio after comparing benchmark results. It is an engineered decision and the results are retrospective.

## Results across five products

Pairs are seeds 42 / 7. These are pooled pixel Dice percentages. Misses count structurally damaged images with zero overlap.

| Product | Logical Dice | Combined Dice | Structural Dice | Structural misses |
|---|---:|---:|---:|---:|
| Juice bottle | 85.42 / 86.72 | 82.27 / 83.54 | 57.62 / 59.84 | 38 / 41 |
| Breakfast box | 86.51 / 85.77 | 85.45 / 84.10 | 81.68 / 77.60 | 44 / 48 |
| Screw bag | 96.58 / 96.30 | 95.66 / 95.34 | 37.23 / 45.87 | 52 / 48 |
| Pushpins | 88.11 / 87.73 | 87.36 / 87.06 | 41.79 / 44.24 | 47 / 47 |
| Splicing connectors | 93.93 / 94.01 | 90.18 / 91.42 | 29.66 / 39.13 | 42 / 41 |
| All images | 91.30 / 91.21 | 89.10 / 89.05 | 66.96 / 67.72 | 223 / 225 |

The shared experiment now clears the logical and combined targets for each product, up from nine to ten of fifteen targets. All five structural targets remain open. Mean structural Dice per damaged image across the five products is only 30.58 / 30.70%. There were 22 / 20 false alarms among 575 good products. The stronger hybrid detector is a separate result.

## Why did bottle localization improve?

The controls below use identical photographs. The area threshold compares the proposal with the first detector's prediction, before any patch fallback. The last row of the first comparison uses the original patch fallback first.

| Juice bottle comparison | Logical Dice | Combined Dice | Structural Dice |
|---|---:|---:|---:|
| Previous shared model | 82.18 / 83.79 | 76.69 / 78.22 | 29.90 / 33.06 |
| Single reference, half-area rule | 82.59 / 81.92 | 77.17 / 76.70 | 33.56 / 36.72 |
| Grouped references, half-area rule | 85.42 / 86.72 | 82.27 / 83.54 | 57.62 / 59.84 |
| Grouped references, always prefer proposal | 79.46 / 79.67 | 77.22 / 77.46 | 59.77 / 63.21 |
| Grouped references, fill only remaining empty masks | 82.12 / 83.76 | 77.96 / 78.77 | 45.85 / 40.77 |

Grouping helped more than a single reference. Always taking a new proposal could highlight one visually unusual part of an incompatible combination and lose the other affected area. The half-area rule preserved more of the earlier logical explanations. Compared with the previous shared model it reduced the number of complete structural misses on bottles from 49 / 49 to 38 / 41 and added one false alarm at each seed.

| Minimum proposal area relative to earlier mask | Logical Dice | Combined Dice | Structural Dice |
|---|---:|---:|---:|
| One third | 83.02 / 86.10 | 80.39 / 83.26 | 59.31 / 61.45 |
| One half | 85.42 / 86.72 | 82.27 / 83.54 | 57.62 / 59.84 |
| Two thirds | 85.36 / 86.63 | 82.20 / 83.44 | 57.10 / 59.42 |
| Three quarters | 85.27 / 86.75 | 81.82 / 83.10 | 55.32 / 56.19 |
| Equal area | 82.99 / 84.44 | 79.56 / 80.29 | 53.09 / 50.19 |

## Reproduce the comparison

The [count archive](normal_parts_variant_residual_results.json.xz) includes each reference model, the normal-image grouping evidence and the pixel counts needed to replay the comparison. The table uses `grouped_0.500`. The ungrouped control is fitted only where the grouping stage found more than one group and registration provided a usable foreground.

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_variant_residual
python -m normal_parts.variant_residual_results
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
mkdir "$out/live"
python -m normal_parts.variant_support_check "$out" "${roots[@]}"
for seed in 42 7; do
    for root in "${roots[@]}"; do
        for mode in pooled grouped; do
            python -m normal_parts.variant_residual_check "$seed" "$root" "$out" "$mode"
        done
        python -m normal_parts.body_refit_check "$seed" "$root" --registered > "$out/live/$seed-${root##*/}.json"
    done
done
python -m normal_parts.variant_residual_results "$out" | cmp - <(xz -dc normal_parts_variant_residual_results.json.xz)
python -m normal_parts.variant_residual_results --live "$out/live"
```

## Integrated verification

The [fresh integrated counts](normal_parts_registered_live.json.xz) cover 1,568 photographs at each of seeds 42 and 7. All ten fits matched the replay for the selected route, spatial support count and activation status. Every photograph matched on ground-truth area, predicted area and overlap. Counts suffice to reproduce the scores but cannot establish pixel-for-pixel identity. This verification ends at the registered-reference stage, before the later orientation and inventory corrections.

```bash
python -m normal_parts.variant_residual_results --live normal_parts_registered_live.json.xz
```
