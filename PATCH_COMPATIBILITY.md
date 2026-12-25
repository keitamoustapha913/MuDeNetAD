# Checking small defects when the first prediction is empty

A material can look normal in isolation and still be unusual for its surroundings. The [shared detector](MATERIAL_EXCHANGE.md) often returned no pixels for a damaged product. This experiment runs a second check only on those empty predictions. It cannot repair an existing mask that covers the wrong area or an entire compartment.

## What the network sees

We measure brightness, color differences and texture in 9- and 25-pixel neighborhoods on a grid with four pixels between centers. We estimate the average and variation of each measurement at every location in good training images. The network receives these statistics alongside the measurements from the current patch.

For positive examples of damage we pair a patch with another location or replace a random subset of its measurements with those from a different patch. Unmodified pairs supply the normal examples. Some simulated changes are harmless, which makes the training labels imperfect.

In a first test, several good breakfast boxes produced a warning near the same edge. In the revised fit, a normal patch can be paired with a context up to three grid cells away along each axis. The procedure applies to every product. It uses no product names or supplied coordinates.

We tested a global score and a local correction. The local correction discounts locations where high scores recur in separate normal training images. Both versions use the distribution of maximum scores on clean validation photographs to decide when to raise an alarm. The comparisons include the 90th percentile, 98th percentile and maximum. Training used no defective examples. Test failures influenced the design and comparison, so the benchmark remains retrospective.

## Results across five products

Pairs show seeds 42 / 7. These are counts of damaged images with **no overlap** out of 432, and good images with any warning out of 575. Mean Dice gives every damaged image equal weight. Pooled Dice combines pixel counts across the five products.

| Method | Structural misses | Good images flagged | Mean structural Dice | Pooled structural Dice |
|---|---:|---:|---:|---:|
| Shared detector with inventory check | 275 / 285 | 11 / 7 | 21.34 / 20.26 | 60.76 / 61.37 |
| Fixed context, local 98th percentile | 235 / 239 | 57 / 37 | 25.60 / 25.76 | 58.09 / 59.63 |
| Shifted context, local 98th percentile | 224 / 223 | 40 / 33 | 27.41 / 28.03 | 60.51 / 61.12 |
| Shifted context, local maximum | 240 / 235 | 19 / 27 | 25.59 / 26.64 | 60.97 / 61.08 |

The shifted-context model at the local 98th percentile found overlapping pixels on 51 / 62 additional damaged products. It raised 29 / 26 additional warnings on good products. Pooled logical Dice fell from 90.81 / 90.78 to 90.73 / 90.70, and combined Dice fell from 88.17 / 88.14 to 88.00 / 87.93. All five logical targets and four combined targets still pass. No individual product meets the structural target.

| Product | Previous structural Dice | Shifted structural Dice | Previous misses | Shifted misses | Additional good images flagged |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 27.00 / 29.90 | 30.38 / 33.41 | 62 / 65 | 48 / 47 | 1 / 1 |
| Breakfast box | 80.73 / 76.97 | 81.67 / 77.60 | 64 / 62 | 44 / 48 | 3 / 4 |
| Screw bag | 31.71 / 28.65 | 38.07 / 47.11 | 56 / 64 | 51 / 45 | 0 / 2 |
| Pushpins | 44.42 / 45.48 | 18.35 / 16.70 | 50 / 49 | 41 / 43 | 22 / 15 |
| Splicing connectors | 30.26 / 38.49 | 29.94 / 38.88 | 43 / 45 | 40 / 40 | 3 / 4 |

Pushpins account for most additional clean alarms in both runs. The new predictions often cover far more pixels than the small damage annotations. Tightening the cutoff globally also discards useful discoveries. The patch model remains an opt-in experiment. The next question is whether variation within repeated components can be learned well enough to suppress these alarms without losing the improvements on other products.

## Reproduction

The [fixed-location archive](normal_parts_patch_compatibility_fixed.json.xz) and [shifted-context archive](normal_parts_patch_compatibility_results.json.xz) store annotation, intersection and prediction counts. Replay combines them with the earlier results using the same empty-mask rule for all splits. No image identifiers or ground-truth labels enter the decision. The live wrapper is available as `PatchFallback.learn(train, val, seed).predict(image)`. The comparison here uses separately fitted parts and checks pixel counts.

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_patch_compatibility tests.test_material_guard
python -m normal_parts.patch_compatibility_results normal_parts_patch_compatibility_fixed.json.xz
python -m normal_parts.patch_compatibility_results

roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for variant in fixed results; do
    out=$(mktemp -d)
    flags=()
    if [ "$variant" = results ]; then flags=(--jitter); fi
    for seed in 42 7; do
        for root in "${roots[@]}"; do
            python -m normal_parts.patch_compatibility_check "$seed" "$root" "$out" "${flags[@]}"
        done
    done
    python -m normal_parts.patch_compatibility_results "$out" | cmp - <(xz -dc "normal_parts_patch_compatibility_$variant.json.xz")
done
```
