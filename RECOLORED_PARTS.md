# Which object explains an overfilled compartment?

The repeated inventory detector sometimes highlighted a normal pin and a foreign object beside it. In a genuine counting error, both pins may be normal and both belong in the warning. We tested whether learning what one normal component looks like can separate those cases.

## Method

1. Use the existing landmark color network to generate foreground labels from good images. Recolor the foreground at random while preserving shading. Train a small convolutional network to recover the original foreground mask even when the colors change.
2. Collect connected regions from the network on normal views. Keep examples near the typical area. Align each region along its longest axis, resolve the half-turn ambiguity by matching a median appearance and build 36 rotated templates.
3. When exactly one learned region has an excess count and none are empty, find the best match to a normal part. Score foreground coverage minus normalized squared color error. Exclude its footprint and a small margin, then look for a second match.
4. If exactly one match is convincing, keep the largest connected region where the remaining warning and neural foreground agree. Preserve the previous warning if the result is empty or if another check changed the original count mask.

Calibration uses one region per normal validation photograph, cycling through learned regions. The mismatch allowance is 1.5 times the largest validation mismatch. We chose the multiplier after comparing benchmark results. All geometry is estimated from images, with hand-selected matching, cropping and filtering rules. The shared detector uses this step only on the repeated inventory route. Only pushpins took that route in the five-product evaluation.

## Results

Numbers are percentages at seeds 42 / 7. We refitted the counting and segmentation models from normal photographs and evaluated all 310 pushpin test images per seed. The new count masks matched the exploratory run on every recorded surplus. The comparison reuses registered detector results for unchanged fallback stages. It does not establish independent generalization.

| Prediction after matching | Logical Dice | Combined Dice | Structural Dice | Mean structural Dice per damaged image |
|---|---:|---:|---:|---:|
| Original | 88.11 / 87.73 | 87.36 / 87.06 | 41.79 / 44.24 | 26.43 / 28.02 |
| Remove normal match | 88.11 / 87.73 | 87.58 / 87.26 | 48.25 / 50.98 | 29.67 / 30.81 |
| Largest remaining region | 88.11 / 87.73 | 87.68 / 87.36 | 51.94 / 55.14 | 32.21 / 33.26 |
| Neural foreground intersection | 88.11 / 87.73 | 87.68 / 87.38 | 51.44 / 55.85 | 32.28 / 33.89 |
| Largest neural intersection | 88.11 / 87.73 | 87.69 / 87.38 | 51.79 / 55.54 | 32.56 / 33.75 |

The selected method changed 13 / 12 structural images, with no changes to good or logical cases. It still missed 47 of 81 damaged products in both runs. On example 052 at seed 42, marked area fell from 2,605 to 791 pixels. Overlap also fell from 886 to 770 of 1,053 defective pixels. Removing excess pixels explains the improvement. The final neural intersection did not consistently outperform the largest remaining region. All four alternatives use the network to learn the template.

| Mismatch multiplier | Logical Dice | Structural Dice |
|---|---:|---:|
| 1 | 88.06 / 87.73 | 50.27 / 56.76 |
| 1.25 | 88.10 / 87.73 | 51.13 / 55.54 |
| 1.5 | 88.11 / 87.73 | 51.79 / 55.54 |
| 2 | 88.11 / 87.73 | 51.79 / 54.31 |

## Reproduce

The [count archive](normal_parts_recolored_parts_results.json.xz) includes original and revised masks as pixel counts, calibration scores and alternative region counts. Use `part_1.5` for the selected method. The full pipeline entry point is `SurplusFallback.learn(train, val, seed).predict(image)`.

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_recolored_parts
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.recolored_parts_check "$seed" .artifacts/five/pushpins "$out"
done
python -m normal_parts.recolored_parts_results "$out" | cmp - <(xz -dc normal_parts_recolored_parts_results.json.xz)
python -m normal_parts.recolored_parts_results
```
