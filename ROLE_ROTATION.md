# Does rotating a learned component restore its normal appearance?

The [variant-specific detector](VARIANT_RESIDUAL.md) missed several bottles with turned labels. A local patch can still contain familiar colors and texture after rotation. We tested whether learning the normal orientation of each discovered component could recover these defects.

## Learning without supplied component positions

The learned landmark detector finds repeated regions on normal products. We align their centers across photographs and estimate each region's extent from its appearance. For each region, a small convolutional network learns to recognize 16 angles from randomly rotated normal patches. One control supplies the whole square patch. A second masks its corners with a circular window so the network has fewer cues about the crop edges.

The third experiment uses the masked network to ask whether the patch looks upright. It also compares all 16 possible corrections with normal templates. A correction is accepted only when the network's evidence against upright orientation and the improvement in template similarity exceed the respective maxima on held-out normal photographs. If several components qualify, the strongest similarity improvement wins.

The prediction includes the expected footprint and its rotated copy. We only add it to an empty prediction. The wrapper requires a supported variant model and learned landmarks. Only juice bottles qualified in this experiment.

## Results on 330 bottle photographs

Pairs give seeds 42 / 7. The first three comparisons below use the original detector followed by an orientation check only when its prediction was empty.

| Method | Logical Dice | Combined Dice | Structural Dice | Structural misses |
|---|---:|---:|---:|---:|
| Before orientation check | 85.42 / 86.72 | 82.27 / 83.54 | 57.62 / 59.84 | 38 / 41 |
| Unmasked network alone | 85.42 / 86.72 | 82.59 / 83.85 | 60.46 / 62.77 | 36 / 39 |
| Masked network alone | 85.42 / 86.72 | 82.80 / 83.93 | 62.17 / 63.88 | 35 / 37 |
| Masked network and template improvement | 85.42 / 86.72 | 82.81 / 84.14 | 62.24 / 65.36 | 35 / 37 |

The final comparison changed only damaged bottles 086, 088 and 091 at both seeds, plus 092 at seed 7. It retained the same clean alarms (6 / 2) and logical predictions. Mean structural Dice per damaged bottle rose from 40.38 / 38.06 to 43.29 / 41.69. The number of changed images is small. Neither the size of the gain nor generalization is established on independent photographs.

Always overriding existing warnings with the template improvement rule cut logical Dice to 75.13 / 74.51. Sometimes a logical mismatch also produced a better match after rotation. A separate control requiring the corrected match to reach normal quality missed a rotated example at both seeds.

## Evidence and reproduction

Results are a replay of independently fitted orientation proposals against the earlier shared detector counts. The three archives contain the [plain network](normal_parts_role_rotation_plain.json.xz), [masked network](normal_parts_role_rotation_masked.json.xz) and [template search](normal_parts_role_rotation_results.json.xz). The selected search result is `improved_fallback`. The two network-only controls use `neural_fallback`. The live entry point is `RotationFallback.learn(train, val, seed).predict(image)`.

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_role_rotation
root="$HOME/Downloads/juice_bottle"
for mode in plain masked results; do
    flags=()
    if [ "$mode" != plain ]; then flags+=(--masked); fi
    if [ "$mode" = results ]; then flags+=(--search); fi
    out=$(mktemp -d)
    for seed in 42 7; do
        python -m normal_parts.role_rotation_check "$seed" "$root" "$out" "${flags[@]}"
    done
    archive="normal_parts_role_rotation_$mode.json.xz"
    python -m normal_parts.role_rotation_results "$out" | cmp - <(xz -dc "$archive")
    python -m normal_parts.role_rotation_results "$archive"
done
```
