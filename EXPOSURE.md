# Does brightness change which components look compatible?

The [landmark matching study](LANDMARK_CONTRAST.md) recovered some missed connector defects while adding false alarms. We tested one possible cause. A network can learn to match the brightness of a part with the brightness of the background, even when that tells us little about which part belongs there.

## A controlled lighting change

We detected landmarks on each original photograph and reused the same coordinates for every brightness level. We multiplied pixel intensities by 0.95 or 1.05, rounding and clipping to the 8-bit range. We kept each model's thresholds and selected landmarks fixed across those three views. This isolates the matcher. It does not measure how the landmark detector itself reacts to lighting.

On 119 clean connector photographs, darkening by 5% raised the original matcher's alarms from 7 to 19 at seed 42 and from 5 to 22 at seed 7. Brightening reduced them to 3 and 2. Brightness can therefore cause errors. This test cannot establish why any particular unaltered image triggered an alarm.

We trained the [network](normal_parts/landmark_contrast.py) with three versions of each normal training photograph at 90%, 100% and 110% brightness. On every presentation we independently sampled one version for the part and one for the surrounding color histogram. The correct pairing still came from the same photograph. We standardized features using all three training versions. Normal validation images at their original brightness determined the active positions and cutoffs using the previous permutation check.

Both connector positions remained active at both seeds. The new matcher flagged 0 / 2 original, 1 / 4 darkened and 1 / 4 brightened clean connector images. The set of flagged positions changed under either lighting adjustment on 1 / 5 images, down from 22 / 24.

## Which change helped?

We repeated the connector experiment with five additional matcher seeds (13, 29, 71, 101 and 137) for each of the two landmark fits. All four training conditions used matched initializations and batch order. The normalization control estimated feature statistics from the three versions but trained only on original photographs. The shared condition used the same gain for both views. The independent condition sampled the gains separately.

Each entry averages ten fits on the same images. Clean alarms count images out of 119 for the matcher alone. Logical misses and mean Dice use the 108 unaltered logical images after filling only empty predictions from the [prior selector](RAY_CONTEXT.md).

| Training | Original clean alarms | Darkened | Brightened | Logical misses | Mean logical Dice |
|---|---:|---:|---:|---:|---:|
| Original | 4.4 | 13.7 | 4.5 | 72.5 | 13.01% |
| Normalization only | 3.9 | 9.4 | 4.1 | 71.3 | 13.25% |
| Shared gain | 1.2 | 2.5 | 0.7 | 69.9 | 13.80% |
| Independent gains | 1.1 | 0.9 | 1.0 | 69.6 | 14.01% |

Independent gains reduced darkened alarms relative to original training in all ten comparisons. The advantage over shared gains was smaller, and shared gains had fewer alarms on brightened images. The original and independent conditions each selected 1.8 positions on average. Counting both positions even when validation rejected one gave 14.2 versus 0.9 darkened alarms. The improvement persists without changing which positions count. These are repeated fits on a development benchmark, not independent samples of new products.

## Real logical localization across five products

Pairs give seeds 42 / 7. The same procedure runs on each product. The matcher can add a square mask only when the earlier position or inventory check returned no pixels. Mean Dice includes all 561 logical defects. Misses have zero overlap with the annotation. Pooled Dice includes false positive pixels on 575 clean photographs. All photographs in this table have their original brightness.

| Added matcher | Mean logical Dice | Pooled logical Dice | Misses | Clean alarms |
|---|---:|---:|---:|---:|
| None | 20.18% / 18.95% | 18.03% / 16.96% | 329 / 342 | 18 / 23 |
| Original | 20.48% / 19.78% | 18.12% / 17.39% | 321 / 320 | 25 / 30 |
| Independent gains | 21.37% / 20.56% | 19.01% / 17.97% | 294 / 294 | 21 / 38 |
| Independent gains with shuffled partners | 20.18% / 18.95% | 18.03% / 16.96% | 329 / 342 | 18 / 23 |

Compared with the original matcher, independent gains recovered 22 / 21 additional bottle defects, 4 / 4 screw-bag defects and 1 / 1 connector defects. The number of misses stayed unchanged on pushpins and breakfast boxes. At seed 7 the combined system added four clean breakfast-box alarms and six clean screw-bag alarms, offsetting the reduction on connectors. The shuffled control selected no positions.

The main benefit was greater stability on connectors and more detections on bottles. The remaining 294 misses at each seed and coarse square masks leave this experimental branch well below the 80% logical Dice target. The full hybrid detector is unchanged. The next limitation to investigate is why a position can pass normal pairing checks while adding false alarms with little useful pixel overlap, especially on screw bags.

## Reproduction

The [five-product archive](normal_parts_exposure_results.json) records validation evidence, flagged positions at all three brightness levels and original mask counts. The replay verifies original per-image pixel counts against the previous study. The [connector archive](normal_parts_exposure_repeat_results.json) records the additional fits. Run from the repository root in the vision environment with the datasets unpacked.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
repeat=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.exposure_check "$seed" "${roots[@]}" > "$out/$seed.json"
    python -m normal_parts.exposure_check "$seed" "${roots[4]}" --repeat > "$repeat/$seed.json"
done
python -m normal_parts.exposure_results "$out" | cmp - normal_parts_exposure_results.json
python -m normal_parts.exposure_repeat "$repeat" | cmp - normal_parts_exposure_repeat_results.json
python -m normal_parts.exposure_results
python -m normal_parts.exposure_repeat
python -m unittest tests.test_exposure tests.test_landmark_contrast tests.test_ray_context tests.test_ray_inventory
```
