# Learning to recognize unusually large parts

One screw bag contains an oversized washer covering 7,656 defective pixels. Earlier predictions touched 250 or 105 of them. A network trained on artificial enlargements covered all 7,656 in both runs. Its masks still included 2,328 or 2,920 extra pixels.

The [experiment](normal_parts/magnified_parts.py) reuses the shared mobile inventory. It takes aligned crops of repeated components, then uses their learned inventory measurements to form two groups by sign. Each group yields a median appearance. The [scale transfer network](normal_parts/scale_transfer.py) practices finding enlarged copies pasted into normal photographs with random rotation, contrast, blur and location. The [shape check](normal_parts/scale_match.py) compares network proposals with the group appearances at several scales.

The comparison uses normal images for fitting and threshold calibration. We selected this experiment after examining errors on the benchmark. Only screw bags took the mobile route in the five-product evaluation. The other four products retain the [previous predictions](ISLAND_DETAIL.md).

## Screw-bag comparison

Each pair shows seeds 42 / 7. Structural Dice pools pixel counts. The mean gives each damaged image equal weight.

| Policy | Structural Dice | Mean structural Dice | Complete misses | Clean alarms |
|---|---:|---:|---:|---:|
| Previous | 37.36 / 46.11% | 24.97 / 25.86% | 51 / 47 | 5 / 6 |
| Network area | 43.56 / 45.74% | 26.72 / 25.72% | 49 / 48 | 12 / 7 |
| Require agreement above both normal maxima | 49.93 / 48.36% | 29.37 / 27.68% | 47 / 45 | 6 / 6 |
| Include the matching projected shape | 50.14 / 50.07% | 29.80 / 28.37% | 47 / 45 | 6 / 6 |
| Keep the larger of that mask and the previous warning | 50.14 / 51.64% | 29.80 / 28.59% | 47 / 45 | 6 / 6 |

The final comparison protects some existing detections but still adds a false alarm at seed 42. Logical Dice changes from 96.58 / 96.30% to 96.54 / 96.30%. This motivates checking independent network agreement before adopting the new proposals.

## Reproduce the comparison

The [archive](normal_parts_magnified_parts_results.json.xz) contains all 341 photographs at each seed, including empty predictions. The report replaces entire predictions using the stored areas and cutoff decisions. The policy with the larger projected warning is called `larger_extended`.

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.magnified_parts_check .artifacts/cross/screw_bag "$seed" "$out"
done
python -m normal_parts.magnified_parts_results "$out" | cmp - <(xz -dc normal_parts_magnified_parts_results.json.xz)
python -m normal_parts.magnified_parts_results
python -m unittest tests.test_magnified_parts tests.test_scale_match tests.test_scale_transfer
```

## Does independent confirmation help?

We trained a second segmentation network with seed plus one, using the same discovered components and a new sequence of synthetic edits. We required intersection over union above 50% between an independent connected prediction and the first shape-checked mask. With the larger projected mask policy, screw-bag structural Dice fell from 50.14 / 51.64% to 46.22 / 50.64%. Complete misses rose from 47 / 45 to 49 / 46. Clean alarms stayed at 6 / 6. The [combined detector](MASKED_OUTLINE.md) therefore keeps the first network and shape comparison.

The [paired archive](normal_parts_magnified_pair_results.json.xz) also contains the original controls. The verifier checks those counts against the first experiment before reporting the paired results.

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.magnified_parts_check .artifacts/cross/screw_bag "$seed" "$out" --paired
done
python -m normal_parts.magnified_parts_results "$out" --paired | cmp - <(xz -dc normal_parts_magnified_pair_results.json.xz)
python -m normal_parts.magnified_parts_results normal_parts_magnified_pair_results.json.xz --paired
```
