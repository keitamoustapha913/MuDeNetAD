# Which patch warnings survive a change of exposure?

[Patch compatibility](PATCH_COMPATIBILITY.md) found more small defects, but the network also flagged many clean pushpin photographs. The damaged pushpin photographs were brighter and had higher contrast on average than the training images. This observation motivated an experiment. It does not establish that exposure caused every false alarm.

For each color channel, the model learns the median image mean and median image standard deviation from normal training photographs. It runs the same patch network on the original image and on a copy adjusted to these statistics. For each pixel we take the smaller response. A large value means the warning survived both views. The test image contributes its own channel statistics only. All products use the same procedure.

The first detector keeps priority. A patch prediction can fill an empty mask and cannot change a nonempty one. This matters when an absent component has no damaged pixels for a local model to recognize.

## Controlled comparison

Pairs show seeds 42 / 7. A miss means zero intersection with a marked defect. The counts cover 432 structurally damaged images and 575 good images. Pooled scores combine the counts across products. These comparisons use the same 1,568 photographs at each seed.

| Prediction after an empty mask | Structural misses | Good images flagged | Mean structural Dice | Pooled structural Dice |
|---|---:|---:|---:|---:|
| None | 275 / 285 | 11 / 7 | 21.34 / 20.26 | 60.76 / 61.37 |
| Original image | 224 / 223 | 40 / 33 | 27.41 / 28.03 | 60.51 / 61.12 |
| Adjusted image | 232 / 238 | 30 / 25 | 27.18 / 26.60 | 61.19 / 61.87 |
| Both views, recalibrated | 227 / 224 | 25 / 25 | 27.63 / 28.30 | 61.98 / 62.84 |
| Both views, original cutoff | 234 / 233 | 21 / 19 | 27.09 / 27.36 | 61.89 / 62.87 |
| Both views, original cutoff and tighter boundary | 235 / 233 | 21 / 19 | 26.27 / 26.10 | 61.80 / 62.44 |

The cutoff is the 98th percentile of peak responses on normal validation images. In the last two rows the original cutoff applies to the minimum score. The wider mask grows from these peaks into adjoining positive responses after half the local background correction. The tighter mask requires the fully corrected response to exceed half the cutoff.

## Where the boundary matters

| Product | Structural Dice without patches | Original patches | Both views, original cutoff | Tighter boundary |
|---|---:|---:|---:|---:|
| Juice bottle | 27.00 / 29.90 | 30.38 / 33.41 | 29.90 / 33.06 | 29.31 / 32.22 |
| Breakfast box | 80.73 / 76.97 | 81.67 / 77.60 | 81.68 / 77.60 | 81.52 / 77.46 |
| Screw bag | 31.71 / 28.65 | 38.07 / 47.11 | 37.23 / 45.87 | 35.74 / 37.56 |
| Pushpins | 44.42 / 45.48 | 18.35 / 16.70 | 41.79 / 44.24 | 44.88 / 46.65 |
| Splicing connectors | 30.26 / 38.49 | 29.94 / 38.88 | 29.66 / 39.13 | 30.17 / 39.01 |

Pushpin clean warnings fell from 23 / 15 with the original patch model to 6 / 5 with the original cutoff applied to both views. The first detector alone flagged 1 / 0. Tighter boundaries helped pushpins and reduced coverage on screw bags. Choosing by product name would require prior knowledge of the product. The [next comparison](PATCH_CHOICE.md) tests whether simulated changes can guide that decision.

The original patch control reproduced all previous pixel counts at both seeds. The [archive](normal_parts_patch_balance_results.json.xz) stores counts, calibration limits and reference statistics. This is a retrospective experiment. A blind test is still needed.

## Reproduce the comparison

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_patch_balance tests.test_patch_compatibility
python -m normal_parts.patch_balance_results
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
for seed in 42 7; do
    for root in "${roots[@]}"; do
        python -m normal_parts.patch_balance_check "$seed" "$root" "$out"
    done
done
python -m normal_parts.patch_balance_results "$out" | cmp - <(xz -dc normal_parts_patch_balance_results.json.xz)
```
