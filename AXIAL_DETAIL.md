# Finding a bent or shortened extension

The repeated inventory network learned to count pushpins and recognize some missing fragments. It often overlooked thin metal tips. Their appearance changes with lighting, and the same tip can point in any direction.

## Learning from normal components

The landmark color network identifies likely component bodies. We estimate the principal axis of each elongated region, filter by the typical area and length, and sample both ends in a coordinate system aligned to the body. The typical body length is rescaled to 40 units. We compare brightness along the axis with nearby background and estimate how far a recurring narrow feature extends. The estimated endpoints were 40 and 41 in the two runs, with the body ending near column 12 in the aligned crop.

We train a small convolutional network on equal numbers of original and edited crops. We simulate a shortened feature by replacing a distal segment with nearby background. We simulate a bend by shifting that segment sideways by an increasing amount. The training mask covers the old and new locations. This is an approximation to bending and does not preserve length exactly.

At inference, we score both ends of each component, select the strongest response and map its prediction back to image coordinates. The selected rule requires the score to exceed every image peak on the normal validation split. We use pixels with a network logit above one. The new proposal can replace a surface warning. A count or divider alarm retains priority.

## Results on 310 pushpin photographs

Each pair lists seeds 42 / 7. The comparison uses the [integrated missing-fragment detector](PARTIAL_ERASURE.md) and independently fitted extension masks. A fresh fit of the extension model from the original photos reproduced the compressed evidence exactly for both seeds.

| Method | Structural Dice | Mean per damaged image | Complete misses out of 81 | False alarms out of 138 |
|---|---:|---:|---:|---:|
| Before extension check | 53.80 / 56.52 | 37.69 / 38.69 | 38 / 38 | 6 / 5 |
| Fill only empty predictions | 58.02 / 61.00 | 53.77 / 55.47 | 19 / 18 | 7 / 6 |
| Replace surface warnings, 90th percentile | 55.83 / 54.80 | 49.23 / 51.51 | 21 / 21 | 23 / 28 |
| Replace surface warnings, 98th percentile | 58.92 / 61.04 | 51.89 / 58.58 | 19 / 14 | 11 / 8 |
| Replace surface warnings, maximum | 61.37 / 61.00 | 54.56 / 55.47 | 17 / 18 | 7 / 6 |
| Require mirrored agreement, maximum | 59.75 / 60.40 | 52.23 / 57.48 | 20 / 14 | 6 / 9 |

The maximum rule without mirroring changed no logically defective photograph. Logical Dice was 88.13 / 87.73 and combined Dice was 87.79 / 87.38. Normal images contribute predicted pixels to both scores, so changes on good trays can affect logical Dice even when logical cases remain unchanged. Letting extension predictions override count and divider alarms changed 2 / 4 logical cases.

The model has no supplied product name or component coordinates. It assumes elongated foreground regions and a narrow, brighter axial feature. The design and thresholds were developed with feedback from these benchmark images. A new product with different geometry may require different assumptions.

## Reproduction

The selected entry in the [standard evidence](normal_parts_axial_detail_results.json.xz) report is `core_1.0_surface`. The [mirror experiment](normal_parts_axial_detail_mirror.json.xz) takes the lower of the two aligned response maps before scoring.

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_axial_detail
for mode in results mirror; do
    out=$(mktemp -d)
    flags=()
    if [ "$mode" = mirror ]; then flags+=(--mirror); fi
    for seed in 42 7; do
        python -m normal_parts.axial_detail_check "$seed" .artifacts/five/pushpins "$out" "${flags[@]}"
    done
    archive="normal_parts_axial_detail_${mode}.json.xz"
    python -m normal_parts.axial_detail_results "$out" | cmp - <(xz -dc "$archive")
    python -m normal_parts.axial_detail_results "$archive"
done
```
