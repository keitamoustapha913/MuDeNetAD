# Can simulated scratches recover small defects?

We trained a small convolutional network on 64 × 64 crops of good products. Two thirds of each batch received an irregular bright or dark line, with a second offset line to simulate the opposite edge. The network sees brightness, local contrast at two scales and statistics of normal photographs at the same location. Training targets come from the simulated strokes. The test annotations are used for scoring.

We compared two ways to decide whether to add a warning when the existing prediction is empty.

* **Peak** checks the strongest response before and after averaging over 3 × 3 and 7 × 7 neighborhoods. A response above the corresponding validation threshold starts a region that grows through connected positive responses.
* **Four turns** rotates all six input channels together by quarter turns and restores each response to the original coordinates. We find connected regions in the positive mean response. Each region receives the smallest of its four summed responses, so a region that disappears in one view is penalized. We calibrate on the highest score per normal validation image.

The baseline uses the registered detector and the separately fitted [orientation check](ROLE_ROTATION.md). Both experiments preserve all earlier nonempty warnings. The figures below pool the five categories, with seeds 42 / 7 in each cell. The mean gives equal weight to all 432 damaged images. The false alarm column counts good images with a warning out of 575.

| Method and validation percentile | Structural Dice | Mean per image | Complete misses | False alarms |
|---|---:|---:|---:|---:|
| Baseline | 67.95 / 68.82 | 31.21 / 31.49 | 220 / 221 | 22 / 20 |
| Peak 90 | 67.43 / 68.09 | 34.49 / 33.86 | 184 / 194 | 129 / 123 |
| Peak 98 | 67.86 / 68.36 | 33.29 / 32.53 | 202 / 212 | 50 / 71 |
| Peak maximum | 67.92 / 68.48 | 32.95 / 31.94 | 205 / 218 | 42 / 53 |
| Four turns 90 | 67.55 / 66.55 | 33.03 / 33.10 | 200 / 206 | 90 / 87 |
| Four turns 98 | 67.81 / 68.39 | 32.67 / 32.72 | 207 / 210 | 42 / 48 |
| Four turns maximum | 67.89 / 68.79 | 32.23 / 32.16 | 212 / 215 | 35 / 38 |

At the maximum threshold the four-turn check recovered overlap on 8 / 6 more damaged products and raised 13 / 18 new false alarms. Neither experiment improved pooled structural Dice across both runs. Both remain experimental. The [stable detail comparison](STABLE_DETAIL.md) examines a different use for local evidence, correcting an existing region-wide alarm.

## Reproduction

The [peak archive](normal_parts_fine_surface_results.json.xz) and [four-turn archive](normal_parts_turn_surface_results.json.xz) retain overlap and prediction counts for nonempty proposals and truth counts for every photograph.

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_fine_surface
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for mode in fine turn; do
    out=$(mktemp -d)
    flags=()
    if [ "$mode" = turn ]; then flags+=(--turns); fi
    for seed in 42 7; do
        for root in "${roots[@]}"; do
            python -m normal_parts.fine_surface_check "$seed" "$root" "$out" "${flags[@]}"
        done
    done
    archive="normal_parts_${mode}_surface_results.json.xz"
    python -m normal_parts.fine_surface_results "$out" "${flags[@]}" | cmp - <(xz -dc "$archive")
    python -m normal_parts.fine_surface_results "$archive" "${flags[@]}"
done
```
