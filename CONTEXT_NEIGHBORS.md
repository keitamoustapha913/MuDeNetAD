# Can the surroundings distinguish damage from a mismatched component?

The [integrated inspector](PAIRED_NOVELTY.md) sometimes marks a whole relationship for a small defect. On bottle 027 the seed 42 model highlighted 22,836 pixels for 303 damaged pixels. We investigated whether the rest of the product could tell us when to shrink a warning.

We refit the landmark detector and paired neural encoders on normal photographs. For each linked landmark we ranked normal photographs by the similarity of their encoded surroundings to the observed surroundings. We aligned patch examples from the closest and most distant quarters independently. The distant quarter supplies a comparison for an intact component that might belong on another product variant. No fruit name or component coordinates enter the model.

We tested two separate decisions. The first fills only an empty prediction. The second replaces a larger existing warning with the new outline. We compared with the integrated per-image counts on the two products that selected context prediction. Each pair below gives seed 42 / seed 7. We used the half-threshold outlines.

| Product and decision | Logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|
| Bottle before | 85.42 / 86.72 | 63.17 / 65.62 | 82.91 / 84.16 |
| Fill empty with closest examples | 85.42 / 86.72 | 63.19 / 65.72 | 82.91 / 84.17 |
| Shrink using closest examples | 42.70 / 46.30 | 54.04 / 55.37 | 45.21 / 48.09 |
| Shrink only with normal surroundings and remaining patch | 82.44 / 83.97 | 63.18 / 66.23 | 80.29 / 81.84 |
| Connector before | 93.93 / 94.01 | 66.94 / 71.69 | 92.47 / 92.82 |
| Fill empty with closest examples | 93.93 / 94.00 | 66.94 / 71.64 | 92.47 / 92.81 |
| Shrink using closest examples | 80.94 / 77.93 | 64.35 / 70.20 | 80.03 / 77.57 |
| Shrink only with normal surroundings and remaining patch | 91.39 / 92.19 | 66.29 / 70.25 | 90.03 / 91.01 |

The stricter check requires the landmark positions and surrounding color histogram to be within the nearest-example distance seen on normal validation images. Outside the proposed damage, mean patch error must also stay within the maximum normal validation mean. These checks protected many existing logical alarms. They still weakened logical localization on both products.

On bottle 027 the closest examples produced a 475-pixel mask covering 289 damaged pixels. Across the benchmark this same shrinking rule changed 71 and 68 logical bottle predictions. Filling empty predictions recovered one and two damaged bottles but added one connector false alarm at seed 7. We kept the preceding inspector unchanged.

## Reproduction

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
points=$(mktemp -d)
first=$(mktemp -d)
second=$(mktemp -d)
for seed in 42 7; do
    for root in "$HOME/Downloads/juice_bottle" .artifacts/five/splicing_connectors; do
        python -m normal_parts.context_neighbors_check "$root" "$seed" "$points" --points
        python -m normal_parts.context_neighbors_check "$root" "$seed" "$first" "$points"
        python -m normal_parts.context_neighbors_check "$root" "$seed" "$second" "$points" --rest
    done
done
python -m normal_parts.context_neighbors_results "$first" | cmp - <(xz -dc normal_parts_context_neighbors_results.json.xz)
python -m normal_parts.context_neighbors_results "$second" | cmp - <(xz -dc normal_parts_context_rest_results.json.xz)
python -m normal_parts.context_neighbors_results
python -m normal_parts.context_neighbors_results normal_parts_context_rest_results.json.xz
python -m unittest tests.test_context_neighbors
```

The table uses `before`, `fallback_expected_0.5`, `narrow_expected_0.5` and `narrow_rest_0.5`. Other comparisons include checks against distant examples and a size limit. These choices were informed by benchmark errors.
