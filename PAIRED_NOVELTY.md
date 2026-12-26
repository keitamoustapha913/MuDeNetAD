# Does an unfamiliar component explain a relationship alarm?

The shared detector can flag a whole relationship when a small area is damaged. On juice bottle 027 at seed 42 the relationship alarm covered all 303 annotated pixels but marked 22,836 pixels in total. Can we tell when the smaller warning is more appropriate?

We refit the shared composition detector on normal photographs for both products that selected context prediction. For every landmark with a learned relationship, we compared its patch to normal patches at the corresponding landmark. We removed median color shifts, ranked matches using clipped errors and took the median error of the five closest examples at each pixel. A patch must exceed the strongest smoothed error on normal validation images to raise a warning.

We compared any unusual linked patch with just those whose neural encoders also reported a relationship conflict. We tested keeping the high-error pixels and extending support to half the threshold. Results reuse earlier predictions from the [texture inspector](INVENTORY_TEXTURE.md). The material update affects neither of these products.

| Product and strategy | Logical Dice | Structural Dice | Mean structural Dice per image | Structural misses | Good images flagged |
|---|---:|---:|---:|---:|---:|
| Bottle before | 85.42 / 86.72 | 62.26 / 65.40 | 43.85 / 43.19 | 33 / 34 | 6 / 2 |
| Bottle, narrow existing conflicts | 76.14 / 75.18 | 63.12 / 66.39 | 44.07 / 43.43 | 33 / 34 | 6 / 2 |
| Bottle, fill empty predictions | 85.42 / 86.70 | 62.41 / 65.95 | 48.77 / 51.13 | 25 / 20 | 6 / 4 |
| Connector before | 93.93 / 94.01 | 66.94 / 71.69 | 45.01 / 45.88 | 26 / 29 | 4 / 3 |
| Connector, narrow existing conflicts | 88.53 / 88.00 | 65.16 / 68.78 | 44.30 / 44.89 | 26 / 29 | 4 / 3 |
| Connector, fill empty predictions | 93.90 / 93.97 | 66.42 / 71.26 | 45.01 / 45.88 | 26 / 29 | 8 / 5 |

Values are percentages or counts at seeds 42 / 7. The two comparisons use `narrow_conflict_0.5` and `fallback_any_0.5`. Narrowing warnings dropped bottle logical Dice below target. Filling empty predictions helped on bottles but added connector false alarms and recovered no missed connectors. Neither policy was adopted. The next question is whether spatially aligning normal patches more precisely can reduce false alerts caused by ordinary changes in position.

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=$(mktemp -d)
for seed in 42 7; do
    for root in "$HOME/Downloads/juice_bottle" .artifacts/five/splicing_connectors; do
        python -m normal_parts.paired_novelty_check "$root" "$seed" "$out"
    done
done
python -m normal_parts.paired_novelty_results "$out" | cmp - <(xz -dc normal_parts_paired_novelty_results.json.xz)
python -m normal_parts.paired_novelty_results
python -m unittest tests.test_paired_novelty
```
