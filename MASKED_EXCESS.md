# Which pixels explain an unexpected count?

The [masked inventory network](MASKED_INVENTORY.md) predicts an entire distribution but its initial pixel score only asks how rare one observed appearance is. A rare type could occur exactly as often as expected. Also, only pixels exceeding the largest normal validation score were highlighted. That can discard most of a defect's outline.

We [compare five rules](masked_excess.py) on the same weights and appearances.

- **Context** uses the original negative log probability for each observed type.
- **Grown context** keeps the original alarm and extends it over connected pixels above the 95th percentile of all smoothed healthy validation cells.
- **Excess** computes the positive part of the logarithm of observed frequency divided by predicted frequency for each patch type in its region. A type expected at 1% but present at 20% supplies stronger evidence than one expected and observed at 1%.
- **Grown excess** applies the same two thresholds to the excess score.
- **Region** assigns every patch in the region the KL divergence from the observed distribution to the expected one. This includes negative contributions from underrepresented types when they are present. An entirely absent type contributes zero directly.

We smooth each grid over three by three patches. The high threshold is the largest healthy validation cell for that method. Growth occurs on the resized image with eight-connected neighborhoods. Both thresholds are engineered choices.

## Five-product results

Pairs give seeds 42 and 7. These standalone comparisons use all 993 defective photos and 575 healthy ones.

| Rule | Combined Dice (%) | Mean Dice per defective photo (%) | Defects touched | Healthy alarms |
|---|---:|---:|---:|---:|
| Context | 14.14 / 16.56 | 5.39 / 4.71 | 148 / 115 | 3 / 14 |
| Grown context | 23.63 / 23.74 | 6.62 / 5.68 | 154 / 127 | 3 / 14 |
| Excess | 16.88 / 17.78 | 6.09 / 5.09 | 156 / 127 | 13 / 13 |
| Grown excess | 24.76 / 26.30 | 7.19 / 6.44 | 172 / 143 | 13 / 13 |
| Region | 25.70 / 24.80 | 7.80 / 6.80 | 221 / 179 | 20 / 34 |

Excess moved the strongest response inside a defect on 298 / 282 photographs, up from 263 / 238. Growing excess improved pooled logical Dice to 26.85 / 28.44% and structural Dice to 10.45 / 7.65%. Growing the original context score alone reduced mean structural Dice from 4.40 / 3.07% to 4.26 / 2.79% even as pooled scores rose. Large regions can hide worsening individual outlines.

The [audit](masked_excess_audit.py) reproduces the previous context totals, checks annotation totals and rejects decreases in overlap, area or hits under growth. Healthy alarm counts and the location score's peak hit count must stay fixed. The [saved aggregates](masked_excess_results.txt) cannot establish per-pixel containment on their own. The implementation and synthetic test cover the connectivity rule.

## Reproduction

Use the [ordered product roots](LIVE_INVENTORY.md).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7
do
    python -B -m masked_excess "$seed" "${roots[@]}"
done | cmp - masked_excess_results.txt
python -B -m masked_excess_audit masked_excess_results.txt
python -B -m unittest tests.test_masked_excess tests.test_masked_inventory
```
