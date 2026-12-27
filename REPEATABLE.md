# Finding material boundaries by comparing normal views

Breakfast boxes accounted for 3.67 and 3.94 million incorrect logical pixels in the [previous standalone runs](MODE_ISLANDS.md). The detector often missed substitutions when the compartment was still full.

## How the network discovers a boundary

We reuse a search for large areas where strong colors repeatedly appear. Only breakfast boxes supplied at least two such regions across the five collections. The search identified one area for fresh fruit and another for dry food. It did not supply the network with ingredient names, boundary coordinates or a required split direction.

We sample two normal photos at the same randomly chosen position inside a region. A small neural network sees color and local texture measurements at two scales. Its two outputs should agree across photos. A penalty for always giving the same answer encourages the network to find a difference that repeats at particular locations. We test this on held-out normal photos. If agreement after subtracting the mean response exceeds 0.5 and both groups are large enough, the average network output across training photos divides the region into two parts.

| Region | Agreement score, seed 42 | Agreement score, seed 7 | Decision |
|---|---:|---:|---|
| Fresh fruit | 0.248 | 0.251 | Keep together |
| Dry food | 0.778 | 0.816 | Split into two |

For each region, we learn how the average and spread of its patch measurements vary together. We use regularized Mahalanobis distance to compare a test photo with those normal measurements. The reference threshold is the largest distance among normal validation photos. If a region crosses the threshold, its mask replaces the earlier prediction. Otherwise the earlier decision remains available.

## Comparing the regions

| Breakfast-box logical Dice | Seed 42 | Seed 7 |
|---|---:|---:|
| Previous standalone inspector | 43.10% | 39.05% |
| Original two regions | 62.36% | 60.78% |
| Learned subdivisions | 68.98% | 68.11% |
| Measure the interior of each subdivision | 72.03% | 70.45% |
| Require agreement between full and interior measurements | 72.29% | 70.65% |

The interior includes locations whose distance from the region boundary exceeds 30% of the maximum distance inside that region. We score these patches and highlight the full region if they indicate an anomaly. Requiring agreement gave marginally higher pooled logical Dice, but missed 21 and 22 logical defects compared with 17 for the interior alone. The inspector uses the interior alone to retain more individual detections.

Both starts reduced logical misses on boxes from 51 to 17. Mean logical Dice per defective box rose from 25.21% to 58.63% and from 23.30% to 58.96%. Both missed 55 of 90 physical defects completely, compared with 89 and 84 previously. The second fit reproduced the original two-region and learned-subdivision overlap counts on all 275 box photos at both starts.

## Five-product standalone replay

| Seed | Logical Dice | Structural Dice | Combined Dice | Logical misses | Physical misses | Good-photo alarms |
|---|---:|---:|---:|---:|---:|---:|
| 42 before | 68.74% | 16.91% | 64.19% | 225 | 360 | 1 |
| 42 interior | 73.06% | 41.79% | 69.32% | 191 | 326 | 2 |
| 7 before | 69.70% | 13.38% | 63.93% | 232 | 362 | 3 |
| 7 interior | 74.66% | 37.89% | 70.13% | 198 | 333 | 4 |

The new stage ran on all five normal collections and changed predictions only on breakfast boxes. Earlier predictions were replayed. Each start added one good-photo alarm. Physical Dice per damaged photo averaged only 8.99% and 8.56% across five products. Highlighting an entire region is often unsuitable for small damage.

All eleven logical cases 003 through 013 still received no overlap in the first run. A mixture can lose an ingredient while keeping similar average color and texture. The threshold and region-selection rules were engineered, and test feedback informed development. This experiment is separate from the hybrid benchmark.

## Reproduction

The first command reads the committed counts. The loop refits the new stage for both seeds and the final command regenerates the archive.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.repeatable_results
python -m unittest tests.test_repeatable
out=$(mktemp -d)
for root in .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{splicing_connectors,pushpins} ~/Downloads/juice_bottle
do
  python -m normal_parts.repeatable_check "$root" "$out"
done
python -m normal_parts.repeatable_results "$out"
```
