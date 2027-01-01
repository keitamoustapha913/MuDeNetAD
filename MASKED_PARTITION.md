# Can normal photographs reveal useful regions without coordinates?

The [masked inventory experiment](MASKED_INVENTORY.md) used 16 square regions. A square can mix unrelated materials or divide one object. We tested whether a network could group positions by how they look and vary across good photographs.

## How we group positions

The [encoder](masked_partition.py) sees one patch position at a time. Its input is the sequence of six color and texture measurements at that position across the training collection. During training we randomly hide about a quarter of those views and reconstruct all views through 16 hidden values. We use 250 updates of 128 positions. The network receives neither coordinates nor product names.

We then encode the complete history of each position. We divide the positions at the median of the most variable hidden value and repeat within each half until every group contains 64 patches. This size and splitting rule are engineered. The resulting 16 groups remain fixed across photographs. A group can contain disconnected pieces. Its members need not be parts of the same physical object.

We compare with squares and a random permutation of positions divided into equal groups. The masked predictor, visual vocabulary, training budget for prediction and camera grid stay the same. We restore all scores to their original locations before smoothing. The question is whether changing the grouping improves the original conditional patch score.

## What the encoder discovered

Pairs give seeds 42 and 7. Neighbor agreement measures the fraction of horizontally or vertically adjacent grid cells in the same group. Random grouping reached 6.70% / 5.95% and squares give 90.32%. Spatial agreement alone cannot verify object identities.

| Product | Learned neighbor agreement | Combined Dice with squares | Combined Dice with learned groups |
|---|---:|---:|---:|
| Juice bottles | 55.44 / 52.27 | 13.31 / 9.30 | 9.46 / 9.91 |
| Breakfast boxes | 47.28 / 45.97 | 26.36 / 28.44 | 40.77 / 42.25 |
| Screw bags | 61.09 / 58.37 | 0.10 / 0.08 | 0.49 / 0.34 |
| Pushpins | 38.36 / 39.21 | 31.62 / 50.46 | 1.69 / 1.09 |
| Splicing connectors | 10.89 / 11.90 | 3.83 / 1.65 | 3.14 / 5.71 |

## Across all five products

| Grouping | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Peak inside damage or logical defect | Healthy alarms |
|---|---:|---:|---:|---:|---:|
| Squares | 14.99 / 17.82 | 5.66 / 4.03 | 14.14 / 16.56 | 263 / 238 | 3 / 14 |
| Learned | 15.61 / 16.81 | 3.22 / 2.77 | 14.44 / 15.50 | 275 / 265 | 7 / 7 |
| Random | 0.09 / 0.30 | 1.92 / 2.30 | 0.27 / 0.50 | 161 / 157 | 6 / 16 |

The neural grouping showed spatial structure on every collection and improved peak placement in aggregate. It did not consistently improve the final outlines. On pushpins it lost almost all of the pooled overlap. This suggests testing whether different positions in the same learned group need their own expectations. The approach remains a standalone experiment.

## Reproduction

Use the [ordered product roots](LIVE_INVENTORY.md). The [saved results](masked_partition_results.txt) prepend the grouping method and neighbor agreement to each [masked inventory record](MASKED_INVENTORY.md#reproduction). The [audit](masked_partition_audit.py) verifies coverage and compares all three groupings.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for mode in learned shuffled
do
    for seed in 42 7
    do
        python -B -m masked_partition "$mode" "$seed" "${roots[@]}"
    done
done | cmp - masked_partition_results.txt
python -B -m masked_partition_audit masked_partition_results.txt
python -B -m unittest tests.test_masked_partition tests.test_masked_excess tests.test_masked_inventory
```
