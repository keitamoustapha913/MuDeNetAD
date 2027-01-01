# Does learning each position separately restore the lost pushpin accuracy?

Grouping positions with similar [appearance histories](MASKED_PARTITION.md) improved breakfast box overlap and hurt pushpins. We kept each fitted group and network fixed. For every patch position we counted training appearances, adding one count for each of the 32 types. We tested the resulting [position model](masked_spatial.py) alone and with the context correction learned for its group.

To combine the two, take the predicted type probabilities for the hidden group and divide by the training frequencies of that group, including the original smoothing. Multiply these ratios by the type probabilities at each position and renormalize. This preserves the learned context correction while allowing one part of a group to have a different normal appearance from another. No coordinates of specific components were supplied. All comparisons use the initial surprise score without outline expansion.

## Combined localization across 1,568 photographs

Pairs give seeds 42 and 7. The [audit](masked_ablation_audit.py) reproduces the earlier context scores for both groupings. The position-only scores match exactly across groupings after mapping back to the original image.

| Prediction | Pooled Dice (%) | Mean Dice per defective photo (%) | Defects touched | Healthy alarms |
|---|---:|---:|---:|---:|
| Position alone | 13.38 / 12.40 | 5.91 / 5.65 | 209 / 206 | 79 / 44 |
| Squares with context | 14.14 / 16.56 | 5.39 / 4.71 | 148 / 115 | 3 / 14 |
| Squares with position and context | 16.89 / 18.99 | 6.99 / 6.59 | 198 / 200 | 22 / 37 |
| Learned groups with context | 14.44 / 15.50 | 4.78 / 4.80 | 121 / 128 | 7 / 7 |
| Learned groups with position and context | 17.07 / 19.04 | 6.21 / 7.50 | 188 / 206 | 37 / 14 |

Position helped both groupings at both seeds, with more false alarms. On pushpins the learned groups improved from 1.69 / 1.09% to 11.17 / 5.12% combined Dice. The corresponding square model reached 36.33 / 51.65%. Position accounts for only part of the performance gap. Learned groups with position produced 31 / 4 healthy pushpin alarms, versus 1 / 0 before. On screw bags their combined Dice fell from 0.49 / 0.34% to 0.24 / 0.11%. Freely moving components remain a limitation.

## Reproduction

Use the [ordered product roots](LIVE_INVENTORY.md). The [results](masked_spatial_results.txt) record the same per-group counts as the initial study.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for mode in learned squares
do
    for seed in 42 7
    do
        python -B -m masked_spatial "$mode" "$seed" "${roots[@]}"
    done
done | cmp - masked_spatial_results.txt
python -B -m masked_ablation_audit spatial masked_spatial_results.txt
python -B -m unittest tests.test_masked_ablation tests.test_masked_partition tests.test_masked_excess tests.test_masked_inventory
```
