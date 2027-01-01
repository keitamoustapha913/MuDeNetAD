# Does neural grouping help beyond splitting the raw observations?

The [appearance history encoder](MASKED_PARTITION.md) grouped nearby positions together without coordinate inputs. We tested the contribution of the encoder by removing it. In the [direct comparison](masked_ablation.py), each position is represented by its six standardized measurements on every training photo. We recursively split along the most variable single measurement. This baseline retains the same equal-size splitting rule and the neural predictor of hidden composition. It removes only the initial representation learning.

We applied the [excess score and outline expansion](MASKED_EXCESS.md) to all three groupings. We restored patch positions before smoothing and connecting pixels. The two seed columns use identical input photographs. Direct splits are deterministic across seeds. The appearance vocabulary and context training still vary.

## Results across five products

| Grouping | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Mean combined Dice (%) | Defective photos touched | Healthy alarms |
|---|---:|---:|---:|---:|---:|---:|
| Squares | 26.85 / 28.44 | 10.45 / 7.65 | 24.76 / 26.30 | 7.19 / 6.44 | 172 / 143 | 13 / 13 |
| Direct | 31.90 / 31.35 | 11.69 / 12.23 | 29.40 / 28.94 | 9.51 / 10.21 | 179 / 201 | 7 / 19 |
| Encoder | 33.64 / 36.73 | 7.89 / 10.54 | 30.61 / 34.60 | 6.79 / 8.30 | 142 / 153 | 19 / 4 |

The encoder improved pooled logical and combined Dice over the direct split at both seeds. It lost structural Dice and touched fewer defective photos. The direct split localized individual defects better on average. These results do not support replacing the hybrid inspector.

## Where the encoder still struggles

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Juice bottles | 26.08 / 34.47 | 11.00 / 26.02 | 24.78 / 33.76 |
| Breakfast boxes | 50.03 / 51.54 | 8.17 / 4.89 | 43.75 / 44.38 |
| Screw bags | 0.00 / 0.00 | 17.01 / 13.62 | 0.68 / 0.46 |
| Pushpins | 45.50 / 48.58 | 1.01 / 6.65 | 34.09 / 47.60 |
| Splicing connectors | 46.66 / 51.77 | 25.01 / 4.76 | 45.61 / 49.47 |

Screw bags expose a large gap. Counting similar-looking patches in fixed groups cannot be assumed to count independently moving objects. In both runs the neural excess score placed its strongest point inside more real defects across all products than direct splitting did. However, its final masks overlapped fewer defects. On screw bags the strongest point landed inside 36 and 30 of the 137 logical defects, but no final mask overlapped one. Candidate ranking and threshold calibration deserve separate evaluation.

## Reproduction

Use the [ordered product roots](LIVE_INVENTORY.md). The [audit](masked_ablation_audit.py) checks that the neural grouping reproduces the original context comparison and neighbor agreement before scoring the [new measurements](masked_ablation_results.txt).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for mode in learned direct
do
    for seed in 42 7
    do
        python -B -m masked_ablation "$mode" "$seed" "${roots[@]}"
    done
done | cmp - masked_ablation_results.txt
python -B -m masked_ablation_audit compression masked_ablation_results.txt
python -B -m unittest tests.test_masked_ablation tests.test_masked_partition tests.test_masked_excess tests.test_masked_inventory
```
